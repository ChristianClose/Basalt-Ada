#[allow(unused_imports)]
use super::*;

/// Python's `_control` generator (`process_control.py:520`), inlined together with its caller's
/// per-yield body (`process_batch.py:176`/`351`): read a GEN/BGEN's control lines, flushing each
/// token to the consumer and heartbeating. `mode` selects the solo/batch heartbeat's BYIELD;
/// `stop_when` (solo only) sends STOP once it is true; `base_out` is the run's first output index
/// for `sync_resume`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_control(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    state: &mut Batched,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    mode: CtlMode,
    prompt_len: usize,
    base_out: usize,
    stop_when: Option<&dyn Fn() -> bool>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<ControlEnd, SoloFailure> {
    // Python 525-532: the read's locals, the deadline, the pump and the wake callbacks.
    let mut stopped = false;
    let mut yield_sent = false;
    let mut clock = ProgressDeadline::new(ctx.silence_s, prompt_len as i64);
    let run = Arc::clone(ctx.run);
    let lines = Arc::clone(run.lines());
    let mut pump = ProgressPump::new(
        QueueLines {
            q: Arc::clone(&lines),
        },
        {
            let run = Arc::clone(&run);
            move || run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress
        },
    );
    let mut beat = monotonic_secs();
    let mut lp: Option<(i64, f64, Vec<(i64, f64)>)> = None;
    let _detach_cancel = WakeDetach(attach_wake(Some(Arc::clone(cancel)), &lines));
    let _detach_stop = WakeDetach(attach_wake(stop_soon.map(Arc::clone), &lines));

    loop {
        // Python 535-540: stop_soon (solo only) and cancel stop the run once.
        if !stopped && matches!(mode, CtlMode::Solo) {
            if let Some(event) = stop_soon {
                if event.is_set() {
                    send(ctx, "STOP")?;
                    stopped = true;
                }
            }
        }
        if !stopped && cancel.is_set() {
            send(ctx, "STOP")?;
            stopped = true;
        }
        match pump.next(&clock) {
            Err(_passed) => {
                // Python 543-545: the deadline passed — the engine lost step.
                state.ctl_erred = true;
                return Err(batch_timeout(
                    ctx,
                    "the engine stopped answering a batch admission or solo run",
                ));
            }
            Ok(PumpOutcome::NoLine) => {
                // Python 546-555: no line within the wait — the idle callback and a heartbeat only.
                if !stopped && cancel.is_set() {
                    send(ctx, "STOP")?;
                    stopped = true;
                }
                if matches!(mode, CtlMode::Batch) {
                    byield(ctx, request, state, CtlMode::Batch, &mut yield_sent)?;
                }
                if monotonic_secs() - beat >= HEARTBEAT_S {
                    beat = monotonic_secs();
                    byield(ctx, request, state, mode, &mut yield_sent)?;
                    if let Some(end) = left_on_stop(emit(SoloYield::Heartbeat)) {
                        return Ok(end);
                    }
                }
                continue;
            }
            Ok(PumpOutcome::Eof) => {
                // Python 560-561: the engine closed the stream.
                return Err(died(ctx));
            }
            Ok(PumpOutcome::Line(line)) => {
                beat = monotonic_secs();
                pump.note_line(&clock);
                if let Some(rest) = line.strip_prefix("P ") {
                    // Python 562-564: the P line of the next T line.
                    let fields: Vec<String> =
                        rest.split_whitespace().map(str::to_string).collect();
                    lp = logprobs::parse_line(&fields);
                    continue;
                }
                if let Some(rest) = line.strip_prefix("T ") {
                    // Python 565-572: a token. A malformed id leaves the P line unconsumed (the
                    // solo path's reading of Python's `int(line[2:])` raising).
                    clock.token();
                    if let Ok(tid) = rest.trim().parse::<i64>() {
                        state.pending.push_back(logprobs::token(tid, lp.take()));
                    }
                    lp = None;
                    if !stopped && (cancel.is_set() || stop_when.map_or(false, |when| when())) {
                        send(ctx, "STOP")?;
                        stopped = true;
                    }
                    // Python 178-183/352-357: flush this admission's tokens to the consumer.
                    if flush_pending(request, state, Some(base_out), emit).is_err() {
                        return Ok(ControlEnd::Left);
                    }
                    continue;
                }
                if line.starts_with("PP ") {
                    // Python 573-584: a prompt-read progress line.
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() >= 3 && is_digit_word(fields[1]) && is_digit_word(fields[2]) {
                        request.progress.note_read(&fields);
                        request.progress.prefill_tok_s_mean =
                            if fields.len() >= 5 { fields[4].parse().ok() } else { None };
                        let rate = request.progress.prefill_tok_s_mean.unwrap_or(0.0);
                        if clock.pp(fields[1].parse().unwrap_or(0), rate) {
                            read_moved(ctx);
                        }
                    }
                    if !stopped && cancel.is_set() {
                        send(ctx, "STOP")?;
                        stopped = true;
                    }
                    byield(ctx, request, state, mode, &mut yield_sent)?;
                    if let Some(end) = left_on_stop(emit(SoloYield::Heartbeat)) {
                        return Ok(end);
                    }
                    continue;
                }
                if line.starts_with("PL ") {
                    // Python 585-594: a live prompt-read progress line.
                    request.progress.note_live(&line);
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() >= 3 && is_digit_word(fields[1]) && is_digit_word(fields[2]) {
                        if clock.live(fields[1].parse().unwrap_or(0), Some(fields[2].parse().unwrap_or(0)))
                        {
                            read_moved(ctx);
                        }
                    }
                    if !stopped && cancel.is_set() {
                        send(ctx, "STOP")?;
                        stopped = true;
                    }
                    byield(ctx, request, state, mode, &mut yield_sent)?;
                    if let Some(end) = left_on_stop(emit(SoloYield::Heartbeat)) {
                        return Ok(end);
                    }
                    continue;
                }
                if line.starts_with("RESUME ") {
                    // Python 595-599: a reused-prefix line.
                    request.progress.note_resume(&line);
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() > 1 && is_digit_word(fields[1]) {
                        clock.resume(fields[1].parse().unwrap_or(0));
                    }
                    continue;
                }
                if line.starts_with("DONE") {
                    // Python 600-602: a run's DONE folds into the request's stats.
                    let progress = request.progress.prompt_progress();
                    request.last.parse_done(&line, progress.cap, progress.prompt);
                    // Python 619-621: solo mode ends the control read at DONE.
                    if matches!(mode, CtlMode::Solo) {
                        state.ctl_result = Some(CtlResult::Done);
                        return Ok(ControlEnd::Ended);
                    }
                    continue;
                }
                if line.starts_with("BWAIT ") {
                    // Python 603-605: no KV room for the admission now.
                    state.ctl_result = Some(CtlResult::Wait);
                    return Ok(ControlEnd::Ended);
                }
                if line.starts_with("BADM ") {
                    // Python 606-611: the admission's BADM.
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    state.ctl_result = Some(CtlResult::Badm {
                        cont: fields.len() >= 3 && (fields[2] == "1" || fields[2] == "2"),
                    });
                    return Ok(ControlEnd::Ended);
                }
                if line.starts_with("YIELDED ") {
                    // Python 612-615: the slot gave way — <slot> <tokens read>.
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() >= 3 && is_digit_word(fields[1]) && is_digit_word(fields[2]) {
                        state.ctl_yielded =
                            Some((fields[1].parse().unwrap_or(0), fields[2].parse().unwrap_or(0)));
                    }
                    continue;
                }
                if line.starts_with("ERR") {
                    // Python 616-618: the engine refused it and is idle.
                    state.ctl_erred = true;
                    return Err(SoloFailure::Request(request_err(
                        line.get(4..).unwrap_or("").trim(),
                        None,
                    )));
                }
                // Any other line: ignored.
            }
        }
    }
}
