#[allow(unused_imports)]
use super::*;

/// What a batch slot phase ends on: `Again` continues the request on the solo path (Python's
/// `break` at `process_batch.py:502`), `Done` ends it (Python's `return` at `503`).
pub(super) enum SlotEnd {
    Again,
    Done,
}

/// Python's batch slot streaming loop (`process_batch.py:425`): read a slot's `BP`/`BT`/`BDONE`
/// lines, delivering each window's tokens and ending the request at its BDONE.
pub(super) fn run_slot_phase(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    state: &mut Batched,
    slot: usize,
    slot_gen: u64,
) -> Result<SlotEnd, SoloFailure> {
    // Python 425-430: the slot read's locals, the deadline and the pump over the slot's own queue.
    let mut going_solo = false;
    let mut slot_lp: Vec<Option<(i64, f64, Vec<(i64, f64)>)>> = Vec::new();
    let mut clock = ProgressDeadline::new(ctx.silence_s, 0);
    let run = Arc::clone(ctx.run);
    let q = Arc::clone(&run.queues().slot_q[slot]);
    let mut pump = ProgressPump::new(
        QueueLines { q },
        {
            let run = Arc::clone(&run);
            move || run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress
        },
    );
    let mut beat = monotonic_secs();

    loop {
        // Python 432-434: stop_soon ends the windows under way, then BDONE.
        if !state.stop_sent && !going_solo {
            if let Some(event) = stop_soon {
                if event.is_set() {
                    send(ctx, &format!("BSTOP {slot}"))?;
                    state.stop_sent = true;
                }
            }
        }
        match pump.next(&clock) {
            Err(_passed) => {
                // Python 437-439: the deadline passed — the engine lost step.
                state.phase = Phase::None;
                return Err(batch_timeout(
                    ctx,
                    &format!("the engine stopped answering batch slot {slot}"),
                ));
            }
            Ok(PumpOutcome::NoLine) => {
                // Python 440-447: no line within the wait — heartbeat/cancel only.
                if cancel.is_set() && !state.stop_sent {
                    send(ctx, &format!("BSTOP {slot}"))?;
                    state.stop_sent = true;
                }
                if monotonic_secs() - beat >= HEARTBEAT_S {
                    beat = monotonic_secs();
                    if let SoloFlow::Stop = emit(SoloYield::Heartbeat) {
                        return Ok(SlotEnd::Done);
                    }
                }
                continue;
            }
            Ok(PumpOutcome::Eof) => {
                // Python 450-452: the engine closed the stream.
                state.phase = Phase::None;
                return Err(died(ctx));
            }
            Ok(PumpOutcome::Line(line)) => {
                beat = monotonic_secs();
                pump.note_line(&clock);
                if line.starts_with("BP ") {
                    // Python 453-455: a kept pick's logprobs, ahead of its BT line.
                    let fields: Vec<String> =
                        line.split_whitespace().skip(2).map(str::to_string).collect();
                    slot_lp.push(logprobs::parse_line(&fields));
                    continue;
                }
                if line.starts_with("BT ") {
                    // Python 456-475: a window of this slot's tokens.
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    let tokens = &fields[2.min(fields.len())..];
                    state.received += tokens.len() as i64;
                    clock.window(tokens.len() as i64);
                    ctx.run_figs
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .count_window(tokens.len() as i64);
                    let lps = std::mem::take(&mut slot_lp);
                    for (k, word) in tokens.iter().enumerate() {
                        let tid: i64 = word.parse().unwrap_or(0);
                        let lp = if k < lps.len() { lps[k].clone() } else { None };
                        let token = logprobs::token(tid, lp);
                        state.out.push(token.clone());
                        if cancel.is_set() {
                            // Python 466-470: the consumer can close partway through the window.
                            if !state.stop_sent {
                                send(ctx, &format!("BSTOP {slot}"))?;
                                state.stop_sent = true;
                            }
                            continue;
                        }
                        if let SoloFlow::Stop = emit(SoloYield::Token(token)) {
                            return Ok(SlotEnd::Done);
                        }
                    }
                    // Python 472-475: alone now — continue solo.
                    if !going_solo && !state.stop_sent && !cancel.is_set() {
                        let info = ctx.info.lock().unwrap_or_else(|e| e.into_inner()).clone();
                        let left = state.cap_limit - state.out.len() as i64;
                        let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                        if st.may_go_solo(
                            left,
                            state.solo_again as i64,
                            has_embeddings(request),
                            &info,
                        ) {
                            send(ctx, &format!("BSTOP {slot}"))?;
                            going_solo = true;
                        }
                    }
                    continue;
                }
                if line.starts_with("BDONE ") {
                    // Python 476-503: the slot's window ended.
                    state.phase = Phase::None;
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    {
                        let mut drafts = ctx.slot_drafts.lock().unwrap_or_else(|e| e.into_inner());
                        note_bdone(&mut drafts, slot, &fields, wall_clock_secs());
                    }
                    request.last.bdone_last(&fields);
                    check_bdone(
                        slot,
                        &fields,
                        state.received,
                        cancel.is_set(),
                        state.stop_sent || going_solo,
                    )
                    .map_err(SoloFailure::Request)?;
                    // Python 483-485: the slot holds the prompt and every token fed (all but the last).
                    {
                        let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                        let count = if state.received != 0 {
                            batched_size(state.n, &state.extra) as i64 + state.received - 1
                        } else {
                            0
                        };
                        st.hold(slot, count, cancel.is_set());
                        batched_note(state, slot, &st.held, &st.epoch);
                        st.stamp_slot(request.stamps.as_deref_mut(), slot);
                    }
                    // Python 486-489: continue on the solo path when the engine cancelled it.
                    let last_eos =
                        state.out.last().map_or(false, |t| request.eos_ids.contains(&t.id));
                    let soft = stop_soon.map_or(false, |e| e.is_set());
                    let again = going_solo
                        && fields.len() >= 4
                        && fields[3] == "cancel"
                        && !cancel.is_set()
                        && (state.out.len() as i64) < state.cap_limit
                        && !last_eos
                        && !soft;
                    request.last.carry_run(
                        &mut state.carry,
                        &mut state.first,
                        state.last0_gen,
                        !again,
                    );
                    if !again {
                        stamp_eff_last(state, request.last);
                        return Ok(SlotEnd::Done);
                    }
                    // Python 492-502: release the slot and continue solo with these tokens.
                    if ctx.gen.load(Ordering::SeqCst) == slot_gen {
                        let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                        st.used[slot] = wall_clock_secs();
                        st.busy[slot] = false;
                        ctx.slots_cv.notify_all();
                    }
                    state.slot = None;
                    state.slot_gen = None;
                    state.extra = state.out.iter().map(|t| t.id).collect();
                    state.solo_again += 1;
                    return Ok(SlotEnd::Again);
                }
                // Any other line: ignored.
            }
        }
    }
}

/// The engine's answer to a heartbeat while waiting for the control lines: [`take_control`] with
/// the consumer's yield wired in as its beat.
pub(super) fn take_control_now(
    ctx: &BatchCtx<'_>,
    cancel: &Arc<WakeEvent>,
    plen: usize,
    after_epoch: Option<usize>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<ControlTurn, SoloFailure> {
    let mut beat = || emit(SoloYield::Heartbeat);
    take_control(ctx, cancel, plen, after_epoch, &mut beat)
}

/// Python's `process_batch.py:552`'s `elif` branch: the BDONE is still to come, so the counts of the
/// DONE before it are not this request's — drop them and the carried drafts.
pub(super) fn pop_draft_counts(last: &mut RunState) {
    last.last.drafts_accepted = None;
    last.last.drafts_offered = None;
    last.last.windows = None;
}

/// What the solo phase (`process_batch.py:156`) ends on: `Finished` returns the request (Python's
/// `return` at 227, or the consumer's GeneratorExit), `Continue` moves on to the admission loop.
pub(super) enum SoloPhaseEnd {
    Finished,
    Continue,
}

/// Python's solo phase (`process_batch.py:156`): a lone request runs solo (GEN/SGEN), reading its
/// control lines and giving way to a much shorter waiting one. `Ok(SoloPhaseEnd::Finished)` ends the
/// request; `Ok(SoloPhaseEnd::Continue)` falls through to the admission loop; `Err` is the engine's
/// end.
pub(super) fn solo_phase(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    state: &mut Batched,
) -> Result<SoloPhaseEnd, SoloFailure> {
    // Python 157-161: the GEN/SGEN/GENI/SGENI head — a slot's conversation, else slot 0's.
    let left = state.cap_limit - state.out.len() as i64;
    let gk = gen_keys_with_gprompt(&request.keys, !state.out.is_empty(), state.n);
    let r = gen_ref(state.handle, &state.extra);
    let head = match (state.solo_slot, request.embeddings) {
        (Some(solo_slot), Some(emb)) => format!("SGENI {solo_slot} {left}{gk} {emb}"),
        (Some(solo_slot), None) => format!("SGEN {solo_slot} {left}{gk}"),
        (None, Some(emb)) => format!("GENI {left}{gk} {emb}"),
        (None, None) => format!("GEN {left}{gk}"),
    };
    // Python 162-166: a solo run reads the prompt at once.
    request.progress.reset_read();
    state.resume_synced = false;
    send(ctx, &format!("{head} {r}"))?;
    if let Some(stamps) = request.stamps.as_deref_mut() {
        if stamps.admitted.is_none() {
            stamps.admitted = Some(wall_clock_secs());
        }
    }
    // Python 167-169: the run's first output index and size; the slot's hold is overwritten.
    state.run0 = state.out.len();
    state.run_size = batched_size(state.n, &state.extra);
    if let Some(solo_slot) = state.solo_slot {
        let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        st.hold(solo_slot, 0, false);
    }
    // Python 170-172: the control read's mode and state.
    state.phase = Phase::Solo;
    state.ctl_result = None;
    state.ctl_yielded = None;
    state.ctl_erred = false;
    // Python 173-175: a request waiting moves this one into a slot, if one can ever hold it.
    let others = || {
        let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        st.waiting > 0
    };
    // Python 176-199: read the control lines; a consumer leaving ends the request.
    let prompt_len = batched_size(state.n, &state.extra);
    let base_out = state.run0;
    match run_control(
        ctx,
        request,
        state,
        cancel,
        stop_soon,
        CtlMode::Solo,
        prompt_len,
        base_out,
        Some(&others),
        emit,
    )? {
        ControlEnd::Left => return Ok(SoloPhaseEnd::Finished),
        ControlEnd::Ended => {}
    }
    // Python 200-207: DONE was read — fold the figures, flush the last tokens.
    state.phase = Phase::None;
    if state.ctl_yielded.is_none() {
        let base = state.run0;
        sync_resume(request.progress, state, request.last, base);
    }
    request.last.note_first_reused(&mut state.first, state.last0_gen);
    if flush_pending(request, state, None, emit).is_err() {
        return Ok(SoloPhaseEnd::Finished);
    }
    // Python 208-219: the slot the partial read waited in, or the release of one that did not give way.
    let yielded_slot = state.ctl_yielded.map(|y| y.0);
    if yielded_slot.is_some() && state.reserved.is_some() && yielded_slot == state.reserved {
        // Python 209: the read gave way in the reserved slot — it becomes this request's slot.
        let reserved = state.reserved.unwrap();
        state.slot = Some(reserved);
        state.slot_gen = state.reserved_gen;
        state.reserved = None;
        state.reserved_gen = None;
    } else if state.reserved.is_some() {
        // Python 210-219: did not give way — release the slot.
        let reserved = state.reserved.unwrap();
        if ctx.gen.load(Ordering::SeqCst) == state.reserved_gen.unwrap_or(0) {
            let generated = state.out.len().saturating_sub(state.run0);
            let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            st.solo_kept(
                state.solo_slot,
                state.run_size as i64,
                generated,
                cancel.is_set(),
                wall_clock_secs(),
            );
            if let Some(solo_slot) = state.solo_slot {
                batched_note(state, solo_slot, &st.held, &st.epoch);
                st.stamp_slot(request.stamps.as_deref_mut(), solo_slot);
            }
            st.busy[reserved] = false;
            ctx.slots_cv.notify_all();
        }
        state.reserved = None;
        state.reserved_gen = None;
    }
    // Python 220-229: with no slot, the request is over unless it continues in a batch slot.
    if state.slot.is_none() {
        let finish = request.last.last.finish.clone();
        let left = state.cap_limit - state.out.len() as i64;
        let soft = stop_soon.map_or(false, |e| e.is_set());
        let last_eos = state.out.last().map_or(false, |t| request.eos_ids.contains(&t.id));
        let done = cancel.is_set()
            || soft
            || left <= 0
            || finish
                .as_deref()
                .map_or(false, |f| f == "stop" || f == "length" || f == "error")
            || (!state.out.is_empty() && last_eos);
        if done {
            request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, true);
            stamp_eff_last(state, request.last);
            return Ok(SoloPhaseEnd::Finished);
        }
        request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, false);
        // Python 229: continues in a batch slot — the tokens it generated join the prompt's tail.
        state.extra = state.out.iter().map(|t| t.id).collect();
    }
    Ok(SoloPhaseEnd::Continue)
}
