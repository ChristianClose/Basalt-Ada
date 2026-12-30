#[allow(unused_imports)]
use super::*;

/// Python's `_generate_batched` body (`process_batch.py:126`): the phase machine — solo while alone,
/// a batch slot when others arrive, solo again when left alone. The outer `finally` (504) is run by
/// [`run_request_body`], so every exit path keeps the engine and the server in step.
pub(super) fn run_phase_machine(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    state: &mut Batched,
) -> Result<(), SoloFailure> {
    // Python 127: the control lines are held — read what the slots cover of the prompt.
    if let Err(e) = attach(ctx, request, state, true) {
        return Err(e);
    }
    'outer: loop {
        // Python 129-134: a request that let the control lines go takes them again.
        if !state.holding {
            let size = batched_size(state.n, &state.extra);
            match take_control_now(ctx, cancel, size, None, emit)? {
                ControlTurn::Acquired => {}
                _ => return Ok(()),
            }
            state.holding = true;
            state.born = ctx.gen.load(Ordering::SeqCst);
            attach(ctx, request, state, true)?;
        }
        // Python 135-155: alone in a slot — run solo there when a slot can hold the prompt.
        state.solo_slot = None;
        let left = state.cap_limit - state.out.len() as i64;
        let alone = {
            let info = ctx.info.lock().unwrap_or_else(|e| e.into_inner());
            let any_slot = fact_set(&info, "solo_any_slot");
            let slot0_solo = fact_set(&info, "slot0_solo");
            let continuous = fact_set(&info, "continuous");
            let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            let alone = !st.busy.iter().any(|&b| b)
                && st.waiting == 0
                && (any_slot || !slot0_solo)
                && !continuous;
            if alone && left > 1 && any_slot {
                let solo_meets = batched_meets(state, &st.epoch);
                let size = batched_size(state.n, &state.extra);
                let turns = sorted_turns(state);
                let hint = st.slot_hint(request.stamps.as_deref());
                match st.pick_slot(&solo_meets, size, request.session, request.pin_session, &turns, hint) {
                    None => false,
                    Some(solo_slot) => {
                        st.note_slot_choice(solo_slot, &solo_meets, size, request.session, &turns);
                        st.busy[solo_slot] = true;
                        st.claim_slot(solo_slot, request.session);
                        state.reserved = Some(solo_slot);
                        state.reserved_gen = Some(ctx.gen.load(Ordering::SeqCst));
                        state.solo_slot = Some(solo_slot);
                        true
                    }
                }
            } else {
                alone
            }
        };
        // Python 156-229: the solo run.
        if alone && left > 1 {
            match solo_phase(ctx, request, cancel, stop_soon, emit, state)? {
                SoloPhaseEnd::Finished => return Ok(()),
                SoloPhaseEnd::Continue => {}
            }
        }
        // Python 230-418: the admission loop and its inner finally.
        match admission_phase(ctx, request, cancel, emit, state) {
            AdmissionEnd::Cont => {}
            AdmissionEnd::NotCont => {
                request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, true);
                stamp_eff_last(state, request.last);
                return Ok(());
            }
            AdmissionEnd::Returned | AdmissionEnd::Left => return Ok(()),
            AdmissionEnd::Err(e) => return Err(e),
        }
        // Python 419-420: the control lines go back before the slot streams.
        release_control(ctx);
        state.holding = false;
        // Python 425-503: the slot streams this request's windows.
        let slot = state.slot.unwrap_or(0);
        let slot_gen = state.slot_gen.unwrap_or(0);
        match run_slot_phase(ctx, request, cancel, stop_soon, emit, state, slot, slot_gen)? {
            // Python 502: the engine cancelled it — continue on the solo path.
            SlotEnd::Again => continue 'outer,
            SlotEnd::Done => return Ok(()),
        }
    }
}

/// Python's outer `finally` (`process_batch.py:504`): the consumer left early or the run errored —
/// keep the engine and the server in step. Drains the run's DONE/BADM, releases the control lines,
/// the reserved slot and the batch slot.
pub(super) fn outer_finally(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    state: &mut Batched,
) {
    // Python 506-533: the drain, swallowing the engine's end.
    let drain = (|| -> Result<(), SoloFailure> {
        let mut phase = state.phase;
        // Python 507-510: the engine gone, or it ended on the engine's ERR — nothing to drain.
        if matches!(phase, Phase::Solo | Phase::Admit)
            && (ctx.gen.load(Ordering::SeqCst) != state.born || !(ctx.alive)())
        {
            phase = Phase::None;
        }
        if matches!(phase, Phase::Solo | Phase::Admit) && state.ctl_erred {
            phase = Phase::None;
        }
        let drained = matches!(phase, Phase::Solo | Phase::Admit);
        let mut admit_line: Option<String> = None;
        // Python 513-523: read this run's DONE (solo) or BADM/BWAIT (admit).
        if phase == Phase::Solo {
            send(ctx, "STOP")?;
            drain_control(ctx, &["DONE"], Some(state.born), Some(&mut *request.last))?;
        } else if phase == Phase::Admit {
            send(ctx, "STOP")?;
            admit_line = drain_control(ctx, &["BADM", "BWAIT"], Some(state.born), Some(&mut *request.last))?;
            if let Some(line) = &admit_line {
                if line.starts_with("BADM ") {
                    let fields: Vec<&str> = line.split_whitespace().collect();
                    if fields.len() >= 3 && (fields[2] == "1" || fields[2] == "2") {
                        let base = state.admit0;
                        sync_resume(request.progress, state, request.last, base);
                        // Python 521-522: the control drain can consume the admission token before BADM.
                        state.received = (fields[2] == "1") as i64;
                        phase = Phase::Slot;
                    }
                }
            }
        }
        state.phase = phase;
        // Python 524-531: a request that ran in earlier runs too — fold its figures.
        if drained && phase != Phase::Slot {
            let waited = admit_line.as_ref().map_or(false, |l| l.starts_with("BWAIT"))
                || matches!(state.ctl_result, Some(CtlResult::Wait));
            if !waited && state.ctl_yielded.is_none() {
                let base = if phase == Phase::Solo { state.run0 } else { state.admit0 };
                sync_resume(request.progress, state, request.last, base);
            }
            request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, true);
            stamp_eff_last(state, request.last);
        }
        Ok(())
    })();
    let _drained = drain; // Python 532-533: `except EngineDied: pass`.

    // Python 534-535: the control lines go back.
    if state.holding {
        release_control(ctx);
    }
    // Python 536-541: the reserved slot, kept if a solo run ended in it.
    if let (Some(reserved), Some(reserved_gen)) = (state.reserved, state.reserved_gen) {
        if ctx.gen.load(Ordering::SeqCst) == reserved_gen {
            let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            if state.solo_slot == Some(reserved) {
                let generated = state.out.len().saturating_sub(state.run0);
                st.solo_kept(
                    state.solo_slot,
                    state.run_size as i64,
                    generated,
                    cancel.is_set(),
                    wall_clock_secs(),
                );
            }
            st.busy[reserved] = false;
            ctx.slots_cv.notify_all();
        }
    }
    // Python 542-560: the batch slot — released when its BDONE comes, or freed now.
    if let (Some(slot), Some(slot_gen)) = (state.slot, state.slot_gen) {
        if ctx.gen.load(Ordering::SeqCst) == slot_gen {
            if state.phase == Phase::Slot {
                {
                    let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    st.used[slot] = wall_clock_secs();
                    st.hold(slot, 0, false);
                }
                let size = batched_size(state.n, &state.extra) as i64;
                match release_slot_when_done(
                    ctx,
                    slot,
                    Some(size),
                    BDONE_WAIT_S,
                    Some(cancel),
                    slot_gen,
                    Some(state.received),
                ) {
                    SlotRelease::Freed(Some(fields)) => {
                        let fs: Vec<&str> = fields.iter().map(|s| s.as_str()).collect();
                        request.last.bdone_last(&fs);
                        request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, true);
                        stamp_eff_last(state, request.last);
                    }
                    SlotRelease::Freed(None) => {
                        pop_draft_counts(request.last);
                        state.carry = [0, 0, 0];
                    }
                    SlotRelease::Background(bg) => {
                        // Python 552-556 + the daemon thread: the BDONE is still to come.
                        pop_draft_counts(request.last);
                        state.carry = [0, 0, 0];
                        std::thread::spawn(move || bg.run());
                    }
                }
            } else {
                let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                st.used[slot] = wall_clock_secs();
                st.busy[slot] = false;
                ctx.slots_cv.notify_all();
            }
        }
    }
}

/// Python's `EngineBatch.generate_batched` (`process_batch.py:19`): the batched request's entry —
/// hold the prompt once, settle a counted prompt's cap, run the phase machine, and drop the prompt.
/// An early-leaving consumer is STOPped/BSTOPped and drained by [`run_request_body`]'s outer finally.
pub fn generate_batched(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    // Python 22-23: the engine is gone — the request was not sent.
    if !(ctx.alive)() {
        return Err(SoloFailure::Died(
            "the engine is unavailable; this request was not sent".to_string(),
        ));
    }
    // Python 24-26: a fresh request clears the engine-level progress and window figures and the read.
    ctx.run_figs.lock().unwrap_or_else(|e| e.into_inner()).reset_progress();
    ctx.run_figs.lock().unwrap_or_else(|e| e.into_inner()).reset_windows();
    request.progress.reset_read();
    // Python 27-28: the prompt goes to the engine once, as a text it tokenizes or as ids.
    let payload = match request.text.as_deref() {
        Some(text) => prompt_payload(&text.body, &text.header_words()),
        None => prompt_ids_payload(&request.ids, request.embeddings.is_some()),
    };
    let (handle, n) = hold_prompt(ctx, &payload, request.text.as_deref_mut())?;
    let last0_gen = request.last.last_gen;
    let mut state = Batched {
        n: n as usize,
        out: Vec::new(),
        pending: VecDeque::new(),
        extra: Vec::new(),
        meet: Vec::new(),
        epoch: Vec::new(),
        turns: HashSet::new(),
        handle,
        held_gen: ctx.gen.load(Ordering::SeqCst),
        cap_limit: request.max_new,
        eff_prompt: None,
        eff_cap_seen: false,
        resume_synced: false,
        slot: None,
        slot_gen: None,
        reserved: None,
        reserved_gen: None,
        solo_slot: None,
        run0: 0,
        admit0: 0,
        run_size: 0,
        phase: Phase::None,
        stop_sent: false,
        place: 0,
        yields: 0,
        solo_again: 0,
        carry: [0, 0, 0],
        first: Vec::new(),
        last0_gen,
        holding: false,
        born: 0,
        ctl_result: None,
        ctl_yielded: None,
        ctl_erred: false,
        received: 0,
    };
    // Python 29-34: settle a counted prompt's cap, then run the phase machine.
    let outcome = (|| -> Result<(), SoloFailure> {
        if let Some(text) = request.text.as_deref_mut() {
            request.max_new = text
                .settle(n, request.max_new, ctx.max_context)
                .map_err(|overflow| SoloFailure::Request(RequestError::Overflow(overflow)))?;
            state.cap_limit = request.max_new;
            // Python 31: a heartbeat after the settle.
            if let SoloFlow::Stop = emit(SoloYield::Heartbeat) {
                return Ok(());
            }
        }
        // Python 112-125 + 126-503: the request's per-run state, then the phase machine.
        let size = batched_size(state.n, &state.extra);
        match take_control_now(ctx, cancel, size, None, emit)? {
            ControlTurn::Acquired => {}
            // Python 113-114: cancelled before the request was sent.
            _ => return Ok(()),
        }
        state.holding = true;
        state.born = ctx.gen.load(Ordering::SeqCst);
        state.place = {
            let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            st.admission.arrive()
        };
        request.last.read_ms = 0.0;
        request.last.net_read = None;
        run_phase_machine(ctx, request, cancel, stop_soon, emit, &mut state)
    })();
    // Python 36-42: the engine drops the held prompt.
    if state.held_gen == ctx.gen.load(Ordering::SeqCst) && (ctx.alive)() {
        let _ = send(ctx, &format!("PFREE {}", state.handle));
    }
    // Python 504-560: the outer finally — keep the engine and the server in step.
    outer_finally(ctx, request, cancel, &mut state);
    outcome
}
