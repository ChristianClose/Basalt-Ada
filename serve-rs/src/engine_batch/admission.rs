#[allow(unused_imports)]
use super::*;

/// What the admission loop (`process_batch.py:232`) ends on.
pub(super) enum AdmissionEnd {
    /// Python's `break` at 412 with a continuing BADM — the request streams in the slot.
    Cont,
    /// Python's `break` at 412 with a non-continuing BADM — the request is over.
    NotCont,
    /// Python's `return` (cancel, or the room check with output) — the request is over.
    Returned,
    /// The consumer's GeneratorExit — the request is over.
    Left,
    /// The engine's end.
    Err(SoloFailure),
}

/// Python's admission loop (`process_batch.py:230`) and its inner `finally` (413): pick a slot, take
/// the control lines, advertise the request (BGEN), and read its admission. The inner finally (the
/// ticket and the room place) runs on every exit, as Python's `finally` does.
pub(super) fn admission_phase(
    ctx: &BatchCtx<'_>,
    request: &mut BatchRequest<'_>,
    cancel: &Arc<WakeEvent>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    state: &mut Batched,
) -> AdmissionEnd {
    // Python 230: this request's place in the slot line.
    let mut ticket: Option<usize> = None;
    // Every `break 'adm` below assigns `end` exactly once and then leaves the loop, so the
    // binding is initialised once per path: no dead initializer and no `mut` are warranted.
    let end;
    'adm: loop {
        // Python 233-283: with no slot, prefer the one holding this prompt's start, else the longest unused.
        if state.slot.is_none() {
            let mut refresh = false;
            'pick: loop {
                // Python 238-242: a slot whose held prefix went stale is refreshed before being picked.
                {
                    let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    let stale = st.order.iter().any(|&b| {
                        !st.busy[b]
                            && st.held[b] > 0
                            && state.epoch.get(b).map_or(true, |&e| e != st.epoch[b])
                    });
                    if stale {
                        refresh = true;
                        break 'pick;
                    }
                }
                // Python 244-275: join the room line, pick a slot, and go when the room allows.
                let go = {
                    let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    let ends = ctx.run.state().lock().unwrap_or_else(|e| e.into_inner()).slot_ends;
                    let idle = !st.busy.iter().any(|&b| b);
                    // Python 244-249: a request not yet entitled to ask holds no place in the line.
                    if st.admission.room_may_ask(state.place, ends, idle) {
                        if ticket.is_none() {
                            let pinned = if request.pin_session {
                                request.session.map(str::to_string)
                            } else {
                                None
                            };
                            ticket = Some(st.admission.join(pinned));
                        }
                    } else if let Some(t) = ticket {
                        st.admission.leave(t);
                        ticket = None;
                    }
                    // Python 250-264: pick the slot and go when the room allows.
                    let cur_meets = batched_meets(state, &st.epoch);
                    let size = batched_size(state.n, &state.extra);
                    let turns = sorted_turns(state);
                    let hint = st.slot_hint(request.stamps.as_deref());
                    let picked =
                        st.pick_slot(&cur_meets, size, request.session, request.pin_session, &turns, hint);
                    let mut go = false;
                    if let (Some(t), Some(slot)) = (ticket, picked) {
                        let busy_sessions: HashSet<String> = st
                            .order
                            .iter()
                            .copied()
                            .filter(|&b| st.busy[b])
                            .filter_map(|b| st.owner.get(&b).cloned())
                            .collect();
                        if st.admission.may_go(t, &busy_sessions) {
                            st.note_slot_choice(slot, &cur_meets, size, request.session, &turns);
                            st.busy[slot] = true;
                            st.claim_slot(slot, request.session);
                            state.slot = Some(slot);
                            state.slot_gen = Some(ctx.gen.load(Ordering::SeqCst));
                            st.admission.leave(t);
                            ticket = None;
                            ctx.slots_cv.notify_all();
                            go = true;
                        }
                    }
                    if go {
                        go
                    } else {
                        state.slot = None;
                        // Python 266-272: never wait for a slot holding the control lines.
                        if state.holding {
                            st.admitting = st.admitting.saturating_sub(1);
                            ctx.ctl.release();
                            state.holding = false;
                            ctx.slots_cv.notify_all();
                        }
                        // Python 273: wait for a slot to end or a request to be admitted.
                        let (_guard, _waited) = ctx
                            .slots_cv
                            .wait_timeout(st, Duration::from_secs(10))
                            .unwrap_or_else(|e| e.into_inner());
                        false
                    }
                };
                if go {
                    break 'pick;
                }
                // Python 274-275: cancelled while waiting for a slot.
                if cancel.is_set() {
                    end = AdmissionEnd::Returned;
                    break 'adm;
                }
            }
            // Python 276-283: a stale slot's match is re-read before asking again.
            if refresh {
                if !state.holding {
                    let size = batched_size(state.n, &state.extra);
                    match take_control_now(ctx, cancel, size, None, emit) {
                        Ok(ControlTurn::Acquired) => {
                            state.holding = true;
                            state.born = ctx.gen.load(Ordering::SeqCst);
                        }
                        Ok(_) => {
                            end = AdmissionEnd::Returned;
                            break 'adm;
                        }
                        Err(e) => {
                            end = AdmissionEnd::Err(e);
                            break 'adm;
                        }
                    }
                }
                if let Err(e) = attach(ctx, request, state, true) {
                    end = AdmissionEnd::Err(e);
                    break 'adm;
                }
                continue 'adm;
            }
        }
        // Python 284-293: waited for the slot — take the control lines again.
        if !state.holding {
            let size = batched_size(state.n, &state.extra);
            match take_control_now(ctx, cancel, size, None, emit) {
                Ok(ControlTurn::Acquired) => {
                    state.holding = true;
                    state.born = ctx.gen.load(Ordering::SeqCst);
                }
                Ok(_) => {
                    end = AdmissionEnd::Returned;
                    break 'adm;
                }
                Err(e) => {
                    end = AdmissionEnd::Err(e);
                    break 'adm;
                }
            }
            let slot_gen = state.slot_gen.unwrap_or(0);
            if let Err(e) = attach(ctx, request, state, slot_gen != state.born) {
                end = AdmissionEnd::Err(e);
                break 'adm;
            }
            // Python 290-293: the engine restarted while waiting — re-pick on the new generation.
            if slot_gen != state.born {
                state.slot = None;
                state.slot_gen = None;
                state.ctl_yielded = None;
                continue 'adm;
            }
        }
        // Python 294-310: gave way — the waiting requests go first, then ask again.
        if let Some(yielded) = state.ctl_yielded {
            let slot = state.slot.unwrap_or(0);
            {
                let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                st.hold(slot, yielded.1, false);
                batched_note(state, slot, &st.held, &st.epoch);
            }
            state.ctl_yielded = None;
            state.yields += 1;
            release_control(ctx);
            state.holding = false;
            let ctl_epoch = {
                let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                st.ctl_epoch
            };
            let size = batched_size(state.n, &state.extra);
            match take_control_now(ctx, cancel, size, Some(ctl_epoch), emit) {
                Ok(ControlTurn::Acquired) => {}
                Ok(_) => {
                    end = AdmissionEnd::Returned;
                    break 'adm;
                }
                Err(e) => {
                    end = AdmissionEnd::Err(e);
                    break 'adm;
                }
            }
            state.holding = true;
            state.born = ctx.gen.load(Ordering::SeqCst);
            let slot_gen = state.slot_gen.unwrap_or(0);
            if let Err(e) = attach(ctx, request, state, slot_gen != state.born) {
                end = AdmissionEnd::Err(e);
                break 'adm;
            }
            // Python 308-310: the engine restarted while waiting — re-pick on the new generation.
            if slot_gen != state.born {
                state.slot = None;
                state.slot_gen = None;
                continue 'adm;
            }
        }
        // Python 311-320: the slot's room, and the answer room this request leaves.
        let slot = state.slot.unwrap_or(0);
        let slot_ctx = {
            let info = ctx.info.lock().unwrap_or_else(|e| e.into_inner());
            let sc = info.get("slot_context").and_then(|v| int_fact(v)).unwrap_or(0);
            if sc != 0 { sc } else { ctx.max_context }
        };
        let room = slot_ctx - batched_size(state.n, &state.extra) as i64 - SLOT_MARGIN;
        let mut left = state.cap_limit - state.out.len() as i64;
        if left < 1 || room < 1 {
            // Python 314-319: no room — finish with what there is, or refuse.
            if !state.out.is_empty() || left < 1 {
                request.last.carry_run(&mut state.carry, &mut state.first, state.last0_gen, true);
                stamp_eff_last(state, request.last);
                end = AdmissionEnd::Returned;
                break 'adm;
            }
            end = AdmissionEnd::Err(SoloFailure::Request(RequestError::Overflow(
                crate::errors::room_error(batched_size(state.n, &state.extra) as i64, slot_ctx),
            )));
            break 'adm;
        }
        left = left.min(room);
        // Python 321-322: a slot's stale lines are dropped before its admission.
        {
            let q = Arc::clone(&ctx.run.queues().slot_q[slot]);
            while q.get_nowait().is_ok() {}
        }
        // Python 323-330: advertise the request — a peer handing its prompt in joins the first admission.
        let (more, r) = {
            let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            let info = ctx.info.lock().unwrap_or_else(|e| e.into_inner());
            let incoming = state.out.is_empty()
                && fact_set(&info, "continuous")
                && st.batch > 1
                && ctx.prompt_lock.try_lock().is_err()
                && st.busy.iter().filter(|&&b| b).count() == 1;
            let more = if st.waiting > 0 || incoming { " more=1" } else { "" };
            (more, gen_ref(state.handle, &state.extra))
        };
        let gk = gen_keys_with_gprompt(&request.keys, !state.out.is_empty(), state.n);
        let head = match request.embeddings {
            Some(emb) => format!("BGENI {slot} {left}{gk}{more} {emb}"),
            None => format!("BGEN {slot} {left}{gk}{more}"),
        };
        // Python 331-343: the admission is sent; the slot's hold is overwritten.
        request.progress.reset_read();
        state.resume_synced = false;
        state.admit0 = state.out.len();
        if let Err(e) = send(ctx, &format!("{head} {r}")) {
            end = AdmissionEnd::Err(e);
            break 'adm;
        }
        let mut stamped = false;
        if let Some(stamps) = request.stamps.as_deref_mut() {
            if stamps.admitted.is_none() {
                stamped = true;
                stamps.admitted = Some(wall_clock_secs());
            }
        }
        {
            let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            st.hold(slot, 0, false);
        }
        state.phase = Phase::Admit;
        state.ctl_result = None;
        state.ctl_yielded = None;
        state.ctl_erred = false;
        // Python 345-360: read the admission's control lines (the batch mode's BYIELD is the idle callback).
        let prompt_len = batched_size(state.n, &state.extra);
        let base_out = state.admit0;
        match run_control(
            ctx,
            request,
            state,
            cancel,
            None,
            CtlMode::Batch,
            prompt_len,
            base_out,
            None,
            emit,
        ) {
            Ok(ControlEnd::Left) => {
                end = AdmissionEnd::Left;
                break 'adm;
            }
            Ok(ControlEnd::Ended) => {}
            Err(e) => {
                end = AdmissionEnd::Err(e);
                break 'adm;
            }
        }
        // Python 361-394: no KV room now — the slot goes back and the request asks again once one ends.
        if matches!(state.ctl_result, Some(CtlResult::Wait)) {
            request.progress.reset_read();
            state.phase = Phase::None;
            if stamped {
                if let Some(stamps) = request.stamps.as_deref_mut() {
                    stamps.admitted = None;
                }
            }
            {
                let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                let ends = ctx.run.state().lock().unwrap_or_else(|e| e.into_inner()).slot_ends;
                st.admission.room_refused(state.place, ends);
                st.busy[slot] = false;
                ctx.slots_cv.notify_all();
            }
            state.slot = None;
            state.slot_gen = None;
            release_control(ctx);
            state.holding = false;
            // Python 375-385: wait for the room, heartbeating; cancelled ends the request.
            let mut beat = monotonic_secs();
            loop {
                {
                    let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    let ends = ctx
                        .run
                        .state()
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .slot_ends;
                    let idle = !st.busy.iter().any(|&b| b);
                    if st.admission.room_may_ask(state.place, ends, idle) {
                        break;
                    }
                    let (_guard, _waited) = ctx
                        .slots_cv
                        .wait_timeout(st, Duration::from_secs(1))
                        .unwrap_or_else(|e| e.into_inner());
                }
                if cancel.is_set() {
                    break;
                }
                if monotonic_secs() - beat >= HEARTBEAT_S {
                    beat = monotonic_secs();
                    if let SoloFlow::Stop = emit(SoloYield::Heartbeat) {
                        end = AdmissionEnd::Left;
                        break 'adm;
                    }
                }
            }
            if cancel.is_set() {
                end = AdmissionEnd::Returned;
                break 'adm;
            }
            // Python 386-393: a newer request may have pushed this prompt out — hold it again before asking.
            if state.held_gen == ctx.gen.load(Ordering::SeqCst) {
                let payload = match request.text.as_deref() {
                    Some(text) => prompt_payload(&text.body, &text.header_words()),
                    None => prompt_ids_payload(&request.ids, request.embeddings.is_some()),
                };
                let old = state.handle;
                match hold_prompt(ctx, &payload, request.text.as_deref_mut()) {
                    Ok((handle, _n)) => {
                        state.handle = handle;
                        let _ = send(ctx, &format!("PFREE {old}"));
                    }
                    Err(e) => {
                        end = AdmissionEnd::Err(e);
                        break 'adm;
                    }
                }
            }
            continue 'adm;
        }
        // Python 395-412: the admission's BADM — continue in the slot, or the request is over.
        let cont = matches!(state.ctl_result, Some(CtlResult::Badm { cont: true }));
        let yielded_here = !cont
            && state.ctl_yielded.map_or(false, |y| y.0 == slot)
            && !cancel.is_set();
        if !yielded_here {
            let base = state.admit0;
            sync_resume(request.progress, state, request.last, base);
        }
        request.last.note_first_reused(&mut state.first, state.last0_gen);
        state.phase = if cont { Phase::Slot } else { Phase::None };
        // Python 403: count this admission's T before another request takes the control channel.
        state.received =
            state.out.len() as i64 - state.admit0 as i64 + state.pending.len() as i64;
        if flush_pending(request, state, None, emit).is_err() {
            end = AdmissionEnd::Left;
            break 'adm;
        }
        // Python 408-409: gave way — retry after the shorter request.
        if yielded_here {
            continue 'adm;
        }
        // Python 410-411: gave way, then cancelled — not the next admission's.
        if !cont && state.ctl_yielded.map_or(false, |y| y.0 == slot) {
            state.ctl_yielded = None;
        }
        end = if cont { AdmissionEnd::Cont } else { AdmissionEnd::NotCont };
        break 'adm;
    }
    // Python 413-418: the inner finally — the ticket and the room place go back.
    {
        let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = ticket {
            st.admission.leave(t);
        }
        st.admission.room_leave(state.place);
        ctx.slots_cv.notify_all();
    }
    end
}
