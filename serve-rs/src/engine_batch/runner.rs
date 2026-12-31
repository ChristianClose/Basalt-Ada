#[allow(unused_imports)]
use super::*;

/// Tokens the engine keeps free in a slot's context beyond prompt and answer (Python's
/// `SLOT_MARGIN`, `process_batch.py:13`).
pub const SLOT_MARGIN: i64 = 8;

/// A [`LineQueue`] over the engine's shared [`Queue`]: the [`ProgressPump`] the batched path's
/// control and slot loops drive. The queue's [`QueueItem::Wake`] sentinel (a cancel/stop that woke
/// a blocked reader) carries no line, so it is consumed here and the wait continues — exactly the
/// Python `_WAKE` the `_control` and slot loops skip.
pub(super) struct QueueLines {
    pub(super) q: Arc<Queue>,
}

impl LineQueue for QueueLines {
    fn get(&mut self, timeout: f64) -> Result<Option<String>, QueueEmpty> {
        let clamped = if timeout.is_finite() {
            timeout.max(0.0)
        } else {
            crate::engine_control::WAIT_CAP_S
        };
        let end = Instant::now() + Duration::from_secs_f64(clamped);
        loop {
            let now = Instant::now();
            if now >= end {
                return Err(QueueEmpty);
            }
            match self.q.get_timeout(end - now) {
                Ok(QueueItem::Line(line)) => return Ok(Some(line)),
                Ok(QueueItem::Eof) => return Ok(None),
                // Python's `_WAKE`: a cancel/stop woke the reader; skip it and keep waiting.
                Ok(QueueItem::Wake) => continue,
                Err(empty) => return Err(empty),
            }
        }
    }

    fn get_nowait(&mut self) -> Result<Option<String>, QueueEmpty> {
        match self.q.get_nowait() {
            Ok(QueueItem::Line(line)) => Ok(Some(line)),
            Ok(QueueItem::Eof) => Ok(None),
            // A wake carries no line: report the queue empty so the caller retries.
            Ok(QueueItem::Wake) => Err(QueueEmpty),
            Err(empty) => Err(empty),
        }
    }
}

/// Python's `self._ctl_mode`: which phase's control lines are being read. A solo run's `DONE` ends
/// it; a batch admission's `BADM`/`BWAIT` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CtlMode {
    Solo,
    Batch,
}

/// Python's `self._ctl_result`: how a control read ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CtlResult {
    /// `("done", None)`: a solo run's DONE.
    Done,
    /// `("badm", cont)`: an admission's BADM; `cont` is true when the code word is `1` or `2`.
    Badm { cont: bool },
    /// `("wait",)`: an admission's BWAIT — no KV room, nothing ran.
    Wait,
}

/// What a batch slot phase ends on (Python's `phase` variable): `None` once the engine is done with
/// it, `Solo`/`Admit` while a read runs, `Slot` while the slot's windows stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    None,
    Solo,
    Admit,
    Slot,
}

/// The request half of a batched run: the prompt and its handle, the sampling keys, the cap and the
/// per-request figures — Python's `generate_batched` parameters and the `self.last`/`tl.state` the
/// run folds its lines into.
pub struct BatchRequest<'a> {
    /// The prompt's token ids (Python's `ids` when not a [`PromptText`]).
    pub ids: Vec<i64>,
    /// The text prompt (Python's `ids` when it IS a [`PromptText`]); `None` for an ids prompt.
    pub text: Option<&'a mut PromptText>,
    /// The sampling keys rendered into the engine's sampling (Python's `sampling_keys`).
    pub keys: String,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The embeddings handle (Python's `embeddings`); `Some` sends a `GENI`/`BGENI` line.
    pub embeddings: Option<&'a str>,
    /// The session whose conversation the slots keep (Python's `session`); `None` has no session.
    pub session: Option<&'a str>,
    /// Whether the session is pinned to one slot (Python's `pin_session`).
    pub pin_session: bool,
    /// The model's end-of-sequence ids (Python's `self.eos_ids()`).
    pub eos_ids: Vec<i64>,
    /// The per-request prompt-read state (Python's `tl.state`); the control loop folds PP/PL/RESUME
    /// into it and `sync_resume` reads it.
    pub progress: &'a mut PromptProgress,
    /// The per-request run stats; its `last` is what the handler reports after the run (Python's
    /// `self.last`).
    pub last: &'a mut RunState,
    /// The request's slot stamps (Python's `stamps`); `slot_hint`/`stamp_slot` read and write it.
    pub stamps: Option<&'a mut RequestStamps>,
}

/// The owned mutable state a batched run carries between its phases — Python's `_generate_batched`
/// locals. The request's borrows (`progress`/`last`/`text`/`stamps`) ride in [`BatchRequest`].
pub(super) struct Batched {
    /// The held prompt's token count (Python's `n`, the `_hold_prompt` answer): `size()` is this
    /// plus the tokens an earlier run of this request generated.
    pub(super) n: usize,
    pub(super) out: Vec<PickToken>,
    pub(super) pending: VecDeque<PickToken>,
    pub(super) extra: Vec<i64>,
    pub(super) meet: Vec<usize>,
    pub(super) epoch: Vec<usize>,
    pub(super) turns: HashSet<usize>,
    pub(super) handle: i64,
    pub(super) held_gen: u64,
    pub(super) cap_limit: i64,
    pub(super) eff_prompt: Option<i64>,
    pub(super) eff_cap_seen: bool,
    pub(super) resume_synced: bool,
    pub(super) slot: Option<usize>,
    pub(super) slot_gen: Option<u64>,
    pub(super) reserved: Option<usize>,
    pub(super) reserved_gen: Option<u64>,
    pub(super) solo_slot: Option<usize>,
    pub(super) run0: usize,
    pub(super) admit0: usize,
    pub(super) run_size: usize,
    pub(super) phase: Phase,
    pub(super) stop_sent: bool,
    pub(super) place: usize,
    pub(super) yields: usize,
    pub(super) solo_again: usize,
    pub(super) carry: [i64; 3],
    pub(super) first: Vec<i64>,
    pub(super) last0_gen: u64,
    pub(super) holding: bool,
    pub(super) born: u64,
    pub(super) ctl_result: Option<CtlResult>,
    pub(super) ctl_yielded: Option<(usize, i64)>,
    pub(super) ctl_erred: bool,
    pub(super) received: i64,
}

/// Python's `size()`: the held prompt's tokens plus the tokens an earlier run of this request
/// generated.
pub(super) fn batched_size(n: usize, extra: &[i64]) -> usize {
    n + extra.len()
}

/// Python's `meets()`: what each slot still covers of the prompt — nothing once the slot changed.
pub(super) fn batched_meets(state: &Batched, slot_epoch: &[usize]) -> Vec<usize> {
    (0..state.meet.len())
        .map(|b| {
            let covers = state.epoch.get(b) == slot_epoch.get(b);
            if covers {
                state.meet[b]
            } else {
                0
            }
        })
        .collect()
}

/// Python's `note(slot)`: the slot now holds a start of the prompt — its own run's tokens.
pub(super) fn batched_note(state: &mut Batched, slot: usize, slot_held: &[usize], slot_epoch: &[usize]) {
    if let (Some(m), Some(e)) = (slot_held.get(slot), slot_epoch.get(slot)) {
        if slot < state.meet.len() {
            state.meet[slot] = *m;
            state.epoch[slot] = *e;
        } else {
            state.meet.resize(slot + 1, 0);
            state.epoch.resize(slot + 1, 0);
            state.meet[slot] = *m;
            state.epoch[slot] = *e;
        }
    }
}

/// Python's `_read_moved` (`process_control.py:626`): the prompt read went past its high-water
/// position, so the shared batch progress moves — a slot that waits behind the read gets a fresh
/// deadline instead of expiring on an engine that is still reading.
pub(super) fn read_moved(ctx: &BatchCtx<'_>) {
    ctx.run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress = monotonic_secs();
}

/// Python's `sync_resume` (`process_batch.py:75`): fold the request's RESUME/cap/prompt figures
/// into the answer cap and the effective figures, once per run. `base_out` is the tokens this
/// request had generated before the read (`run0`/`admit0`).
pub(super) fn sync_resume(progress: &mut PromptProgress, state: &mut Batched, last: &mut RunState, base_out: usize) {
    if state.resume_synced {
        return;
    }
    let pp = progress.prompt_progress();
    if pp.cap.is_none() && pp.prompt.is_none() {
        return;
    }
    state.resume_synced = true;
    if let Some(prompt) = pp.prompt {
        // Python: `eff_prompt = max(1, int(pp["prompt"]) - base_out)`
        state.eff_prompt = Some((prompt - base_out as i64).max(1));
    }
    if let Some(cap) = pp.cap {
        state.cap_limit = state.cap_limit.min(base_out as i64 + cap);
        state.eff_cap_seen = true;
    }
    progress.set_resume_effective(
        state.eff_prompt,
        if state.eff_cap_seen { Some(state.cap_limit) } else { None },
    );
    stamp_eff_last(state, last);
}

/// Python's `stamp_eff` (`process_batch.py:91`): record the effective cap/prompt on `last` once a
/// fresh run has rebound it (Python's `self.last is not last0`, read as the durable generation).
pub(super) fn stamp_eff_last(state: &Batched, last: &mut RunState) {
    if last.last_gen == state.last0_gen {
        return; // `last is last0`: no fresh run has rebound it yet.
    }
    if state.eff_cap_seen {
        last.last.effective_cap = Some(state.cap_limit);
    }
    if let Some(eff_prompt) = state.eff_prompt {
        last.last.effective_prompt = Some(eff_prompt);
    }
}

/// Python's `attach` (`process_batch.py:46`): the control lines are held, so re-hold the prompt if
/// the engine restarted and re-read what its slots cover of it when the epoch moved on.
pub(super) fn attach(ctx: &BatchCtx<'_>, req: &mut BatchRequest<'_>, state: &mut Batched, do_match: bool) -> Result<(), SoloFailure> {
    let cur_gen = ctx.gen.load(Ordering::SeqCst);
    if state.held_gen != cur_gen {
        // The engine restarted while this request waited: hold the prompt again.
        let payload = match req.text.as_deref() {
            Some(text) => prompt_payload(&text.body, &text.header_words()),
            None => prompt_ids_payload(&req.ids, req.embeddings.is_some()),
        };
        let (handle, _n) = hold_prompt(ctx, &payload, req.text.as_deref_mut())?;
        state.handle = handle;
        state.held_gen = cur_gen;
        state.meet = Vec::new();
        state.epoch = Vec::new();
        state.turns = HashSet::new();
    }
    let slot_epoch: Vec<usize> = ctx.slots.lock().unwrap_or_else(|e| e.into_inner()).epoch.clone();
    if do_match && (state.meet.is_empty() || state.epoch != slot_epoch) {
        let snap = slot_epoch.clone();
        let (meet, turns) = meet(ctx, state.handle)?;
        state.meet = meet;
        state.turns = turns;
        state.epoch = snap;
    }
    Ok(())
}

// ===========================================================================
// The batched body: `generate_batched` (process_batch.py:19) and the inlined
// `_control` generator (process_control.py:520).
// ===========================================================================

/// Python's `self._send(text)` (`process_control.py:501`): write a line to the engine's stdin; a
/// gone pipe is the engine's death.
pub(super) fn send(ctx: &BatchCtx<'_>, text: &str) -> Result<(), SoloFailure> {
    ctx.run
        .write_stdin(&format!("{text}\n"))
        .map_err(|_| died(ctx))
}

/// Whether the request carries an embeddings handle (Python's `embeddings`, a falsy value for none).
pub(super) fn has_embeddings(request: &BatchRequest<'_>) -> bool {
    request.embeddings.map_or(false, |e| !e.is_empty())
}

/// Python's `can_yield()` (`process_batch.py:75`): a media prompt yields only when the engine says
/// a prefill may yield media.
pub(super) fn can_yield(request: &BatchRequest<'_>, ctx: &BatchCtx<'_>) -> bool {
    if !has_embeddings(request) {
        return true;
    }
    ctx.info
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get("prefill_yield_media")
        .and_then(|value| int_fact(value))
        == Some(1)
}

/// Python's `turns` set as a slice: `pick_slot`/`note_slot_choice` only test membership.
pub(super) fn sorted_turns(state: &Batched) -> Vec<usize> {
    let mut turns: Vec<usize> = state.turns.iter().copied().collect();
    turns.sort_unstable();
    turns
}

/// Python's `while pending: t = pending.pop(0); out.append(t); yield t` — the token flush that
/// follows every control-line event, with the `sync_resume` that precedes it when `sync_base` is
/// given and the queue is not empty. `Err(())` is the consumer's GeneratorExit.
pub(super) fn flush_pending(
    request: &mut BatchRequest<'_>,
    state: &mut Batched,
    sync_base: Option<usize>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), ()> {
    if let Some(base) = sync_base {
        if !state.pending.is_empty() {
            sync_resume(request.progress, state, request.last, base);
        }
    }
    while let Some(token) = state.pending.pop_front() {
        state.out.push(token.clone());
        if let SoloFlow::Stop = emit(SoloYield::Token(token)) {
            return Err(());
        }
    }
    Ok(())
}

/// Detaches a wake callback when it goes out of scope — Python's `_control` finally
/// (`process_control.py:622`), which runs on every exit path including an early `?`.
pub(super) struct WakeDetach(pub(super) Box<dyn Fn() + Send>);

impl Drop for WakeDetach {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// Python's `ask_yield` (`process_batch.py:345`) and the solo heartbeat's BYIELD
/// (`process_batch.py:185`): a much shorter waiting request moves this read aside. The solo variant
/// also reserves the slot the partial read waits in; `asked` (Python's `yield_sent`/`asked`) makes it
/// happen once per read.
pub(super) fn byield(
    ctx: &BatchCtx<'_>,
    request: &BatchRequest<'_>,
    state: &mut Batched,
    mode: CtlMode,
    asked: &mut bool,
) -> Result<(), SoloFailure> {
    let size = batched_size(state.n, &state.extra);
    let eligible = match mode {
        CtlMode::Solo => {
            !*asked
                && state.out.is_empty()
                && can_yield(request, ctx)
                && (state.yields as i64) < YIELDS_MAX
                && {
                    let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    st.shorter_waiting(size, if state.solo_slot.is_none() { 2 } else { 1 })
                }
        }
        CtlMode::Batch => {
            !*asked
                && can_yield(request, ctx)
                && (state.yields as i64) < YIELDS_MAX
                && {
                    let st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    st.shorter_waiting(size, 1)
                }
        }
    };
    if !eligible {
        return Ok(());
    }
    match mode {
        CtlMode::Solo => {
            // Python 187-195: the slot the partial read waits in, reserved on the first ask.
            if state.solo_slot.is_none() {
                let picked = {
                    let mut st = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                    let meets = batched_meets(state, &st.epoch);
                    let turns = sorted_turns(state);
                    let picked =
                        st.pick_slot(&meets, size, request.session, request.pin_session, &turns, None);
                    if let Some(slot) = picked {
                        st.note_slot_choice(slot, &meets, size, request.session, &turns);
                        st.busy[slot] = true;
                        st.claim_slot(slot, request.session);
                    }
                    picked
                };
                if let Some(slot) = picked {
                    state.reserved = Some(slot);
                    state.reserved_gen = Some(ctx.gen.load(Ordering::SeqCst));
                }
            }
            // Python 196-198: a solo run in a slot parks its read in that slot.
            if let Some(slot) = state.reserved {
                send(ctx, &format!("BYIELD {slot}"))?;
                *asked = true;
            }
        }
        CtlMode::Batch => {
            // Python 349-350: the slot's own read gives way.
            if let Some(slot) = state.slot {
                send(ctx, &format!("BYIELD {slot}"))?;
            }
            *asked = true;
        }
    }
    Ok(())
}

/// What a control read ends on (Python's `_control` returning): `Ended` at its terminator (DONE in
/// solo, BADM/BWAIT in batch — `state.ctl_result` says which), `Left` at the consumer's
/// GeneratorExit.
pub(super) enum ControlEnd {
    Ended,
    Left,
}

/// The consumer's answer to a heartbeat yield: `Stop` ends the read (Python's GeneratorExit).
#[inline]
pub(super) fn left_on_stop(flow: SoloFlow) -> Option<ControlEnd> {
    match flow {
        SoloFlow::Stop => Some(ControlEnd::Left),
        SoloFlow::Continue => None,
    }
}
