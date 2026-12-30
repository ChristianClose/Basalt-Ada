#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The IO half of `EngineSlots` (`process_slots.py`) and the control-line exchanges
//
// Python's `EngineSlots` is a mixin on `ProcessEngine`: its IO methods (`_take_control`,
// `_release_control`, `_hold_prompt`, `_meet`, `_release_slot_when_done`) read the engine's pipe
// and the `EngineSlots` state under `self.slot_cv`. Here the state is the engine's held
// [`SlotState`] and the pipe is the engine's shared batch run ([`EngineRun`]); [`BatchCtx`]
// bundles the two with the engine's liveness seams, exactly as the Python methods reach
// `self.proc`/`self.alive`/`self.gen`/`self.silence_s`.
// ---------------------------------------------------------------------------

/// Python's `self.ctl` (`process.py`): the control-line semaphore — one request holds the control
/// lines at a time. `_take_control` acquires it, `_release_control` gives it back.
pub struct Ctl {
    pub(super) free: Mutex<bool>,
    pub(super) cv: Condvar,
}

impl Ctl {
    /// A fresh control semaphore: the control lines are free.
    pub fn new() -> Self {
        Self {
            free: Mutex::new(true),
            cv: Condvar::new(),
        }
    }

    /// Python's `self.ctl.acquire(timeout=...)`: take the control lines, waiting up to `timeout`.
    /// `true` — the lines are this caller's, and stay taken until [`Ctl::release`].
    pub fn acquire_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *free {
                *free = false;
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(free, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            free = guard;
        }
    }

    /// Python's `self.ctl.release()`: the control lines are free again.
    pub fn release(&self) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        *free = true;
        self.cv.notify_one();
    }
}

/// Python's `self.ctl.acquire(timeout=0.5)` in `_take_control`: the acquire wait.
pub(super) const CTL_ACQUIRE_S: Duration = Duration::from_millis(500);
/// Python's `self.slot_cv.wait(timeout=0.5)` in `_take_control`: the wait between turn checks.
pub(super) const SLOT_WAIT_S: Duration = Duration::from_millis(500);
/// Python's `_hold_prompt`'s read poll: it re-checks the engine's state at most every second.
pub(super) const PROMPT_POLL_S: Duration = Duration::from_secs(1);
/// Python's `_drain_control`'s read wait (`wait = 1.0 if not silence else ...`).
pub(super) const DRAIN_POLL_S: Duration = Duration::from_secs(1);
/// Python's `_release_slot_when_done`'s drain step while `cancel` is unset (0.2 s) — the cancel is
/// checked often so a cancelling consumer's slot is freed promptly.
pub(super) const SLOT_DRAIN_STEP_S: Duration = Duration::from_millis(200);
/// ... and otherwise (5.0 s): nothing but the slot's own BDONE ends the bounded wait.
pub(super) const SLOT_DRAIN_LONG_STEP_S: Duration = Duration::from_secs(5);

/// The engine-side context the batched path's IO methods read: the engine's shared batch run and
/// its slot machinery, the control semaphore and the prompt lock, and the engine's liveness
/// seams. It mirrors the `ProcessEngine` attributes `process_slots.py` touches (`self.proc`,
/// `self.slot_q`, `self.slot_cv`, `self.ctl`, `self.prompt_lock`, `self.gen`, `self.alive`,
/// `self.silence_s`, `self.batch_progress`), so the ported methods stay traceable to it.
pub struct BatchCtx<'a> {
    /// The engine's shared batch run — its queues and stdin/child (Python's `self._run`, which a
    /// batched request captures at its start).
    pub run: &'a Arc<EngineRun>,
    /// The engine's slot bookkeeping (Python's `EngineSlots` state under `self.slot_cv`).
    pub slots: &'a Arc<Mutex<SlotState>>,
    /// Python's `self.slot_cv`.
    pub slots_cv: &'a Arc<Condvar>,
    /// Python's `self.ctl`.
    pub ctl: &'a Arc<Ctl>,
    /// Python's `self.prompt_lock`.
    pub prompt_lock: &'a Arc<Mutex<()>>,
    /// The engine's slot draft counts (Python's `self.slot_drafts` under `_slot_drafts_lock`).
    pub slot_drafts: &'a Arc<Mutex<HashMap<usize, SlotDrafts>>>,
    /// The engine's generation, shared (Python's `self.gen`).
    pub gen: &'a Arc<AtomicU64>,
    /// Whether the captured generation is still the engine's (Python's `self.gen` unchanged and
    /// `self._run is run`): false once a restart moved on.
    pub is_current: &'a dyn Fn() -> bool,
    /// Whether the engine's child is up (Python's `self.alive()`).
    pub alive: &'a dyn Fn() -> bool,
    /// Why the engine ended (Python's `self.death_note()`), for the death messages.
    pub death_note: &'a dyn Fn() -> String,
    /// The shared batch progress moment, seconds (Python's `self.batch_progress`).
    pub batch_progress: &'a dyn Fn() -> f64,
    /// The silence allowance, seconds (Python's `self.silence_s`); `0.0` waits forever.
    pub silence_s: f64,
    /// The engine's `INFO` facts (Python's `self.info`): `solo_any_slot`, `slot0_solo`,
    /// `continuous`, `prefill_yield_media`, `slot_context`, `text_prompt`. Read-only during a run.
    pub info: &'a Mutex<HashMap<String, String>>,
    /// The model's `--max-context` (Python's `self.max_context`): a slot's room default.
    pub max_context: i64,
    /// The engine's run figures (Python's `tl.windows`/`tl.tokens` through `_count_window`/
    /// `_reset_windows`): the batched path counts a run's `BT` windows here, and
    /// [`EngineFacts::window_stats`] reads them back.
    pub run_figs: &'a Mutex<crate::engine::RunFigures>,
}

/// Python's `EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")`: the
/// engine is gone under the request. This port words it with the engine's death note — the same
/// stand-in the solo path's death messages take (the child's exit code is not retained until the
/// lifecycle port lands).
pub(super) fn died(ctx: &BatchCtx<'_>) -> SoloFailure {
    let note = (ctx.death_note)();
    if note.is_empty() {
        SoloFailure::Died("the engine stopped unexpectedly".to_string())
    } else {
        SoloFailure::Died(format!("the engine stopped unexpectedly ({note})"))
    }
}

/// Python's `_mark_silent` + `_kill_silent` (`process.py:842`): the run is over and silent, and
/// the child is ended (best effort — Python's `except (OSError, AttributeError, TimeoutExpired)`).
pub(super) fn retire_silent(run: &EngineRun, what: &str) -> SoloFailure {
    {
        let mut state = run.state().lock().unwrap();
        state.silent_note = Some(SILENT_NOTE.to_string());
        state.ended = true;
    }
    if let Some(proc) = run.proc() {
        proc.kill();
        let _ = proc.wait(Duration::from_secs(KILL_WAIT_S));
    }
    SoloFailure::Silent(format!("{what}; the server ended the engine"))
}

/// Python's `EngineControl._batch_timeout` (`process_control.py`): retire the engine whose reply
/// timed out, even if another request is restarting it. When the engine is already gone or a
/// restart moved on, it is the plain [`SoloFailure::Died`].
pub(super) fn batch_timeout(ctx: &BatchCtx<'_>, what: &str) -> SoloFailure {
    // Python: `with self.slot_cv: if self.proc is not proc or not self.alive(): return
    //          EngineDied("the engine ended while the server waited for its reply")`.
    if !(ctx.is_current)() || !(ctx.alive)() {
        return SoloFailure::Died("the engine ended while the server waited for its reply".to_string());
    }
    // Python: `self._mark_silent(); self._kill_silent(proc)`.
    retire_silent(ctx.run, what)
}

/// Wall-clock seconds since the UNIX epoch (Python's `time.time()`), for the slot draft stamps.
pub(super) fn wall_clock_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

/// What waiting for the control lines produced (Python's `_take_control` returns True/False or
/// raises).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlTurn {
    /// Python's `return True`: the control lines are this request's — the caller releases them
    /// with [`release_control`].
    Acquired,
    /// Python's `return False`: the request was cancelled while it waited.
    Cancelled,
    /// The consumer left during a heartbeat (Python's `GeneratorExit` at the heartbeat yield):
    /// the waiter's `finally` has run; the request ends as the consumer left it.
    ConsumerLeft,
}

/// Python's `EngineSlots._take_control` (`process_slots.py:209`): wait for the control lines,
/// heartbeating (Python's `yield None`) every [`HEARTBEAT_S`] of waiting;
/// `Ok(ControlTurn::Cancelled)` when cancelled, `Err` when the engine died while waiting.
/// `after_epoch` (Python's parameter of the same name): this read gave way — requests under half
/// its length pass it; longer ones wait for it, so long reads do not take turns.
pub fn take_control(
    ctx: &BatchCtx<'_>,
    cancel: &WakeEvent,
    plen: usize,
    after_epoch: Option<usize>,
    beat: &mut dyn FnMut() -> SoloFlow,
) -> Result<ControlTurn, SoloFailure> {
    let entry = WaitEntry::new(plen, after_epoch.is_some());

    // Python's `shorter()` (the waiter itself excluded by identity — its `id`): a much shorter
    // request waits.
    let shorter = |state: &SlotState| {
        state
            .wait_lens
            .iter()
            .any(|e| e.id != entry.id && e.plen * 2 <= plen)
    };
    // Python's `gave_way()`: a read this request may not pass waits.
    let gave_way = |state: &SlotState| {
        !entry.gave_way
            && state
                .wait_lens
                .iter()
                .any(|e| e.gave_way && e.plen < plen * 2)
    };

    {
        let mut state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        state.waiting += 1;
        state.wait_lens.push(entry);
    }
    let mut beat_at = monotonic_secs();
    let mut acquired = false;
    // Every `break` below assigns `outcome` exactly once and then leaves the loop, so the
    // binding is initialised once per path: no pre-seeded value and no `mut` are warranted.
    let outcome;
    loop {
        // Python: `if not self.alive() and not self.starting: raise EngineDied(...)` — `starting`
        // is false throughout this port (a restart swaps the run under the generation check).
        if !(ctx.alive)() {
            outcome = Err(SoloFailure::Died(
                "the engine stopped while this request waited; it was not sent".to_string(),
            ));
            break;
        }
        let mut turn = {
            let state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            match after_epoch {
                None => true,
                Some(epoch) => state.ctl_epoch > epoch || !shorter(&state),
            }
        };
        if turn && ctx.ctl.acquire_timeout(CTL_ACQUIRE_S) {
            // A much shorter waiting request goes first: a decoder asking again is not held
            // behind long reads.
            let behind = {
                let state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
                shorter(&state) || gave_way(&state)
            };
            if (ctx.alive)() && !behind {
                acquired = true;
                outcome = Ok(ControlTurn::Acquired);
                break;
            }
            // Died or restarting while acquiring, or another goes first.
            ctx.ctl.release();
            turn = false;
        }
        if !turn {
            let state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            let (_guard, _waited) = ctx
                .slots_cv
                .wait_timeout(state, SLOT_WAIT_S)
                .unwrap_or_else(|e| e.into_inner());
        }
        if cancel.is_set() {
            outcome = Ok(ControlTurn::Cancelled);
            break;
        }
        if monotonic_secs() - beat_at >= HEARTBEAT_S {
            beat_at = monotonic_secs();
            if let SoloFlow::Stop = beat() {
                outcome = Ok(ControlTurn::ConsumerLeft);
                break;
            }
        }
    }
    // Python's `finally`: the waiter leaves the line; an acquired one announces itself so the
    // next waiter's turn check passes.
    {
        let mut state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        state.waiting = state.waiting.saturating_sub(1);
        // Python: `if entry in self.wait_lens: self.wait_lens.remove(entry)` — removal by the
        // `(plen, gave_way)` pair Python compares, the first match (Python's `list.remove`).
        if let Some(index) = state
            .wait_lens
            .iter()
            .position(|e| e.plen == entry.plen && e.gave_way == entry.gave_way)
        {
            state.wait_lens.remove(index);
        }
        if acquired {
            state.admitting += 1;
            state.ctl_epoch += 1;
            ctx.slots_cv.notify_all();
        }
    }
    outcome
}

/// Python's `EngineSlots._release_control` (`process_slots.py:259`): give the control lines back
/// and let the next waiter in.
pub fn release_control(ctx: &BatchCtx<'_>) {
    {
        let mut state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        state.admitting = state.admitting.saturating_sub(1);
        ctx.slots_cv.notify_all();
    }
    ctx.ctl.release();
}

/// Python's `EngineSlots._hold_prompt` (`process_slots.py:303`): hand the engine the prompt once —
/// its text to tokenize ([`prompt_payload`]), or its ids ([`prompt_ids_payload`]). The engine
/// answers at once, whatever it is doing; the answer is `(handle, tokens)`. `ids_text` is the text
/// prompt when there is one — a refused prompt's error is explained with it (Python's
/// `ids.explain(err)`).
pub fn hold_prompt(
    ctx: &BatchCtx<'_>,
    payload: &str,
    ids_text: Option<&mut PromptText>,
) -> Result<(i64, i64), SoloFailure> {
    // Python: `with self.prompt_lock:` — the answers come in the order the prompts were sent.
    let _prompt_guard = ctx.prompt_lock.lock().unwrap_or_else(|e| e.into_inner());
    // Python: `proc, wlock = self.proc, self._wlock(); with wlock: q, gen = self.prompt_q,
    //          self.gen; proc.stdin.write(payload); proc.stdin.flush()`. `EngineRun::write_stdin`
    // holds the run's write lock; a gone pipe is the engine's death.
    let born = ctx.gen.load(Ordering::SeqCst);
    if ctx.run.write_stdin(payload).is_err() {
        return Err(died(ctx));
    }
    let silence_s = ctx.silence_s;
    let end = if silence_s > 0.0 {
        monotonic_secs() + silence_s
    } else {
        f64::INFINITY
    };
    let prompt_q = &ctx.run.queues().prompt_q;
    let line = loop {
        // Python: `line = q.get(timeout=max(0.0, min(1.0, end - time.monotonic())))`.
        let wait = Duration::from_secs_f64(
            (end - monotonic_secs()).max(0.0).min(PROMPT_POLL_S.as_secs_f64()),
        );
        match prompt_q.get_timeout(wait) {
            Ok(QueueItem::Line(line)) => break line,
            Ok(QueueItem::Wake) => continue,
            // Python's `q.get` returning `None` is the engine's end.
            Ok(QueueItem::Eof) => return Err(died(ctx)),
            Err(_) => {
                // Python: `if self.gen != gen or not self.alive(): raise EngineDied(...)`; then
                // the silence deadline's `_batch_timeout`.
                if ctx.gen.load(Ordering::SeqCst) != born || !(ctx.alive)() {
                    return Err(died(ctx));
                }
                if monotonic_secs() >= end {
                    return Err(batch_timeout(ctx, "the engine did not answer the held prompt"));
                }
            }
        }
    };
    match parse_prompt_reply(&line) {
        PromptReply::Held { handle, tokens } => Ok((handle, tokens)),
        PromptReply::Refused(message) => {
            let shown = ids_text.map(|text| text.explain(&message));
            Err(SoloFailure::Request(request_err(&message, shown.as_deref())))
        }
        PromptReply::BadReply => Err(SoloFailure::Request(RequestError::Engine(format!(
            "the engine's reply to a prompt was not understood: {line}"
        )))),
    }
}

/// Python's `EngineControl._drain_control` (`process_control.py`): drain the control lines through
/// the reply, retiring the engine if the control stream goes quiet before its terminator. `until`
/// is the reply's first word (Python's `until: str | tuple`); `born` the engine generation the
/// caller was born in. `Ok(None)` — the engine ended or a restart moved on — is the caller's
/// [`died`]; a silence expiry is [`batch_timeout`]'s. A `DONE` line met on the way is folded into
/// `last` (Python's `self._parse_done`), its effective cap/prompt reading as unknown until the
/// request's own progress state fills them.
pub fn drain_control(
    ctx: &BatchCtx<'_>,
    until: &[&str],
    born: Option<u64>,
    mut last: Option<&mut RunState>,
) -> Result<Option<String>, SoloFailure> {
    let lines = &ctx.run.queues().lines;
    let silence_s = ctx.silence_s;
    let mut heard = monotonic_secs();
    let until_note = format!("{until:?}");
    loop {
        // Python: `if born is not None and (self.gen != born or not self.alive()): return None`.
        if let Some(born) = born {
            if ctx.gen.load(Ordering::SeqCst) != born || !(ctx.alive)() {
                return Ok(None);
            }
        }
        // Python: `wait = 1.0 if not silence else max(0.0, min(1.0, heard + silence - now))`.
        let wait = if silence_s > 0.0 {
            Duration::from_secs_f64(
                (heard + silence_s - monotonic_secs())
                    .max(0.0)
                    .min(DRAIN_POLL_S.as_secs_f64()),
            )
        } else {
            DRAIN_POLL_S
        };
        match lines.get_timeout(wait) {
            Ok(QueueItem::Line(line)) => {
                heard = monotonic_secs();
                if line.starts_with("DONE") {
                    if let Some(last) = last.as_deref_mut() {
                        last.parse_done(&line, None, None);
                    }
                }
                // Python: `if line.startswith(until) or line.startswith("ERR"): return line`.
                if until.iter().any(|prefix| line.starts_with(prefix)) || line.starts_with("ERR") {
                    return Ok(Some(line));
                }
            }
            Ok(QueueItem::Wake) => continue,
            Ok(QueueItem::Eof) => return Ok(None),
            Err(_) => {
                // Python: the control stream went quiet past the silence allowance — retire.
                if silence_s > 0.0 && monotonic_secs() >= heard + silence_s {
                    return Err(batch_timeout(
                        ctx,
                        &format!("the engine stopped answering while waiting for {until_note}"),
                    ));
                }
            }
        }
    }
}

/// Python's `EngineSlots._meet` (`process_slots.py:342`): the tokens each slot covers and the
/// slots whose latest turn this prompt keeps. The caller holds the control lines. The engine's
/// counts of what each idle slot holds also correct ours.
pub fn meet(ctx: &BatchCtx<'_>, handle: i64) -> Result<(Vec<usize>, HashSet<usize>), SoloFailure> {
    // Python: `self._send(f"PMATCH {handle}")`.
    if ctx.run.write_stdin(&format!("PMATCH {handle}\n")).is_err() {
        return Err(died(ctx));
    }
    // Python: `line = self._drain_control("PMATCH", born=born)`; `None` is the engine's end.
    let line =
        match drain_control(ctx, &["PMATCH"], Some(ctx.gen.load(Ordering::SeqCst)), None)? {
            Some(line) => line,
            None => return Err(died(ctx)),
        };
    let batch = ctx.slots.lock().unwrap_or_else(|e| e.into_inner()).batch;
    match parse_pmatch_reply(&line, batch) {
        PmatchReply::Matched(matched) => {
            // Python: `if not self.slot_busy[b]: self.slot_held[b] = held` — the engine corrects
            // what each idle slot holds.
            let mut state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
            for (slot, held) in matched.held.iter().enumerate() {
                if slot < state.busy.len() && !state.busy[slot] {
                    state.held[slot] = *held;
                }
            }
            Ok((matched.meet, matched.turns))
        }
        PmatchReply::Refused(message) => Err(SoloFailure::Request(request_err(&message, None))),
        PmatchReply::BadReply => Err(SoloFailure::Request(RequestError::Engine(format!(
            "the engine's reply to a prompt was not understood: {line}"
        )))),
    }
}
