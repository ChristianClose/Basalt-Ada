#[allow(unused_imports)]
use super::*;

/// What a slot drain ended on (Python's `_release_slot_when_done`'s `drain`'s `"done"` /
/// `"gone"` / `"wait"`).
pub(super) enum DrainState {
    /// The slot's `BDONE` came; its fields (the whole line split) are the answer.
    Done(Vec<String>),
    /// The engine ended or restarted under the drain.
    Gone,
    /// The wait ran out before the BDONE came.
    Wait,
}

/// The engine's liveness seams a slot drain reads (Python's `self.alive`, `self.gen`,
/// `self.batch_progress`, `self.silence_s`), so the synchronous and the background drains share
/// one body.
pub(super) struct DrainSeams<'a> {
    pub(super) is_current: &'a dyn Fn() -> bool,
    pub(super) alive: &'a dyn Fn() -> bool,
    pub(super) batch_progress: &'a dyn Fn() -> f64,
    pub(super) on_silence: &'a dyn Fn(&str) -> SoloFailure,
}

/// Python's `_release_slot_when_done`'s `drain(end, stop_ev)`: read the slot's queue until its
/// BDONE, the engine's end, `stop_ev` firing, or `end`. A `BT` window adds its tokens to
/// `received`; the silence deadline is the engine's shared batch progress.
pub(super) fn drain_slot(
    q: &crate::engine_run::Queue,
    slot: usize,
    end: f64,
    stop_ev: Option<&WakeEvent>,
    silence_s: f64,
    seams: &DrainSeams<'_>,
    received: &mut Option<i64>,
) -> DrainState {
    let mut heard = monotonic_secs();
    loop {
        if monotonic_secs() >= end {
            return DrainState::Wait;
        }
        // Python: `if self.slot_q is not slots or self.starting: return "gone", None` — the
        // engine restarted under the drain; the new run's queues stand in.
        if !(seams.is_current)() {
            return DrainState::Gone;
        }
        if let Some(stop_ev) = stop_ev {
            if stop_ev.is_set() {
                return DrainState::Wait;
            }
            // Python: `if stop_ev is not None and not self.alive(): return "gone", None`.
            if !(seams.alive)() {
                return DrainState::Gone;
            }
        }
        let step = if stop_ev.is_some() {
            SLOT_DRAIN_STEP_S
        } else {
            SLOT_DRAIN_LONG_STEP_S
        };
        let mut wait = if end.is_finite() {
            let rem = (end - monotonic_secs()).clamp(0.0, step.as_secs_f64());
            Duration::from_secs_f64(rem)
        } else {
            step
        };
        if silence_s > 0.0 && silence_s.is_finite() {
            // Python: `deadline = max(heard, batch_progress) + silence; wait = min(wait,
            //          deadline - now)`.
            let deadline = heard.max((seams.batch_progress)()) + silence_s;
            let rem = deadline - monotonic_secs();
            if rem.is_finite() {
                wait = wait.min(Duration::from_secs_f64(rem.max(0.0)));
            }
        }
        match q.get_timeout(wait) {
            Ok(QueueItem::Line(line)) => {
                heard = monotonic_secs();
                // Python: `if received is not None and line.startswith("BT "):
                //          received += len(line.split()) - 2`.
                if let Some(received) = received.as_mut() {
                    if line.starts_with("BT ") {
                        *received +=
                            line.split_whitespace().count().saturating_sub(2) as i64;
                    }
                }
                if line.starts_with("BDONE ") {
                    // Python: `f = line.split(); return "done", f` — the whole line, `BDONE`
                    // included, exactly as `check_bdone`/`note_bdone` index it.
                    return DrainState::Done(line.split_whitespace().map(str::to_string).collect());
                }
            }
            Ok(QueueItem::Wake) => continue,
            Ok(QueueItem::Eof) => return DrainState::Gone,
            Err(_) => {
                // Python: the silence deadline passed — `_batch_timeout` retires the engine (its
                // exception object is built and dropped: the drain reads `"gone"` and the slot is
                // freed as gone).
                if silence_s > 0.0
                    && monotonic_secs() >= heard.max((seams.batch_progress)()) + silence_s
                {
                    let _failure = (seams.on_silence)(
                        &format!("the engine stopped answering BSTOP for slot {slot}"),
                    );
                    return DrainState::Gone;
                }
            }
        }
    }
}

/// Python's `_release_slot_when_done`'s `free(fields)`: the slot's bookkeeping ends — its draft
/// counts and BDONE check from the fields when they came, the hold the prompt plus what the slot
/// generated, and the slot free for the next request. Returns the fields when they came.
pub(super) fn free_slot(
    slots: &Mutex<SlotState>,
    slots_cv: &Condvar,
    slot_drafts: &Mutex<HashMap<usize, SlotDrafts>>,
    slot: usize,
    prompt_size: Option<i64>,
    received: Option<i64>,
    fields: Option<&[String]>,
    cancelled: bool,
    current: bool,
) -> Option<Vec<String>> {
    let mut state = slots.lock().unwrap_or_else(|e| e.into_inner());
    // Python: `if self.slot_q is not slots or self.starting: return None` — the engine restarted
    // under the release; the new run's slot bookkeeping stands.
    if !current {
        return None;
    }
    let mut out = None;
    if let Some(fields) = fields {
        let words: Vec<&str> = fields.iter().map(String::as_str).collect();
        // Python: `self._note_bdone(slot, fields)` (under `_slot_drafts_lock`).
        note_bdone(
            &mut *slot_drafts.lock().unwrap_or_else(|e| e.into_inner()),
            slot,
            &words,
            wall_clock_secs(),
        );
        if let Some(received) = received {
            // Python: `self._check_bdone(slot, fields, received, cancelled, stop_sent=True)`
            // inside the try — a mismatch raises out of `free`, but the finally frees the slot
            // either way; the request is already leaving, so the raise has nowhere to go.
            let _mismatch = check_bdone(slot, &words, received, cancelled, true);
        }
        out = Some(fields.to_vec());
    }
    // Python: `generated = int(fields[2]) if fields and len(fields) > 2 and fields[2].isdigit()
    //          else 0; self._hold(slot, prompt_size + generated - 1
    //          if prompt_size is not None and generated else 0, cancelled=cancelled)`.
    let generated: i64 = fields
        .and_then(|fields| fields.get(2))
        .filter(|word| is_digit_word(word))
        .and_then(|word| word.parse().ok())
        .unwrap_or(0);
    let count = match (prompt_size, generated) {
        (Some(size), generated) if generated != 0 => size + generated - 1,
        _ => 0,
    };
    state.hold(slot, count, cancelled);
    // Python's `finally: self.slot_busy[slot] = False; self.slot_cv.notify_all()`.
    state.busy[slot] = false;
    slots_cv.notify_all();
    out
}

/// What releasing a slot's request produced (Python's `_release_slot_when_done`'s return).
#[derive(Debug)]
pub enum SlotRelease {
    /// Python's `free(fields)` ran within the call: the slot is free. The `BDONE` fields when the
    /// slot ended, `None` when it had not (the engine's end frees it too).
    Freed(Option<Vec<String>>),
    /// The slot has not ended and the caller's wait ran out: [`SlotBackground::run`] keeps
    /// draining the slot's queue and frees it when its BDONE comes (Python's daemon thread).
    Background(SlotBackground),
}

/// The background half of a slot release (Python's `threading.Thread(target=wait, daemon=True)`):
/// the slot's queue, the slot bookkeeping and the engine's generation, owned — the thread outlives
/// the request that started it.
pub struct SlotBackground {
    pub(super) run: Arc<EngineRun>,
    pub(super) q: Arc<crate::engine_run::Queue>,
    pub(super) slots: Arc<Mutex<SlotState>>,
    pub(super) slots_cv: Arc<Condvar>,
    pub(super) slot_drafts: Arc<Mutex<HashMap<usize, SlotDrafts>>>,
    pub(super) slot: usize,
    pub(super) prompt_size: Option<i64>,
    pub(super) received: Option<i64>,
    pub(super) cancel: Option<Arc<WakeEvent>>,
    pub(super) gen: Arc<AtomicU64>,
    pub(super) born: u64,
    pub(super) silence_s: f64,
}

/// The handles the background release owns; the queue/run state itself prints nothing useful.
impl std::fmt::Debug for SlotBackground {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotBackground")
            .field("slot", &self.slot)
            .field("prompt_size", &self.prompt_size)
            .field("received", &self.received)
            .field("born", &self.born)
            .field("silence_s", &self.silence_s)
            .finish_non_exhaustive()
    }
}

impl SlotBackground {
    /// Python's `wait()`: drain the slot's queue for as long as it takes, then free the slot.
    /// Blocking — the caller spawns it (Python's daemon thread; this port's caller spawns a
    /// thread or a blocking task).
    pub fn run(self) {
        let SlotBackground {
            run,
            q,
            slots,
            slots_cv,
            slot_drafts,
            slot,
            prompt_size,
            mut received,
            cancel,
            gen,
            born,
            silence_s,
        } = self;
        let is_current = move || gen.load(Ordering::SeqCst) == born;
        let alive = || true;
        let batch_progress = || run.state().lock().unwrap().batch_progress;
        let on_silence = |what: &str| -> SoloFailure { retire_silent(&run, what) };
        let seams = DrainSeams {
            is_current: &is_current,
            alive: &alive,
            batch_progress: &batch_progress,
            on_silence: &on_silence,
        };
        // Python: `_, fields = drain(float("inf")); free(fields)` — unbounded, no stop event.
        let state = drain_slot(&q, slot, f64::INFINITY, None, silence_s, &seams, &mut received);
        let fields = match state {
            DrainState::Done(fields) => Some(fields),
            DrainState::Gone | DrainState::Wait => None,
        };
        let cancelled = cancel
            .as_ref()
            .map_or(false, |cancel| cancel.is_set());
        let _freed = free_slot(
            &slots,
            &slots_cv,
            &slot_drafts,
            slot,
            prompt_size,
            received,
            fields.as_deref(),
            cancelled,
            is_current(),
        );
    }
}

/// Python's `EngineSlots._release_slot_when_done` (`process_slots.py:34`): BSTOP a slot whose
/// consumer left and free it at its BDONE. Waits up to `wait_s` (or, while `cancel` is unset,
/// until the slot finishes or `cancel` fires) and returns the BDONE fields (`None` when the slot
/// has not ended: [`SlotRelease::Background`] frees it then). When supplied, `received` includes
/// the entire BT window where the consumer stopped.
pub fn release_slot_when_done(
    ctx: &BatchCtx<'_>,
    slot: usize,
    prompt_size: Option<i64>,
    wait_s: f64,
    cancel: Option<&Arc<WakeEvent>>,
    born: u64,
    mut received: Option<i64>,
) -> SlotRelease {
    // Python: `with self.slot_cv: if self.starting or (born is not None and self.gen != born)
    //          or slot >= len(self.slot_q): return None`. (`starting` is false throughout this
    // port: a restart swaps the run under the generation check.)
    {
        let state = ctx.slots.lock().unwrap_or_else(|e| e.into_inner());
        if slot >= ctx.run.queues().slot_q.len() || state.gen != born as usize {
            return SlotRelease::Freed(None);
        }
    }
    // Python: `self._send(f"BSTOP {slot}", target=target)` — an `EngineDied` is swallowed: the
    // engine's end is the drain's `"gone"` below.
    let _sent = ctx.run.write_stdin(&format!("BSTOP {slot}\n"));

    let q = Arc::clone(&ctx.run.queues().slot_q[slot]);
    let silence_s = ctx.silence_s;
    let seams = DrainSeams {
        is_current: ctx.is_current,
        alive: ctx.alive,
        batch_progress: ctx.batch_progress,
        on_silence: &|what: &str| batch_timeout(ctx, what),
    };

    // Python: `if cancel is not None and not cancel.is_set(): drain(inf, stop_ev=cancel)` — the
    // consumer's cancel wakes the drain; otherwise the caller's bounded wait.
    let state = match cancel {
        Some(cancel) if !cancel.is_set() => {
            drain_slot(&q, slot, f64::INFINITY, Some(cancel), silence_s, &seams, &mut received)
        }
        _ => {
            if wait_s > 0.0 {
                drain_slot(
                    &q,
                    slot,
                    monotonic_secs() + wait_s,
                    None,
                    silence_s,
                    &seams,
                    &mut received,
                )
            } else {
                DrainState::Wait
            }
        }
    };
    let current = (ctx.is_current)();
    if !matches!(state, DrainState::Wait) {
        let fields = match state {
            DrainState::Done(fields) => Some(fields),
            DrainState::Gone | DrainState::Wait => None,
        };
        let cancelled = cancel.map_or(false, |cancel| cancel.is_set());
        return SlotRelease::Freed(free_slot(
            ctx.slots,
            ctx.slots_cv,
            ctx.slot_drafts,
            slot,
            prompt_size,
            received,
            fields.as_deref(),
            cancelled,
            current,
        ));
    }
    // Python: the daemon thread — `threading.Thread(target=wait, daemon=True).start()`.
    SlotRelease::Background(SlotBackground {
        run: Arc::clone(ctx.run),
        q,
        slots: Arc::clone(ctx.slots),
        slots_cv: Arc::clone(ctx.slots_cv),
        slot_drafts: Arc::clone(ctx.slot_drafts),
        slot,
        prompt_size,
        received,
        cancel: cancel.map(Arc::clone),
        gen: Arc::clone(ctx.gen),
        born,
        silence_s,
    })
}
