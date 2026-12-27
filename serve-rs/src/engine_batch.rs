//! The batch-protocol codec: pure construction and parsing of the engine's batch and prompt-read
//! protocol lines.
//!
//! These are the line-level helpers the batched run (`EngineBatch.generate_batched`, `process_batch.py`)
//! and the `EngineSlots` IO methods (`process_slots.py`) build on, ported ahead of the IO machinery so
//! the protocol itself is pinned and testable without a live engine:
//!
//! * `_hold_prompt` — the `PROMPT`/`PROMPTI` payload and the engine's `PROMPT <handle> <n>` /
//!   `PROMPT ERR <msg>` reply.
//! * `_meet` — the engine's `PMATCH <handle> <match:held[:turn]> ...` reply.
//! * `_note_live` / `_note_read` — the `PL <position> <total> <ms> <tok/s>` read line.
//! * `_note_resume` — the `RESUME <reused> [<prompt> <cap>]` line.
//! * `generate_batched`'s `ref()` (where a `GEN` line keeps its ids) and `gen_keys()` (the grammar's
//!   prompt-end marker on a continued run).
//!
//! TODO(p4-engine-slots): the IO half below is ported; `EngineBatch.generate_batched` (the
//! batched generation loop) still follows. `#![allow(dead_code)]` until it lands.

#![allow(dead_code)] // TODO(p4-engine-slots): wired by the EngineSlots IO half + generate_batched

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::engine_control::{
    attach_wake, monotonic_secs, LineQueue, ProgressDeadline, ProgressPump, PumpOutcome,
    QueueEmpty, WakeEvent,
};
use crate::engine_lines::request_err;
use crate::engine_run::{EngineProc, EngineRun, Queue, QueueItem};
use crate::engine_solo::{SoloFailure, SoloFlow, SoloYield, HEARTBEAT_S, KILL_WAIT_S, SILENT_NOTE};
use crate::engine_slots::{
    check_bdone, fact_set, is_digit_word, RequestStamps, SlotState, WaitEntry, BDONE_WAIT_S,
    YIELDS_MAX,
};
use crate::engine_stats::{note_bdone, PromptProgress, RunState, SlotDrafts};
use crate::errors::RequestError;
use crate::logprobs::{self as logprobs, PickToken};
use crate::prompt::PromptText;

/// The `PROMPT` payload handing the engine a text prompt: `PROMPT <byte-len><header-words>\n<body>`
/// (Python `_hold_prompt`, the `PromptText` branch). `header_words` is the ` plain=a:b,... cut=c,...`
/// suffix `PromptText.header_words()` produces (empty when the prompt has no plain spans or cuts);
/// `<byte-len>` is the UTF-8 byte length of `body`.
pub fn prompt_payload(body: &str, header_words: &str) -> String {
    format!("PROMPT {}{}\n{}", body.len(), header_words, body)
}

/// The `PROMPTI` payload handing the engine an id prompt (a picture's request, a continued one):
/// `PROMPTI[ img] <comma-separated ids>\n` (Python `_hold_prompt`, the ids branch). `img` marks a
/// prompt whose embeddings should be kept.
pub fn prompt_ids_payload(ids: &[i64], embeddings: bool) -> String {
    let img = if embeddings { " img" } else { "" };
    let joined: Vec<String> = ids.iter().map(|token| token.to_string()).collect();
    format!("PROMPTI{} {}\n", img, joined.join(","))
}

/// The engine's answer to a held prompt.
#[derive(Clone, Debug, PartialEq)]
pub enum PromptReply {
    /// `PROMPT <handle> <n>` — the prompt is held as `handle` and counts `n` tokens.
    Held { handle: i64, tokens: i64 },
    /// `PROMPT ERR <msg>` — the engine refused the prompt; `msg` feeds `request_err`.
    Refused(String),
    /// A reply that is neither — Python raises `EngineError` (the reply was not understood).
    BadReply,
}

/// Parse the engine's reply to a held prompt (Python `_hold_prompt`'s reply handling). The message of
/// a `PROMPT ERR` reply is everything after the literal `PROMPT ERR ` prefix, trimmed, exactly as
/// Python slices `line[len("PROMPT ERR "):]`.
pub fn parse_prompt_reply(line: &str) -> PromptReply {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.get(1) == Some(&"ERR") {
        let rest = line.get("PROMPT ERR ".len()..).unwrap_or("");
        return PromptReply::Refused(rest.trim().to_string());
    }
    match (
        fields.get(1).and_then(|v| v.parse().ok()),
        fields.get(2).and_then(|v| v.parse().ok()),
    ) {
        (Some(handle), Some(tokens)) => PromptReply::Held { handle, tokens },
        _ => PromptReply::BadReply,
    }
}

/// What the engine's `PMATCH` reply says about each slot.
#[derive(Clone, Debug, PartialEq)]
pub struct PmatchMatch {
    /// Per slot: the tokens of the held prompt that slot's idle conversation covers.
    pub meet: Vec<usize>,
    /// The slots whose latest turn this prompt keeps (a `:turn` marker on their word).
    pub turns: HashSet<usize>,
    /// Per slot: what the engine says the idle slot holds. The caller applies this to `slot_held`
    /// only for slots that are not busy (Python `_meet`'s `if not self.slot_busy[b]` guard).
    pub held: Vec<usize>,
}

/// The engine's answer to a `PMATCH`.
#[derive(Clone, Debug, PartialEq)]
pub enum PmatchReply {
    /// `PMATCH <handle> <match:held[:turn]> ...` — one word per slot, up to `batch` of them.
    Matched(PmatchMatch),
    /// `ERR <msg>` — the engine refused; `msg` feeds `request_err`.
    Refused(String),
    /// A malformed reply — Python raises `EngineError` (a word is not `int:int` pairs).
    BadReply,
}

/// Parse the engine's `PMATCH` reply (Python `_meet`). Words are taken from field 2 up to `batch`
/// words; a short reply leaves the remaining slots at zero, as Python's `[0] * self.batch` does. A
/// word `"<match>:<held>"` optionally carries a `":turn"` suffix marking the slot's latest turn.
pub fn parse_pmatch_reply(line: &str, batch: usize) -> PmatchReply {
    if let Some(rest) = line.strip_prefix("ERR") {
        return PmatchReply::Refused(rest.trim().to_string());
    }
    let fields: Vec<&str> = line.split_whitespace().collect();
    let mut meet = vec![0usize; batch];
    let mut held = vec![0usize; batch];
    let mut turns = HashSet::new();
    for (b, word) in fields.iter().skip(2).take(batch).enumerate() {
        let (base, is_turn) = match word.strip_suffix(":turn") {
            Some(stripped) => (stripped, true),
            None => (*word, false),
        };
        let mut parts = base.split(':');
        let parsed = match (parts.next(), parts.next()) {
            (Some(m), Some(h)) => match (m.parse::<usize>(), h.parse::<usize>()) {
                (Ok(m), Ok(h)) => Some((m, h)),
                _ => None,
            },
            _ => None,
        };
        match parsed {
            Some((m, h)) => {
                meet[b] = m;
                held[b] = h;
                if is_turn {
                    turns.insert(b);
                }
            }
            None => return PmatchReply::BadReply,
        }
    }
    PmatchReply::Matched(PmatchMatch { meet, turns, held })
}

/// A prompt-read progress line (`PL`): the display's position and speed inside a chunk (Python
/// `_note_live` on top of `_note_read`). `position`/`total` are the chunk progress; `ms` is the read
/// time so far and `tok_s` the instantaneous speed, each absent when the engine omits it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiveProgress {
    pub position: i64,
    pub total: i64,
    pub ms: Option<f64>,
    pub tok_s: Option<f64>,
}

/// Parse a `PL <position> <total> <ms> <tok/s>` line (Python `_note_live`). It is a progress line
/// only when it carries at least five fields and both counts are digits; `ms` and `tok/s` are
/// optional floats (Python's `try/except` around `float(f[3])` / `float(f[4])`).
pub fn parse_live_line(line: &str) -> Option<LiveProgress> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 5 || !is_digit_word(fields[1]) || !is_digit_word(fields[2]) {
        return None;
    }
    Some(LiveProgress {
        position: fields[1].parse().ok()?,
        total: fields[2].parse().ok()?,
        ms: fields.get(3).and_then(|v| v.parse().ok()),
        tok_s: fields.get(4).and_then(|v| v.parse().ok()),
    })
}

/// A `RESUME <reused> [<prompt> <cap>]` line: reused prefix tokens and, when both are positive, the
/// post-respell effective prompt length and cap (Python `_note_resume`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResumeFacts {
    pub cache: i64,
    pub prompt: Option<i64>,
    pub cap: Option<i64>,
}

/// Parse a `RESUME` line (Python `_note_resume`). `cache` is the reused count; `prompt`/`cap` are
/// recorded only when the line carries both and both are positive.
pub fn parse_resume_line(line: &str) -> Option<ResumeFacts> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let cache = fields.get(1).and_then(|v| v.parse().ok())?;
    let mut prompt = None;
    let mut cap = None;
    if fields.len() >= 4 {
        if let (Some(p), Some(c)) = (
            fields.get(2).and_then(|v| v.parse().ok()),
            fields.get(3).and_then(|v| v.parse().ok()),
        ) {
            if p > 0 && c > 0 {
                prompt = Some(p);
                cap = Some(c);
            }
        }
    }
    Some(ResumeFacts { cache, prompt, cap })
}

/// Where a `GEN` line keeps its ids: `#<handle>` plus the tokens an earlier run of this request
/// generated (`+#tok,#tok`, Python `generate_batched`'s `ref()`).
pub fn gen_ref(handle: i64, extra: &[i64]) -> String {
    if extra.is_empty() {
        format!("#{handle}")
    } else {
        let tokens: Vec<String> = extra.iter().map(|token| token.to_string()).collect();
        format!("#{handle}+{}", tokens.join(","))
    }
}

/// The sampling keys a run is sent with, adding the grammar's prompt-end marker when this run
/// continues after tokens were generated (Python `generate_batched`'s `gen_keys()`): ` gprompt=<n>`
/// only when the keys carry a grammar, the run has generated `out`, and no ` gprompt=` is there yet.
pub fn gen_keys_with_gprompt(keys: &str, has_generated: bool, n: usize) -> String {
    if has_generated && keys.contains(" grammar=") && !keys.contains(" gprompt=") {
        format!("{} gprompt={}", keys, n)
    } else {
        keys.to_string()
    }
}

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
    free: Mutex<bool>,
    cv: Condvar,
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
const CTL_ACQUIRE_S: Duration = Duration::from_millis(500);
/// Python's `self.slot_cv.wait(timeout=0.5)` in `_take_control`: the wait between turn checks.
const SLOT_WAIT_S: Duration = Duration::from_millis(500);
/// Python's `_hold_prompt`'s read poll: it re-checks the engine's state at most every second.
const PROMPT_POLL_S: Duration = Duration::from_secs(1);
/// Python's `_drain_control`'s read wait (`wait = 1.0 if not silence else ...`).
const DRAIN_POLL_S: Duration = Duration::from_secs(1);
/// Python's `_release_slot_when_done`'s drain step while `cancel` is unset (0.2 s) — the cancel is
/// checked often so a cancelling consumer's slot is freed promptly.
const SLOT_DRAIN_STEP_S: Duration = Duration::from_millis(200);
/// ... and otherwise (5.0 s): nothing but the slot's own BDONE ends the bounded wait.
const SLOT_DRAIN_LONG_STEP_S: Duration = Duration::from_secs(5);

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
fn died(ctx: &BatchCtx<'_>) -> SoloFailure {
    let note = (ctx.death_note)();
    if note.is_empty() {
        SoloFailure::Died("the engine stopped unexpectedly".to_string())
    } else {
        SoloFailure::Died(format!("the engine stopped unexpectedly ({note})"))
    }
}

/// Python's `_mark_silent` + `_kill_silent` (`process.py:842`): the run is over and silent, and
/// the child is ended (best effort — Python's `except (OSError, AttributeError, TimeoutExpired)`).
fn retire_silent(run: &EngineRun, what: &str) -> SoloFailure {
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
fn batch_timeout(ctx: &BatchCtx<'_>, what: &str) -> SoloFailure {
    // Python: `with self.slot_cv: if self.proc is not proc or not self.alive(): return
    //          EngineDied("the engine ended while the server waited for its reply")`.
    if !(ctx.is_current)() || !(ctx.alive)() {
        return SoloFailure::Died("the engine ended while the server waited for its reply".to_string());
    }
    // Python: `self._mark_silent(); self._kill_silent(proc)`.
    retire_silent(ctx.run, what)
}

/// Wall-clock seconds since the UNIX epoch (Python's `time.time()`), for the slot draft stamps.
fn wall_clock_secs() -> f64 {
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
    let mut outcome = Ok(ControlTurn::Cancelled);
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

/// What a slot drain ended on (Python's `_release_slot_when_done`'s `drain`'s `"done"` /
/// `"gone"` / `"wait"`).
enum DrainState {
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
struct DrainSeams<'a> {
    is_current: &'a dyn Fn() -> bool,
    alive: &'a dyn Fn() -> bool,
    batch_progress: &'a dyn Fn() -> f64,
    on_silence: &'a dyn Fn(&str) -> SoloFailure,
}

/// Python's `_release_slot_when_done`'s `drain(end, stop_ev)`: read the slot's queue until its
/// BDONE, the engine's end, `stop_ev` firing, or `end`. A `BT` window adds its tokens to
/// `received`; the silence deadline is the engine's shared batch progress.
fn drain_slot(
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
        let mut wait = step.min(Duration::from_secs_f64((end - monotonic_secs()).max(0.0)));
        if silence_s > 0.0 {
            // Python: `deadline = max(heard, batch_progress) + silence; wait = min(wait,
            //          deadline - now)`.
            let deadline = heard.max((seams.batch_progress)()) + silence_s;
            wait = wait.min(Duration::from_secs_f64((deadline - monotonic_secs()).max(0.0)));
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
fn free_slot(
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
    run: Arc<EngineRun>,
    q: Arc<crate::engine_run::Queue>,
    slots: Arc<Mutex<SlotState>>,
    slots_cv: Arc<Condvar>,
    slot_drafts: Arc<Mutex<HashMap<usize, SlotDrafts>>>,
    slot: usize,
    prompt_size: Option<i64>,
    received: Option<i64>,
    cancel: Option<Arc<WakeEvent>>,
    gen: Arc<AtomicU64>,
    born: u64,
    silence_s: f64,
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

/// Tokens the engine keeps free in a slot's context beyond prompt and answer (Python's
/// `SLOT_MARGIN`, `process_batch.py:13`).
pub const SLOT_MARGIN: i64 = 8;

/// A [`LineQueue`] over the engine's shared [`Queue`]: the [`ProgressPump`] the batched path's
/// control and slot loops drive. The queue's [`QueueItem::Wake`] sentinel (a cancel/stop that woke
/// a blocked reader) carries no line, so it is consumed here and the wait continues — exactly the
/// Python `_WAKE` the `_control` and slot loops skip.
struct QueueLines {
    q: Arc<Queue>,
}

impl LineQueue for QueueLines {
    fn get(&mut self, timeout: f64) -> Result<Option<String>, QueueEmpty> {
        let end = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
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
enum CtlMode {
    Solo,
    Batch,
}

/// Python's `self._ctl_result`: how a control read ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CtlResult {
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
enum Phase {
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
struct Batched {
    out: Vec<PickToken>,
    pending: Vec<PickToken>,
    extra: Vec<i64>,
    meet: Vec<usize>,
    epoch: Vec<usize>,
    turns: HashSet<usize>,
    handle: i64,
    held_gen: u64,
    cap_limit: i64,
    eff_prompt: Option<i64>,
    eff_cap_seen: bool,
    resume_synced: bool,
    slot: Option<usize>,
    slot_gen: Option<u64>,
    reserved: Option<usize>,
    reserved_gen: Option<u64>,
    solo_slot: Option<usize>,
    run0: usize,
    admit0: usize,
    run_size: usize,
    phase: Phase,
    stop_sent: bool,
    place: usize,
    yields: usize,
    solo_again: usize,
    carry: [i64; 3],
    first: Vec<i64>,
    last0_gen: u64,
    holding: bool,
    born: u64,
    ctl_result: Option<CtlResult>,
    ctl_yielded: Option<(usize, i64)>,
    ctl_erred: bool,
    received: i64,
}

/// Python's `size()`: the held prompt's tokens plus the tokens an earlier run of this request
/// generated.
fn batched_size(n: usize, extra: &[i64]) -> usize {
    n + extra.len()
}

/// Python's `meets()`: what each slot still covers of the prompt — nothing once the slot changed.
fn batched_meets(state: &Batched, slot_epoch: &[usize]) -> Vec<usize> {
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
fn batched_note(state: &mut Batched, slot: usize, slot_held: &[usize], slot_epoch: &[usize]) {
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
fn read_moved(ctx: &BatchCtx<'_>) {
    ctx.run.state().lock().unwrap_or_else(|e| e.into_inner()).batch_progress = monotonic_secs();
}

/// Python's `sync_resume` (`process_batch.py:75`): fold the request's RESUME/cap/prompt figures
/// into the answer cap and the effective figures, once per run. `base_out` is the tokens this
/// request had generated before the read (`run0`/`admit0`).
fn sync_resume(progress: &mut PromptProgress, state: &mut Batched, last: &mut RunState, base_out: usize) {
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
fn stamp_eff_last(state: &Batched, last: &mut RunState) {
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
fn attach(ctx: &BatchCtx<'_>, req: &mut BatchRequest<'_>, state: &mut Batched, do_match: bool) -> Result<(), SoloFailure> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_prompt_is_handed_over_with_its_byte_length_and_header() {
        assert_eq!(
            prompt_payload("hello", ""),
            "PROMPT 5\nhello"
        );
        assert_eq!(
            prompt_payload("hello", " plain=0:5"),
            "PROMPT 5 plain=0:5\nhello"
        );
        // The byte length counts UTF-8 bytes, not characters.
        assert_eq!(prompt_payload("héllo", ""), "PROMPT 6\nhéllo");
    }

    #[test]
    fn an_id_prompt_is_handed_over_as_comma_separated_ids() {
        assert_eq!(prompt_ids_payload(&[1, 2, 3], false), "PROMPTI 1,2,3\n");
        assert_eq!(prompt_ids_payload(&[7], true), "PROMPTI img 7\n");
        assert_eq!(prompt_ids_payload(&[], false), "PROMPTI \n");
    }

    #[test]
    fn a_held_prompt_reply_carries_the_handle_and_its_token_count() {
        assert_eq!(
            parse_prompt_reply("PROMPT 1 128"),
            PromptReply::Held { handle: 1, tokens: 128 }
        );
        assert_eq!(
            parse_prompt_reply("PROMPT ERR context overflow"),
            PromptReply::Refused("context overflow".to_string())
        );
        assert_eq!(parse_prompt_reply("PROMPT x 128"), PromptReply::BadReply);
        assert_eq!(parse_prompt_reply("PROMPT 1"), PromptReply::BadReply);
    }

    #[test]
    fn a_pmatch_reply_reports_what_each_slot_covers() {
        // The engine_slots.rs fixture shape: one slot covering a long prefix, the rest empty.
        assert_eq!(
            parse_pmatch_reply("PMATCH 1 584157:585600 0:0 0:0", 3),
            PmatchReply::Matched(PmatchMatch {
                meet: vec![584157, 0, 0],
                turns: HashSet::new(),
                held: vec![585600, 0, 0],
            })
        );
        // A `:turn` marker marks the slot's latest turn.
        let matched = parse_pmatch_reply("PMATCH 2 10:20:turn 0:0", 2);
        match matched {
            PmatchReply::Matched(m) => {
                assert_eq!(m.meet, vec![10, 0]);
                assert_eq!(m.held, vec![20, 0]);
                assert_eq!(m.turns, [0].into_iter().collect());
            }
            other => panic!("expected a match, got {other:?}"),
        }
        // A short reply leaves the remaining slots at zero; a malformed word is a bad reply.
        assert_eq!(
            parse_pmatch_reply("PMATCH 1 5:5", 3),
            PmatchReply::Matched(PmatchMatch {
                meet: vec![5, 0, 0],
                turns: HashSet::new(),
                held: vec![5, 0, 0],
            })
        );
        assert_eq!(parse_pmatch_reply("PMATCH 1 junk", 2), PmatchReply::BadReply);
        assert_eq!(
            parse_pmatch_reply("ERR no such prompt", 2),
            PmatchReply::Refused("no such prompt".to_string())
        );
    }

    #[test]
    fn a_pl_line_reports_the_read_position_and_speed() {
        assert_eq!(
            parse_live_line("PL 10 100 5.0 20.0"),
            Some(LiveProgress {
                position: 10,
                total: 100,
                ms: Some(5.0),
                tok_s: Some(20.0),
            })
        );
        // Too few fields, or a non-digit count: not a progress line.
        assert_eq!(parse_live_line("PL 10 100"), None);
        assert_eq!(parse_live_line("PL 10 100 5.0"), None); // four fields: no speed slot at all
        assert_eq!(parse_live_line("PL x 100 5.0 20.0"), None);
        // The speed field is present but unparseable: the read still counts, the speed reads as absent.
        assert_eq!(
            parse_live_line("PL 10 100 5.0 xyz"),
            Some(LiveProgress {
                position: 10,
                total: 100,
                ms: Some(5.0),
                tok_s: None,
            })
        );
    }

    #[test]
    fn a_resume_line_reports_the_reused_prefix_and_effective_prompt() {
        assert_eq!(parse_resume_line("RESUME 42"), Some(ResumeFacts { cache: 42, prompt: None, cap: None }));
        assert_eq!(
            parse_resume_line("RESUME 42 100 200"),
            Some(ResumeFacts { cache: 42, prompt: Some(100), cap: Some(200) })
        );
        // An effective prompt or cap of zero is not recorded.
        assert_eq!(
            parse_resume_line("RESUME 42 0 200"),
            Some(ResumeFacts { cache: 42, prompt: None, cap: None })
        );
        assert_eq!(parse_resume_line("RESUME"), None);
    }

    #[test]
    fn a_gen_line_refers_to_its_prompt_by_handle_and_earlier_tokens() {
        assert_eq!(gen_ref(5, &[]), "#5");
        assert_eq!(gen_ref(5, &[11, 22]), "#5+11,22");
    }

    #[test]
    fn a_continued_run_tells_the_grammar_where_the_prompt_ends() {
        // Every sampling key carries a leading space, so a grammar key reads as " grammar=...".
        let keys = " temperature=0.5 grammar=json schema=x";
        assert_eq!(
            gen_keys_with_gprompt(keys, true, 42),
            " temperature=0.5 grammar=json schema=x gprompt=42"
        );
        // No grammar, or already marked, or nothing generated yet: the keys stand as they are.
        assert_eq!(gen_keys_with_gprompt(" temperature=0.5", true, 42), " temperature=0.5");
        assert_eq!(
            gen_keys_with_gprompt(" grammar=json gprompt=7", true, 42),
            " grammar=json gprompt=7"
        );
        assert_eq!(gen_keys_with_gprompt(keys, false, 42), keys);
    }
}