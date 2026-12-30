//! First-come admission to the batch slots among eligible requests, and the engine's slot
//! bookkeeping around a batched run.
//!
//! This module ports `serve/engine/slots.py` (the pure [`AdmissionQueue`]) and the pure half of
//! `EngineSlots` (`serve/engine/process_slots.py`) as [`SlotState`]: slot picking, holds, the slot
//! hint and the solo gate. The IO half of `EngineSlots` (`_release_slot_when_done`, `_take_control`,
//! `_hold_prompt`, `_meet`, ...) and `EngineBatch.generate_batched` (`process_batch.py`) follow;
//! they drive [`SlotState`] against the engine's pipe.
//!
//! Python's `EngineSlots` is a mixin on `ProcessEngine`, so its state lives on the engine object.
//! Here the slot bookkeeping is a [`SlotState`] sub-struct that the `Engine` holds, which keeps the
//! pure logic testable with fake `gen`/`info`/`meet` data (no spawned process). The IO half reads
//! and writes the same fields through the `Engine`.
#![allow(dead_code)] // TODO(p4-engine-slots): the IO half and EngineBatch are not ported yet.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::errors::RequestError;

/// A request's place in the admission line, with the session it is pinned to (`None` when the
/// request is not pinned). Python's `slots.Waiter`.
#[derive(Clone, Debug)]
struct Waiter {
    /// The request's ticket — its unique handle in the line.
    ticket: usize,
    /// The session this request is pinned to, if any.
    pinned_session: Option<String>,
}

/// A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count
/// when it last asked. Python's `slots.RoomWaiter`.
#[derive(Clone, Debug)]
struct RoomWaiter {
    /// Arrival order — older requests are served first.
    arrival: usize,
    /// The slot-end count when it last asked; `None` until then.
    ends: Option<usize>,
}

/// The oldest eligible request takes the next free slot. Python's `slots.AdmissionQueue`.
///
/// The queue owns every waiter and hands out `usize` handles (tickets and arrival numbers), so it
/// stays `Send` — the `Engine` is cloned across threads by the vision-encoder bridge, and
/// identity-by-handle is identity-by-object because tickets and arrivals are unique.
#[derive(Clone, Debug, Default)]
pub struct AdmissionQueue {
    /// Requests waiting for the engine or a free slot that hold no place yet.
    waiters: Vec<Waiter>,
    /// Next ticket to hand out.
    next_ticket: usize,
    /// Every request's place in the room line, by arrival.
    room_waiters: Vec<RoomWaiter>,
    /// Next arrival to hand out.
    next_arrival: usize,
    /// The requests currently in the room line, by arrival, oldest first.
    room_line: Vec<usize>,
}

impl AdmissionQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Join the admission line; the returned ticket is this request's handle. A pinned session keeps
    /// its place without blocking free slots. Python's `AdmissionQueue.join`.
    pub fn join(&mut self, pinned_session: Option<String>) -> usize {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.waiters.push(Waiter { ticket, pinned_session });
        ticket
    }

    /// Leave the admission line (idempotent). Python's `AdmissionQueue.leave`.
    pub fn leave(&mut self, ticket: usize) {
        if let Some(pos) = self.waiters.iter().position(|w| w.ticket == ticket) {
            self.waiters.remove(pos);
        }
    }

    /// Whether `ticket` is the oldest request still eligible to take a free slot: pinned to a
    /// session that is not busy. Python's `AdmissionQueue.may_go`.
    pub fn may_go(&self, ticket: usize, busy_sessions: &HashSet<String>) -> bool {
        if self.waiters.is_empty() {
            return true;
        }
        let first = self
            .waiters
            .iter()
            .find(|w| w.pinned_session.as_deref().map_or(true, |session| !busy_sessions.contains(session)));
        first.map_or(false, |w| w.ticket == ticket)
    }

    /// This request's place for KV room, fixed for its life: older requests are served first. The
    /// returned arrival is its handle. Python's `AdmissionQueue.arrive`.
    pub fn arrive(&mut self) -> usize {
        let arrival = self.next_arrival;
        self.next_arrival += 1;
        self.room_waiters.push(RoomWaiter { arrival, ends: None });
        arrival
    }

    /// Add `arrival` to the room line if it is not there, keeping the line ordered by arrival.
    /// Python's `AdmissionQueue._room_enter`.
    fn room_enter(&mut self, arrival: usize) {
        if !self.room_line.contains(&arrival) {
            self.room_line.push(arrival);
            self.room_line.sort_unstable();
        }
    }

    /// Whether `arrival` may ask the engine for room now. With nobody waiting for room any request
    /// may; once one waits, only the oldest asks, and only after a slot ended since its last ask (or
    /// when no slot runs, `idle`). Python's `AdmissionQueue.room_may_ask`.
    pub fn room_may_ask(&mut self, arrival: usize, ends: usize, idle: bool) -> bool {
        if self.room_line.is_empty() {
            return true;
        }
        self.room_enter(arrival);
        let waiter = &self.room_waiters[arrival];
        self.room_line[0] == arrival
            && (waiter.ends.is_none() || waiter.ends != Some(ends) || idle)
    }

    /// The engine had no room for `arrival`: it keeps its place and asks again after the next slot
    /// end. Python's `AdmissionQueue.room_refused`.
    pub fn room_refused(&mut self, arrival: usize, ends: usize) {
        self.room_enter(arrival);
        self.room_waiters[arrival].ends = Some(ends);
    }

    /// `arrival` was admitted, or gave up; the next oldest asks at once. Python's
    /// `AdmissionQueue.room_leave`.
    pub fn room_leave(&mut self, arrival: usize) {
        if let Some(pos) = self.room_line.iter().position(|&a| a == arrival) {
            let was_head = pos == 0;
            self.room_line.remove(pos);
            if was_head && !self.room_line.is_empty() {
                self.room_waiters[self.room_line[0]].ends = None;
            }
        }
    }

    /// Whether no request is waiting for room.
    pub fn room_is_empty(&self) -> bool {
        self.room_line.is_empty()
    }

    /// Requests waiting for the engine or a free slot. Python's `AdmissionQueue.__len__`.
    pub fn len(&self) -> usize {
        self.waiters.len()
    }
}

/// A prompt that shares at least this many tokens with an idle slot's conversation (up to a
/// checkpoint, as a common system prompt) goes to that slot rather than an empty one, though it
/// does not continue all the slot holds. Python's `SHARED_HEAD_MIN`.
pub const SHARED_HEAD_MIN: usize = 1024;

/// Times a request alone in a slot returns to the solo path. Python's `SOLO_AGAIN_MAX`.
pub const SOLO_AGAIN_MAX: i64 = 2;

/// ... and only with this many tokens still allowed. Python's `SOLO_AGAIN_MIN_LEFT`.
pub const SOLO_AGAIN_MIN_LEFT: i64 = 32;

/// A leaving consumer waits this long for its slot's BDONE (the request's draft counts). Python's
/// `EngineSlots.BDONE_WAIT_S` (`process_slots.py:205`).
pub const BDONE_WAIT_S: f64 = 2.0;

/// Times one prompt read may give way to a shorter waiting one. Python's
/// `EngineSlots.YIELDS_MAX` (`process_slots.py:207`).
pub const YIELDS_MAX: i64 = 2;

/// Python's `str.isdigit` for the engine's ASCII token counts: non-empty and all digits. The
/// engine never sends Unicode digit characters, so the ASCII check is equivalent (the same
/// trade `errors.rs::split_err` makes).
pub(crate) fn is_digit_word(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether a slot's BDONE agrees with what its request received. Python's
/// `EngineSlots._check_bdone` (a staticmethod). `fields` is the BDONE line split on whitespace:
/// `BDONE <slot> <generated> <finish> ...`. A cancelled request is never checked; an `error` or
/// `room` end is the engine's own failure note, not a count mismatch.
pub fn check_bdone(
    slot: usize,
    fields: &[&str],
    received: i64,
    cancelled: bool,
    stop_sent: bool,
) -> Result<(), RequestError> {
    if cancelled {
        return Ok(());
    }
    if fields.len() < 4 || !is_digit_word(fields[2]) {
        return Err(RequestError::Engine(format!("slot {slot} sent an invalid BDONE")));
    }
    if fields[3] == "error" || fields[3] == "room" {
        return Ok(());
    }
    if fields[2].parse::<i64>().ok() != Some(received) {
        return Err(RequestError::Engine(format!(
            "slot {slot} ended with {} after {} tokens, received {received}",
            fields[3], fields[2]
        )));
    }
    if fields[3] == "cancel" && !stop_sent {
        return Err(RequestError::Engine(format!(
            "slot {slot} cancelled without BSTOP after {received} tokens"
        )));
    }
    Ok(())
}

/// Whether an INFO fact is set, the way Python reads it: `info_facts` coerces a numeric fact to an
/// int, so a number is set when it is not zero and any other text is set when it is not empty.
/// Python's `(self.info or {}).get(key)` truthiness in `EngineSlots._may_go_solo`.
pub(crate) fn fact_set(info: &HashMap<String, String>, key: &str) -> bool {
    match info.get(key) {
        None => false,
        Some(value) => match crate::engine_lines::int_fact(value) {
            Some(number) => number != 0,
            None => !value.is_empty(),
        },
    }
}

/// The element with the maximum key, the FIRST one on ties — Python's `max`, which keeps the
/// first occurrence. (Rust's `Iterator::max_by_key` keeps the last, so the tie-break would differ
/// and `pick_slot`'s "a tie goes to the hint" cases would pick the wrong slot.)
fn first_max_by<T, K, F>(items: &[T], mut key: F) -> Option<&T>
where
    K: PartialOrd,
    F: FnMut(&T) -> K,
{
    items
        .iter()
        .reduce(|best, item| if key(item) > key(best) { item } else { best })
}

/// The element with the minimum key, the FIRST one on ties — Python's `min`.
fn first_min_by<T, K, F>(items: &[T], mut key: F) -> Option<&T>
where
    K: PartialOrd,
    F: FnMut(&T) -> K,
{
    items
        .iter()
        .reduce(|best, item| if key(item) < key(best) { item } else { best })
}

static NEXT_THREAD_IDENT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Each thread's stable numeric identity, for `slot_thread` — Python's `threading.get_ident()`.
    static THREAD_IDENT: u64 = NEXT_THREAD_IDENT.fetch_add(1, Ordering::Relaxed);
}

fn thread_ident() -> u64 {
    THREAD_IDENT.with(|ident| *ident)
}

/// One control-line waiter's prompt length and whether its read gave way. Python's `wait_lens`
/// entry (`[plen, int(after_epoch is not None)]`), plus this port's own identity (`id`): Python's
/// `_take_control` excludes the waiter itself from its `shorter()` check by object identity
/// (`e is not entry`), which a copied value cannot express — the id stands in for it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaitEntry {
    /// This waiter's identity, so `shorter()` can exclude it (Python's `e is not entry`).
    pub id: u64,
    /// The prompt's token count.
    pub plen: usize,
    /// This read gave way to a shorter one (`_take_control`'s `after_epoch`).
    pub gave_way: bool,
}

impl WaitEntry {
    /// A fresh waiter's line entry. The id is this port's own — Python's entry object is its own
    /// identity; the `(plen, gave_way)` pair is what Python compares for removal.
    pub fn new(plen: usize, gave_way: bool) -> Self {
        static NEXT_WAIT_IDENT: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_WAIT_IDENT.fetch_add(1, Ordering::Relaxed),
            plen,
            gave_way,
        }
    }
}

/// Per batch slot: the thread whose request runs in it (`None` when idle) and the tokens it holds
/// for the next turn. Python's `EngineSlots.slot_view` row.
#[derive(Clone, Debug)]
pub struct SlotView {
    /// The thread whose request runs in the slot.
    pub owner: Option<u64>,
    /// The tokens the slot holds for the next turn.
    pub held: usize,
}

/// Where a request's last pass ended: the slot, the engine generation and the slot's hold epoch
/// then. Python's `stamps["last_slot"]` tuple.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LastSlot {
    /// The slot's index.
    pub slot: usize,
    /// The engine generation the pass ran in.
    pub gen: usize,
    /// The slot's hold epoch then — a later hold makes the stamp stale.
    pub epoch: usize,
}

/// A request's own stamps: the admission time the service records and the slot its last pass ended
/// in. Python's per-request `stamps` dict (`service.py` writes `admitted`, `stamp_slot` writes
/// `last_slot`). No other request reads it.
#[derive(Clone, Debug, Default)]
pub struct RequestStamps {
    /// When the request was admitted (`time.time()`), read once by the service layer.
    pub admitted: Option<f64>,
    /// The slot its last pass ended in — [`SlotState::stamp_slot`] records it.
    pub last_slot: Option<LastSlot>,
}

/// The engine's slot bookkeeping around a batched run — the pure half of Python's `EngineSlots`.
///
/// Field names mirror the Python attributes (`slot_busy` -> `busy`, ...) so the port stays
/// traceable. The IO half of `EngineSlots` and `EngineBatch` read and write these through the
/// `Engine`; the pure methods below take their other inputs (`info`, `stamps`, `meet`) as
/// parameters so they stay testable without a process.
#[derive(Clone, Debug)]
pub struct SlotState {
    /// The number of batch slots. Python's `self.batch`.
    pub batch: usize,
    /// The engine generation: bumped on every restart, so a slot hint from an earlier engine does
    /// not survive it. Python's `self.gen`.
    pub gen: usize,
    /// The order slots are tried in. Python's `self.slot_order` (`list(range(batch))`).
    pub order: Vec<usize>,
    /// Per slot: a request runs in it now. Python's `self.slot_busy`.
    pub busy: Vec<bool>,
    /// Per slot: the tokens it holds for the next turn. Python's `self.slot_held`.
    pub held: Vec<usize>,
    /// Per slot: when its last pass ended (`time.time()`). Python's `self.slot_used`.
    pub used: Vec<f64>,
    /// Per slot: the epoch of its last hold — what a prompt's held prefix said of it is stale after.
    /// Python's `self.slot_epoch`.
    pub epoch: Vec<usize>,
    /// Per slot: its last hold ended on a cancelled request. Python's `self.slot_cancelled`.
    pub cancelled: Vec<bool>,
    /// Per slot: the session that owns it (one slot, one owner). Python's `self.slot_owner`.
    pub owner: HashMap<usize, String>,
    /// Per slot: the thread whose request runs in it (`None` when idle). Python's `self.slot_thread`.
    pub thread: Vec<Option<u64>>,
    /// Requests waiting for the engine or a free slot that hold no place yet. Python's `self.waiting`.
    pub waiting: usize,
    /// Requests admitted on the control lines right now. Python's `self.admitting`.
    pub admitting: usize,
    /// Times the control lines were taken. Python's `self.ctl_epoch`.
    pub ctl_epoch: usize,
    /// The prompt lengths of the requests waiting on the control lines, in arrival order. Python's
    /// `self.wait_lens`.
    pub wait_lens: Vec<WaitEntry>,
    /// Requests waiting for a free slot. Python's `self.admission`.
    pub admission: AdmissionQueue,
}

impl SlotState {
    /// A fresh set of slots, initialised the way `process.py` does at start-up.
    pub fn new(batch: usize, gen: usize) -> Self {
        Self {
            batch,
            gen,
            order: (0..batch).collect(),
            busy: vec![false; batch],
            held: vec![0; batch],
            used: vec![0.0; batch],
            epoch: vec![0; batch],
            cancelled: vec![false; batch],
            owner: HashMap::new(),
            thread: vec![None; batch],
            waiting: 0,
            admitting: 0,
            ctl_epoch: 0,
            wait_lens: Vec::new(),
            admission: AdmissionQueue::new(),
        }
    }

    /// `slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is
    /// stale). Python's `EngineSlots._hold`.
    pub fn hold(&mut self, slot: usize, count: i64, cancelled: bool) {
        self.held[slot] = count.max(0) as usize;
        self.epoch[slot] += 1;
        if let Some(flag) = self.cancelled.get_mut(slot) {
            *flag = cancelled;
        }
    }

    /// A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token
    /// it fed (all but the last) there. `now` is `time.time()`, passed in so the logic stays
    /// testable. Python's `EngineSlots._solo_kept`.
    pub fn solo_kept(
        &mut self,
        slot: Option<usize>,
        run_size: i64,
        generated: usize,
        cancelled: bool,
        now: f64,
    ) {
        let Some(slot) = slot else {
            return;
        };
        let count = if generated > 0 {
            run_size + generated as i64 - 1
        } else {
            0
        };
        self.hold(slot, count, cancelled);
        self.used[slot] = now;
    }

    /// Bind `slot` to `session`, dropping whoever held it: one slot, one owner. A session keeps
    /// every slot it took: its agents' conversations may run in several at once. Python's
    /// `EngineSlots.claim_slot`.
    pub fn claim_slot(&mut self, slot: usize, session: Option<&str>) {
        self.thread[slot] = Some(thread_ident());
        if let Some(session) = session {
            self.owner.insert(slot, session.to_string());
        }
    }

    /// Whether a request alone in a slot should go back to the solo path (needs INFO `slot_cache`,
    /// never on a continuous engine, whose lone slot runs the solo window where it is). `info` is
    /// the engine's INFO facts. Python's `EngineSlots._may_go_solo`.
    pub fn may_go_solo(
        &self,
        left: i64,
        times: i64,
        embeddings: bool,
        info: &HashMap<String, String>,
    ) -> bool {
        if embeddings
            || times >= SOLO_AGAIN_MAX
            || left < SOLO_AGAIN_MIN_LEFT
            || !fact_set(info, "slot_cache")
            || fact_set(info, "continuous")
            || (fact_set(info, "slot0_solo") && !fact_set(info, "solo_any_slot"))
        {
            return false;
        }
        self.busy.iter().filter(|&&busy| busy).count() == 1
            && self.waiting == 0
            && self.admitting == 0
            && self.admission.len() == 0
            && self.admission.room_is_empty()
    }

    /// A waiting prompt under half this length is worth giving way to, when `free` slots are free
    /// (the one it will run in, and the one the read waits in if it holds none yet). Python's
    /// `EngineSlots._shorter_waiting` (its `free` defaults to 1).
    pub fn shorter_waiting(&self, plen: usize, free: usize) -> bool {
        let idle = self.busy.iter().filter(|&&busy| !busy).count();
        idle >= free && self.wait_lens.iter().any(|entry| entry.plen * 2 <= plen)
    }

    /// Requests waiting for the engine or a free slot. Python's `EngineSlots.queue_depth`.
    pub fn queue_depth(&self) -> usize {
        self.waiting + self.admission.len()
    }

    /// Per batch slot: the thread whose request runs in it (`None` when idle) and the tokens it
    /// holds for the next turn. Python's `EngineSlots.slot_view`.
    pub fn slot_view(&self) -> Vec<SlotView> {
        (0..self.batch)
            .map(|slot| SlotView {
                owner: if self.busy[slot] { self.thread[slot] } else { None },
                held: self.held[slot],
            })
            .collect()
    }

    /// A request's pass ended in `slot` (which [`SlotState::hold`] just updated): the next pass
    /// finds its conversation there. `stamps` is the request's own, so no other request reads it;
    /// `None` records nothing. Python's `EngineSlots.stamp_slot`.
    pub fn stamp_slot(&self, stamps: Option<&mut RequestStamps>, slot: usize) {
        if let Some(stamps) = stamps {
            stamps.last_slot = Some(LastSlot {
                slot,
                gen: self.gen,
                epoch: self.epoch[slot],
            });
        }
    }

    /// The slot a request's last pass ended in, if nobody has used it since: same engine
    /// generation, the epoch the pass left, not busy. `None` otherwise. Python's
    /// `EngineSlots.slot_hint`.
    pub fn slot_hint(&self, stamps: Option<&RequestStamps>) -> Option<usize> {
        let stamp = stamps?.last_slot.as_ref()?;
        let slot = stamp.slot;
        if stamp.gen != self.gen {
            return None;
        }
        // Python's `0 <= b < min(len(slot_epoch), len(slot_busy))`: a stamp whose index is out of
        // range (the engine came back with fewer slots) is stale, like one a later hold moved.
        let bounds = self.epoch.len().min(self.busy.len());
        if slot >= bounds || self.epoch[slot] != stamp.epoch || self.busy[slot] {
            return None;
        }
        Some(slot)
    }

    /// Why a prompt of `size` tokens went to `slot` while another slot of this session (or one no
    /// session owns) holds a longer start of it (at least [`SHARED_HEAD_MIN`] tokens), else `None`.
    /// Moving off that slot reads the start again unless the engine can copy it from there, so the
    /// server log says which rule moved it. Python's `EngineSlots.slot_choice_note`.
    pub fn slot_choice_note(
        &self,
        slot: usize,
        meet: &[usize],
        size: usize,
        session: Option<&str>,
        turns: &[usize],
    ) -> Option<String> {
        if meet.is_empty() {
            return None;
        }
        // A slot is eligible when no session owns it or this session owns it; another session's slot
        // is kept by design and never explained.
        let eligible: Vec<usize> = (0..meet.len())
            .filter(|&b| self.owner.get(&b).map_or(true, |owner| Some(owner.as_str()) == session))
            .collect();
        if eligible.is_empty() {
            return None;
        }
        let best = *first_max_by(&eligible, |&b| meet[b])?;
        let matched = meet[best];
        if best == slot || matched < SHARED_HEAD_MIN || matched <= meet[slot] {
            return None;
        }
        let held = self.held[best];
        let why = if self.busy[best] {
            "it is busy".to_string()
        } else if matched < held && !turns.contains(&best) {
            format!(
                "the prompt parts from it at token {matched} of {held} and no turn checkpoint of it ends there"
            )
        } else {
            "a slot that holds less of it ranks first".to_string()
        };
        Some(format!(
            "slot {slot} takes a prompt of {size} tokens (holds {} of it); slot {best} holds {matched} of them ({held} held) but is not continued: {why}",
            meet[slot]
        ))
    }

    /// [`SlotState::slot_choice_note`], printed as a `[server]` line when there is something to
    /// say. Python's `EngineSlots.note_slot_choice`.
    pub fn note_slot_choice(
        &self,
        slot: usize,
        meet: &[usize],
        size: usize,
        session: Option<&str>,
        turns: &[usize],
    ) {
        if let Some(line) = self.slot_choice_note(slot, meet, size, session, turns) {
            println!("[server] {line}");
        }
    }

    /// A free slot for a prompt of `size` tokens (`meet`: the tokens of it each slot's idle
    /// conversation covers, as the engine matched them): one of this session's own slots whose
    /// conversation this prompt continues first (the longest held prefix — a conversation stays
    /// where its K/V sits), then an unowned slot (the longest held prefix, else an empty one, then
    /// the least recently used), then the session's other own slot, and only then another session's:
    /// that owner lost its conversation. `None` when none is free.
    ///
    /// With `pin_session` (per-request `x-session-conversations: 1`), the session stays on its own
    /// slot: waits if that slot is busy and reuses it on a new conversation rather than taking an
    /// unowned slot. A session may also continue its own latest turn checkpoint when the client
    /// omits the reply's thinking. A shared system prompt alone does not continue a conversation.
    ///
    /// `prefer` (see [`SlotState::slot_hint`]): the slot this request's last pass ended in. Where
    /// no free slot holds a start of the prompt, it is taken instead of the least recently used one
    /// (that would wipe another conversation), when it covers some of the prompt and is this
    /// session's or unowned.
    ///
    /// Read-only: [`SlotState::claim_slot`] records the choice. Python's `EngineSlots.pick_slot`.
    pub fn pick_slot(
        &self,
        meet: &[usize],
        size: usize,
        session: Option<&str>,
        pin_session: bool,
        turns: &[usize],
        prefer: Option<usize>,
    ) -> Option<usize> {
        if pin_session && session.is_some() {
            let pinned_busy = self.order.iter().any(|&b| {
                self.busy[b] && self.owner.get(&b).map(String::as_str) == session
            });
            if pinned_busy {
                return None;
            }
        }
        let free: Vec<usize> = self
            .order
            .iter()
            .copied()
            .filter(|&b| !self.busy[b])
            .collect();
        if free.is_empty() {
            return None;
        }

        let is_cancelled = |b: usize| self.cancelled.get(b).copied().unwrap_or(false);
        let held_prefix = |b: usize| -> usize {
            let matched = meet[b];
            let own_turn = turns.contains(&b)
                && session.is_some()
                && self.owner.get(&b).map(String::as_str) == session;
            if matched > 0 && matched < size && (matched >= self.held[b] || own_turn) {
                matched
            } else {
                0
            }
        };
        let shared_head = |b: usize| -> usize {
            let matched = meet[b];
            if matched > 0 && matched < size && (matched >= SHARED_HEAD_MIN || is_cancelled(b)) {
                matched
            } else {
                0
            }
        };

        // Python's `best`: the longest held prefix, else the longest shared head (a cancelled slot
        // and the least recently used break the ties), else the `prefer` hint where it is this
        // request's to take, else the least recently used empty slot.
        let best = |pool: &[usize]| -> usize {
            let top = *first_max_by(pool, |&b| held_prefix(b)).expect("a non-empty pool");
            if held_prefix(top) > 0 {
                return top;
            }
            let head = *first_max_by(pool, |&b| {
                (shared_head(b), is_cancelled(b), -self.used[b])
            })
            .expect("a non-empty pool");
            if shared_head(head) > 0 {
                return head;
            }
            if let Some(preferred) = prefer {
                let owner_is_free_to_take = self
                    .owner
                    .get(&preferred)
                    .map_or(true, |owner| Some(owner.as_str()) == session);
                if pool.contains(&preferred) && meet[preferred] > 0 && owner_is_free_to_take {
                    return preferred;
                }
            }
            *first_min_by(pool, |&b| (self.held[b] > 0, self.used[b]))
                .expect("a non-empty pool")
        };

        let mine: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&b| {
                session.is_some() && self.owner.get(&b).map(String::as_str) == session
            })
            .collect();
        let unowned: Vec<usize> = free
            .iter()
            .copied()
            .filter(|&b| !self.owner.contains_key(&b))
            .collect();

        if !mine.is_empty() {
            let top = best(&mine);
            // The hint only stands in for the least recently used slot: an unowned slot holding a
            // start of the prompt ranks above it, as it ranks above that slot.
            let hinted = prefer == Some(top)
                && meet[top] > 0
                && !unowned
                    .iter()
                    .any(|&b| held_prefix(b) > 0 || shared_head(b) > 0);
            if pin_session
                || held_prefix(top) > 0
                || (is_cancelled(top) && shared_head(top) > 0)
                || self.held[top] == 0
                || hinted
            {
                return Some(top);
            }
        }
        if !unowned.is_empty() {
            return Some(best(&unowned));
        }
        let fallback = if mine.is_empty() { &free } else { &mine };
        Some(best(fallback))
    }
}

#[cfg(test)]
#[path = "../test/test_engine_slots.rs"]
mod tests;
