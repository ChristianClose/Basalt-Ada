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
mod tests {
    use super::*;

    fn busy(sessions: &[&str]) -> HashSet<String> {
        sessions.iter().map(|session| session.to_string()).collect()
    }

    // -- The slot line (mirrors serve/tests/test_concurrency.py::Admission) ----------------

    #[test]
    fn first_come_first_served() {
        let mut queue = AdmissionQueue::new();
        let a = queue.join(None);
        let b = queue.join(None);
        assert!(!queue.may_go(b, &busy(&[])));
        assert!(queue.may_go(a, &busy(&[])));
        queue.leave(a);
        assert!(queue.may_go(b, &busy(&[])));
    }

    #[test]
    fn only_eligible_waiters_hold_the_line() {
        let mut queue = AdmissionQueue::new();
        let pinned = queue.join(Some("A".to_string()));
        let ordinary = queue.join(None);
        let same_session = queue.join(Some("A".to_string()));
        let other_session = queue.join(Some("B".to_string()));
        let busy_a = busy(&["A"]);

        assert!(!queue.may_go(pinned, &busy_a));
        assert!(queue.may_go(ordinary, &busy_a));
        assert!(
            !queue.may_go(other_session, &busy_a),
            "the oldest eligible request still goes first"
        );
        queue.leave(ordinary);
        assert!(queue.may_go(other_session, &busy_a));
        assert_eq!(queue.len(), 3, "blocked requests stay in the line");
        assert!(
            queue.may_go(pinned, &busy(&[])),
            "the freed pin retains its original position"
        );
        assert!(!queue.may_go(same_session, &busy(&[])));
        assert!(!queue.may_go(other_session, &busy(&[])));
        queue.leave(pinned);
        assert!(queue.may_go(same_session, &busy(&[])));
    }

    #[test]
    fn no_overtaking() {
        let mut queue = AdmissionQueue::new();
        let head = queue.join(None);
        let rest: Vec<usize> = (0..3).map(|_| queue.join(None)).collect();
        for ticket in &rest {
            assert!(!queue.may_go(*ticket, &busy(&[])));
        }
        assert!(queue.may_go(head, &busy(&[])));
    }

    #[test]
    fn leaving_is_idempotent_and_an_outsider_does_not_go() {
        let mut queue = AdmissionQueue::new();
        let a = queue.join(None);
        let b = queue.join(None);
        queue.leave(a);
        queue.leave(a); // already gone: harmless
        assert_eq!(queue.len(), 1);
        // A ticket that never joined is not in the line, so with `b` waiting it does not go.
        assert!(!queue.may_go(999, &busy(&[])));
        assert!(queue.may_go(b, &busy(&[])));
    }

    // -- The KV-room line (semantics from slots.py's docstrings and process_batch.py's flow) --

    #[test]
    fn with_nobody_waiting_any_request_may_ask() {
        let mut queue = AdmissionQueue::new();
        let place = queue.arrive();
        // The room line is empty, so any request may ask — and asking does not reserve a place.
        assert!(queue.room_may_ask(place, 0, false));
        assert!(queue.room_is_empty());
    }

    #[test]
    fn the_oldest_waiting_request_asks_first() {
        let mut queue = AdmissionQueue::new();
        let first = queue.arrive();
        let second = queue.arrive();
        queue.room_refused(first, 5); // the first is in the room line, refused at slot-end 5
        assert!(queue.room_may_ask(first, 6, false)); // a slot ended: the head may ask
        assert!(!queue.room_may_ask(second, 6, false)); // the second is behind it
    }

    #[test]
    fn a_refused_request_waits_for_the_next_slot_end() {
        let mut queue = AdmissionQueue::new();
        let place = queue.arrive();
        assert!(queue.room_may_ask(place, 0, false)); // first ask: the line is empty
        queue.room_refused(place, 0); // the engine had no room
        assert!(!queue.room_may_ask(place, 0, false)); // it may not ask again at the same count
        assert!(queue.room_may_ask(place, 1, false)); // a slot ended: it may ask again
        queue.room_refused(place, 1);
        assert!(!queue.room_may_ask(place, 1, false));
        assert!(queue.room_may_ask(place, 1, true)); // or when no slot runs
    }

    #[test]
    fn leaving_the_room_line_lets_the_next_oldest_ask_at_once() {
        let mut queue = AdmissionQueue::new();
        let first = queue.arrive();
        let second = queue.arrive();
        queue.room_refused(first, 5);
        queue.room_refused(second, 5);
        assert!(!queue.room_may_ask(second, 5, false)); // the first is the head
        queue.room_leave(first); // the first is admitted: the second's wait resets
        assert!(queue.room_may_ask(second, 5, false)); // so the next oldest asks at once
    }

    #[test]
    fn the_room_line_is_ordered_by_arrival_not_by_insertion() {
        let mut queue = AdmissionQueue::new();
        let first = queue.arrive(); // 0
        let second = queue.arrive(); // 1
        // The second joins the room line first; the first joins later but is older, so it takes the head.
        queue.room_refused(second, 3);
        queue.room_refused(first, 3);
        assert!(queue.room_may_ask(first, 4, false));
        assert!(!queue.room_may_ask(second, 4, false));
    }

    // -- The BDONE check (mirrors process_slots.py::_check_bdone) ---------------------------

    #[test]
    fn a_bdone_that_agrees_with_what_the_request_received_passes() {
        let fields = ["BDONE", "0", "9", "stop", "1.0", "3", "9"];
        assert!(check_bdone(0, &fields, 9, false, false).is_ok());
        // an error or room end is the engine's own failure note, not a count mismatch
        assert!(check_bdone(0, &["BDONE", "0", "9", "error"], 0, false, false).is_ok());
        assert!(check_bdone(0, &["BDONE", "0", "9", "room"], 0, false, false).is_ok());
        // a cancelled request is never checked, and a cancel it was sent for passes
        assert!(check_bdone(0, &["BDONE", "0", "1", "stop"], 9, true, false).is_ok());
        assert!(check_bdone(0, &["BDONE", "0", "9", "cancel"], 9, false, true).is_ok());
    }

    #[test]
    fn a_bdone_that_disagrees_names_the_slot_and_the_counts() {
        let fields = ["BDONE", "0", "5", "stop", "1.0"];
        let error = check_bdone(1, &fields, 6, false, false).unwrap_err();
        assert_eq!(error.message(), "slot 1 ended with stop after 5 tokens, received 6");
        assert!(error.is_engine());

        let error = check_bdone(1, &["BDONE", "0", "x", "stop"], 6, false, false).unwrap_err();
        assert_eq!(error.message(), "slot 1 sent an invalid BDONE");

        let error = check_bdone(1, &["BDONE", "0"], 6, false, false).unwrap_err();
        assert_eq!(error.message(), "slot 1 sent an invalid BDONE");

        let error = check_bdone(1, &["BDONE", "0", "9", "cancel"], 9, false, false).unwrap_err();
        assert_eq!(error.message(), "slot 1 cancelled without BSTOP after 9 tokens");
    }

    // -- Slot picking (mirrors test_parallel.py::PickSlot / SessionAffinity and
    //    test_parallel_slots.py::SlotHint) -------------------------------------------------

    /// The slots' idle conversations (id lists): what the engine holds, and what it would say each
    /// covers of a prompt. Python's `PickSlot.hold`.
    fn hold(state: &mut SlotState, held: &[Vec<usize>]) {
        state.held = held.iter().map(Vec::len).collect();
    }

    /// Pick a slot for `prompt` given the slots' idle conversations. Python's `PickSlot.pick`.
    fn pick(
        state: &SlotState,
        held: &[Vec<usize>],
        prompt: &[usize],
        session: Option<&str>,
    ) -> Option<usize> {
        let meet: Vec<usize> = held
            .iter()
            .map(|conversation| {
                if !conversation.is_empty()
                    && conversation.len() < prompt.len()
                    && prompt[..conversation.len()] == *conversation
                {
                    conversation.len()
                } else {
                    0
                }
            })
            .collect();
        state.pick_slot(&meet, prompt.len(), session, false, &[], None)
    }

    #[test]
    fn the_slot_that_holds_the_conversation() {
        let mut state = SlotState::new(3, 0);
        let held = vec![vec![1, 2, 3], vec![], vec![1, 2, 3, 4, 5]];
        hold(&mut state, &held); // slot_held = [3, 0, 5]
        state.used = vec![5.0, 0.0, 9.0];
        assert_eq!(pick(&state, &held, &[1, 2, 3, 4, 5, 6], None), Some(2)); // the longest held start
        assert_eq!(pick(&state, &held, &[1, 2, 3, 9], None), Some(0));
        assert_eq!(pick(&state, &held, &[7, 8], None), Some(1)); // no match: the empty slot first
        state.busy[1] = true;
        assert_eq!(pick(&state, &held, &[7, 8], None), Some(0)); // then the one used longest ago
        state.busy = vec![true; 3];
        assert_eq!(pick(&state, &held, &[7, 8], None), None);
        state.busy = vec![false; 3];
        assert_eq!(pick(&state, &held, &[1, 2, 3], None), Some(1)); // a held prompt is never the WHOLE prompt
    }

    #[test]
    fn a_partial_match_does_not_outrank_a_slot_that_holds_nothing() {
        let mut state = SlotState::new(2, 0);
        state.held = vec![4000, 0];
        state.used = vec![0.0, 5.0];
        // 3 of its 40 tokens: a shared head, not a continuation
        assert_eq!(state.pick_slot(&[3, 0], 40, None, false, &[], None), Some(1));
        // all 4000: the conversation's own slot
        assert_eq!(state.pick_slot(&[4000, 0], 4040, None, false, &[], None), Some(0));
        // and the session's own slot does not change that
        assert_eq!(state.pick_slot(&[3, 0], 40, Some("s"), false, &[], None), Some(1));
    }

    #[test]
    fn a_long_shared_head_goes_to_the_slot_that_holds_it() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![7000, 0, 6900];
        state.used = vec![5.0, 0.0, 1.0];
        // its checkpoint, not the empty slot; the older chat first
        assert_eq!(state.pick_slot(&[6700, 0, 6700], 6750, None, false, &[], None), Some(2));
        assert_eq!(state.pick_slot(&[6700, 0, 0], 6750, None, false, &[], None), Some(0));
        // below the minimum: the empty slot keeps slot 0's chat
        assert_eq!(state.pick_slot(&[1000, 0, 0], 1050, None, false, &[], None), Some(1));
        // a continuation still outranks a shared head
        assert_eq!(state.pick_slot(&[7000, 0, 6700], 7050, None, false, &[], None), Some(0));
        // a live session-owned slot holding another conversation is not clobbered by a shared head
        // when an unowned slot is free
        state.claim_slot(0, Some("s1"));
        assert_eq!(state.pick_slot(&[6700, 0, 0], 6750, Some("s1"), false, &[], None), Some(1));
    }

    #[test]
    fn a_cancelled_slot_reuses_its_checkpoint() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![400, 0, 400];
        state.cancelled = vec![true, false, false];
        state.used = vec![5.0, 0.0, 1.0];
        // a cancelled slot reuses its checkpoint even below 1024
        assert_eq!(state.pick_slot(&[350, 0, 0], 380, None, false, &[], None), Some(0));
        // a live non-cancelled slot below 1024 is still protected
        assert_eq!(state.pick_slot(&[0, 0, 350], 380, None, false, &[], None), Some(1));
        // on a tie at >= SHARED_HEAD_MIN, a cancelled slot is reused ahead of a live idle slot
        state.held = vec![7000, 0, 7000];
        state.cancelled = vec![true, false, false];
        state.used = vec![5.0, 0.0, 1.0];
        assert_eq!(state.pick_slot(&[6700, 0, 6700], 6750, None, false, &[], None), Some(0));
        // a session-owned cancelled slot is reused ahead of an unowned empty slot
        state.claim_slot(0, Some("s1"));
        state.held = vec![400, 0, 0];
        state.cancelled = vec![true, false, false];
        assert_eq!(state.pick_slot(&[350, 0, 0], 380, Some("s1"), false, &[], None), Some(0));
        state.held = vec![7000, 0, 0];
        assert_eq!(state.pick_slot(&[6700, 0, 0], 6750, Some("s1"), false, &[], None), Some(0));
        // a non-cancelled early BSTOP must not flag the slot as cancelled
        state.cancelled = vec![false, false, false];
        state.hold(0, 400, false);
        assert!(!state.cancelled[0]);
    }

    #[test]
    fn the_preferred_slot_only_where_it_is_the_requests_to_take() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![100, 100, 100];
        state.used = vec![0.0, 5.0, 9.0];
        let meet = [0, 0, 90]; // slot 2 keeps 90 of its 100 tokens: not a continuation
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], None), Some(0));
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], Some(2)), Some(2));
        assert_eq!(
            state.pick_slot(&[0, 0, 0], 110, None, false, &[], Some(2)),
            Some(0),
            "it covers nothing of the prompt"
        );
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], None), Some(0));
        state.busy[2] = true;
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], Some(2)), Some(0), "busy: never waited for");
        state.busy[2] = false;
        // ownership: the session's own or an unowned slot; another session's is not taken, even with no session
        assert_eq!(state.pick_slot(&meet, 110, Some("s"), false, &[], Some(2)), Some(2));
        state.claim_slot(2, Some("s"));
        assert_eq!(state.pick_slot(&meet, 110, Some("s"), false, &[], Some(2)), Some(2));
        assert_eq!(state.pick_slot(&meet, 110, Some("t"), false, &[], Some(2)), Some(0));
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], Some(2)), Some(0));
        state.owner.clear();
        assert_eq!(state.pick_slot(&meet, 110, None, false, &[], Some(2)), Some(2));
    }

    #[test]
    fn the_preferred_slot_does_not_outrank_a_better_prefix() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![100, 117, 100];
        state.used = vec![5.0, 0.0, 9.0];
        // slot 0's conversation is continued whole (100 of 100 kept); slot 1 is the hint, keeping 98 of its 117
        assert_eq!(state.pick_slot(&[100, 98, 0], 150, None, false, &[], Some(1)), Some(0));
        // a long start shared with another slot ranks above the hint too
        state.held = vec![4000, 117, 0];
        assert_eq!(state.pick_slot(&[1500, 98, 0], 1600, None, false, &[], Some(1)), Some(0));
        // the session's own slot with the hint wins over an unowned slot that holds nothing of the prompt
        state.held = vec![0, 117, 0];
        state.claim_slot(1, Some("s"));
        assert_eq!(state.pick_slot(&[0, 98, 0], 110, Some("s"), false, &[], Some(1)), Some(1));
    }

    #[test]
    fn a_short_match_on_the_preferred_own_slot_does_not_outrank_an_unowned_start() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![100, 100, 100];
        state.used = vec![0.0, 1.0, 2.0];
        state.claim_slot(0, Some("s"));
        let meet = [1, 100, 0]; // the hint matches one token; unowned slot 1 is continued whole
        assert_eq!(state.pick_slot(&meet, 150, Some("s"), false, &[], None), Some(1));
        assert_eq!(state.pick_slot(&meet, 150, Some("s"), false, &[], Some(0)), Some(1));
        state.held = vec![100, 4000, 100]; // a long start shared with an unowned slot ranks above it too
        assert_eq!(state.pick_slot(&[1, 1500, 0], 1600, Some("s"), false, &[], Some(0)), Some(1));
        state.held = vec![117, 117, 100];
        assert_eq!(
            state.pick_slot(&[98, 98, 0], 110, Some("s"), false, &[], Some(0)),
            Some(0),
            "a tie goes to the hint"
        );
        assert_eq!(
            state.pick_slot(&[1, 0, 0], 150, Some("s"), false, &[], Some(0)),
            Some(0),
            "no unowned slot holds a start: it stands in"
        );
        assert_eq!(
            state.pick_slot(&[0, 0, 0], 150, Some("s"), false, &[], Some(0)),
            Some(1),
            "it covers nothing: the least recently used"
        );
        state.held = vec![100, 100, 100];
        assert_eq!(
            state.pick_slot(&[100, 0, 0], 150, Some("s"), false, &[], Some(0)),
            Some(0),
            "continued whole: no hint needed"
        );
    }

    #[test]
    fn a_pinned_session_keeps_its_own_slot_whatever_the_hint() {
        let mut state = SlotState::new(3, 0);
        state.held = vec![100, 100, 100];
        state.used = vec![0.0, 5.0, 9.0];
        state.claim_slot(0, Some("s"));
        assert_eq!(state.pick_slot(&[0, 0, 90], 110, Some("s"), true, &[], Some(2)), Some(0));
        state.busy[0] = true; // its own slot is busy: waits, whatever the hint
        assert_eq!(state.pick_slot(&[0, 0, 90], 110, Some("s"), true, &[], Some(2)), None);
    }

    #[test]
    fn a_wrap_up_pass_returns_to_the_slot_its_last_pass_ended_in() {
        // Four conversations idle in four slots, each holding 117 tokens; the next pass of each
        // keeps only 98 of them (the last pass ran on past what the next prompt keeps), so no slot
        // looks like a continuation of its prompt.
        fn run(hinted: bool) -> usize {
            let mut state = SlotState::new(4, 1);
            state.held = vec![117; 4];
            state.used = vec![1.0, 2.0, 3.0, 4.0];
            let mut stamps: Vec<RequestStamps> = (0..4).map(|_| RequestStamps::default()).collect();
            for i in 0..4 {
                state.stamp_slot(Some(&mut stamps[i]), i);
            }
            let mut where_ = [Some(0usize), Some(1), Some(2), Some(3)]; // the slot each conversation's cache sits in
            let mut now = 10.0;
            let mut misses = 0;
            for i in [3usize, 0, 2, 1] {
                // the order the wrap-up passes arrive in
                let meet: Vec<usize> = (0..4).map(|b| if where_[i] == Some(b) { 98 } else { 0 }).collect();
                let prefer = if hinted { state.slot_hint(Some(&stamps[i])) } else { None };
                let slot = state
                    .pick_slot(&meet, 110, None, false, &[], prefer)
                    .expect("a free slot");
                if where_[i] != Some(slot) {
                    // read again from the start, over whatever the slot held
                    misses += 1;
                    for j in 0..4 {
                        if where_[j] == Some(slot) {
                            where_[j] = None;
                        }
                    }
                    where_[i] = Some(slot);
                }
                now += 1.0;
                state.hold(slot, 110, false);
                state.used[slot] = now;
            }
            misses
        }
        assert!(run(false) >= 2, "each miss wipes a conversation whose pass has not come yet");
        assert_eq!(run(true), 0);
    }

    #[test]
    fn a_slot_hint_ends_when_the_slot_is_used_or_the_engine_restarts() {
        let mut state = SlotState::new(2, 1);
        let mut stamps = RequestStamps::default();
        state.stamp_slot(Some(&mut stamps), 1);
        assert_eq!(stamps.last_slot, Some(LastSlot { slot: 1, gen: 1, epoch: 0 }));
        assert_eq!(state.slot_hint(Some(&stamps)), Some(1));
        assert_eq!(state.slot_hint(None), None);
        assert_eq!(state.slot_hint(Some(&RequestStamps::default())), None);
        state.hold(1, 5, false); // another request held the slot since
        assert_eq!(state.slot_hint(Some(&stamps)), None);
        state.stamp_slot(Some(&mut stamps), 1);
        state.busy[1] = true;
        assert_eq!(state.slot_hint(Some(&stamps)), None);
        state.busy[1] = false;
        assert_eq!(state.slot_hint(Some(&stamps)), Some(1));
        state.gen = 2; // the engine restarted
        assert_eq!(state.slot_hint(Some(&stamps)), None);
        state.gen = 1;
        state.epoch = vec![0]; // and came back with fewer slots: the stamp's index is out of range
        state.busy = vec![false];
        assert_eq!(state.slot_hint(Some(&stamps)), None);
    }

    #[test]
    fn a_slot_hint_is_the_requests_own() {
        let mut state = SlotState::new(3, 1);
        let mut first = RequestStamps::default();
        let second = RequestStamps::default();
        state.stamp_slot(Some(&mut first), 1);
        state.stamp_slot(None, 0); // an engine call without stamps records nothing
        assert_eq!(state.slot_hint(Some(&first)), Some(1));
        assert_eq!(state.slot_hint(Some(&second)), None); // an unrelated request has no hint
        assert_eq!(second.last_slot, None);
        state.held = vec![100, 100, 100];
        state.used = vec![9.0, 5.0, 0.0];
        let meet = [0, 90, 0]; // the unrelated prompt shares 90 tokens with slot 1's conversation
        assert_eq!(
            state.pick_slot(&meet, 110, None, false, &[], state.slot_hint(Some(&second))),
            Some(2),
            "still the least recently used"
        );
        assert_eq!(
            state.pick_slot(&meet, 110, None, false, &[], state.slot_hint(Some(&first))),
            Some(1)
        );
    }

    #[test]
    fn a_repeated_session_takes_its_own_slot() {
        let mut state = SlotState::new(3, 0);
        let held = vec![vec![1, 2, 3, 4], vec![1, 2], vec![9, 9]];
        hold(&mut state, &held);
        state.used = vec![0.0, 1.0, 2.0];
        // the longest held prefix would be slot 0; the session owns slot 1 and that wins
        assert_eq!(pick(&state, &held, &[1, 2, 3, 4, 5], Some("s1")), Some(0));
        state.claim_slot(1, Some("s1"));
        assert_eq!(pick(&state, &held, &[1, 2, 3, 4, 5], Some("s1")), Some(1));
        assert_eq!(state.owner.get(&1).map(String::as_str), Some("s1"));
    }

    #[test]
    fn a_prompt_the_sessions_slots_hold_none_of_takes_an_unowned_slot() {
        let mut state = SlotState::new(3, 0);
        let held = vec![vec![1, 2, 3, 4], vec![7, 8], vec![]];
        hold(&mut state, &held);
        state.claim_slot(0, Some("s1"));
        // no match anywhere: an empty slot
        assert_eq!(pick(&state, &held, &[5, 6, 7], Some("s1")), Some(2));
        state.claim_slot(2, Some("s1"));
        assert_eq!(state.owner.get(&0).map(String::as_str), Some("s1"));
        assert_eq!(state.owner.get(&2).map(String::as_str), Some("s1"));
        state.claim_slot(1, Some("s2"));
        hold(&mut state, &[vec![1, 2, 3, 4], vec![7, 8], vec![3, 4]]);
        state.used = vec![5.0, 0.0, 1.0];
        // nothing unowned: its own least recently used
        assert_eq!(pick(&state, &held, &[5, 6, 7], Some("s1")), Some(2));
    }

    #[test]
    fn another_sessions_slot_is_taken_only_when_no_unowned_one_is_free() {
        let mut state = SlotState::new(3, 0);
        let held = vec![vec![], vec![], vec![]];
        hold(&mut state, &held);
        state.claim_slot(0, Some("s1"));
        state.claim_slot(1, Some("s2"));
        // slot 2 is unowned, so a third session gets it rather than evicting anyone
        assert_eq!(pick(&state, &held, &[7], Some("s3")), Some(2));
        // with no unowned slot free, a session takes another's - the least recently used of them
        state.busy = vec![true; 3];
        assert_eq!(pick(&state, &held, &[7], Some("s3")), None);
        state.busy = vec![false, false, true];
        state.used = vec![5.0, 1.0, 0.0];
        assert_eq!(pick(&state, &held, &[7], Some("s3")), Some(1));
    }

    // -- The slot-choice log line (mirrors test_parallel.py::SessionAffinity) ---------------

    #[test]
    fn a_move_off_the_sessions_slot_is_logged() {
        let mut state = SlotState::new(3, 0);
        state.claim_slot(0, Some("s"));
        // "PMATCH 1 584157:585600 0:0 0:0" -> meet [584157, 0, 0], slot_held corrected to [585600, 0, 0]
        let meet = [584157, 0, 0];
        state.held = vec![585600, 0, 0];
        assert_eq!(state.pick_slot(&meet, 587182, Some("s"), false, &[], None), Some(1));
        // the engine marks the slot's turn when the prompt keeps the chain's anchor: it stays
        let meet_turn = [584157, 0, 0];
        let turns = [0usize];
        state.held = vec![585600, 0, 0];
        assert_eq!(state.pick_slot(&meet_turn, 587182, Some("s"), false, &turns, None), Some(0));
        assert_eq!(state.slot_choice_note(0, &meet_turn, 587182, Some("s"), &turns), None);
        let note = state
            .slot_choice_note(1, &meet, 587182, Some("s"), &[])
            .expect("a note");
        assert!(note.contains("slot 0 holds 584157 of them (585600 held)"), "{note}");
        assert!(note.contains("no turn checkpoint"), "{note}");
        assert_eq!(state.slot_choice_note(0, &meet, 587182, Some("s"), &[]), None, "its own slot: nothing to say");
        state.busy[0] = true;
        assert!(state
            .slot_choice_note(1, &meet, 587182, Some("s"), &[])
            .expect("a note")
            .contains("it is busy"));
        state.busy[0] = false;
        assert_eq!(
            state.slot_choice_note(1, &meet, 587182, Some("t"), &[]),
            None,
            "another session's slot: kept by design"
        );
        assert_eq!(
            state.slot_choice_note(1, &[1000, 0, 0], 1050, Some("s"), &[]),
            None,
            "a short shared head: no line"
        );
        // another session owning a longer-matching slot must not hide bypassing this session's own matching slot
        let mut other = SlotState::new(3, 0);
        other.claim_slot(0, Some("other"));
        other.claim_slot(1, Some("s"));
        other.held = vec![600000, 585600, 0];
        let masked = other
            .slot_choice_note(2, &[600000, 584157, 0], 587182, Some("s"), &[])
            .expect("a note");
        assert!(masked.contains("slot 1 holds 584157 of them (585600 held)"), "{masked}");
        assert!(masked.contains("no turn checkpoint"), "{masked}");
        let mut third = SlotState::new(3, 0);
        third.claim_slot(0, Some("other"));
        third.held = vec![600000, 0, 0];
        assert_eq!(third.slot_choice_note(1, &[600000, 0, 0], 605000, Some("s"), &[]), None);
        let mut fourth = SlotState::new(3, 0);
        fourth.claim_slot(0, Some("other"));
        fourth.held = vec![600000, 585600, 0];
        assert!(fourth
            .slot_choice_note(2, &[600000, 584157, 0], 587182, None, &[])
            .expect("a note")
            .contains("slot 1 holds 584157 of them (585600 held)"));
    }

    // -- The solo gate and the queue counters (mirrors test_parallel_restart.py) ------------

    #[test]
    fn a_request_alone_in_a_slot_may_go_solo() {
        let mut state = SlotState::new(2, 1);
        state.busy[0] = true; // exactly one slot runs
        let info: HashMap<String, String> = [("slot_cache".to_string(), "1".to_string())].into_iter().collect();
        assert!(state.may_go_solo(64, 0, false, &info));
        // _take_control transitions waiting -> admitting atomically before attach()/PMATCH runs
        state.admitting = 1;
        assert!(!state.may_go_solo(64, 0, false, &info));
        state.admitting = 0;
        assert!(state.may_go_solo(64, 0, false, &info));
        // a waiter queued in AdmissionQueue also blocks _may_go_solo
        let ticket = state.admission.join(None);
        assert!(!state.may_go_solo(64, 0, false, &info));
        state.admission.leave(ticket);
        assert!(state.may_go_solo(64, 0, false, &info));
        // a request waiting for KV room blocks it too
        let place = state.admission.arrive();
        state.admission.room_refused(place, 0);
        assert!(!state.may_go_solo(64, 0, false, &info));
        state.admission.room_leave(place);
        assert!(state.may_go_solo(64, 0, false, &info));
    }

    #[test]
    fn the_solo_path_needs_its_conditions() {
        let mut state = SlotState::new(2, 1);
        state.busy[0] = true;
        let info: HashMap<String, String> = [("slot_cache".to_string(), "1".to_string())].into_iter().collect();
        // neither of the slots is free, or two run at once
        state.busy[0] = false;
        assert!(!state.may_go_solo(64, 0, false, &info));
        state.busy[0] = true;
        state.busy[1] = true;
        assert!(!state.may_go_solo(64, 0, false, &info));
        state.busy[1] = false;
        // a request that already went solo twice, or has too little left
        assert!(!state.may_go_solo(64, 2, false, &info));
        assert!(!state.may_go_solo(31, 0, false, &info));
        // embeddings run on the solo window where they are
        assert!(!state.may_go_solo(64, 0, true, &info));
        // the engine must advertise slot_cache, and not be continuous
        let no_cache = HashMap::new();
        assert!(!state.may_go_solo(64, 0, false, &no_cache));
        let zero_cache =
            HashMap::from([("slot_cache".to_string(), "0".to_string())]);
        assert!(!state.may_go_solo(64, 0, false, &zero_cache), "a zero fact is not set");
        let continuous = HashMap::from([
            ("slot_cache".to_string(), "1".to_string()),
            ("continuous".to_string(), "1".to_string()),
        ]);
        assert!(!state.may_go_solo(64, 0, false, &continuous));
        // a slot0-only solo engine needs solo_any_slot to run anywhere
        let slot0 = HashMap::from([
            ("slot_cache".to_string(), "1".to_string()),
            ("slot0_solo".to_string(), "1".to_string()),
        ]);
        assert!(!state.may_go_solo(64, 0, false, &slot0));
        let slot0_any = HashMap::from([
            ("slot_cache".to_string(), "1".to_string()),
            ("slot0_solo".to_string(), "1".to_string()),
            ("solo_any_slot".to_string(), "1".to_string()),
        ]);
        assert!(state.may_go_solo(64, 0, false, &slot0_any));
        // a queued request blocks it
        state.waiting = 1;
        assert!(!state.may_go_solo(64, 0, false, &info));
    }

    // -- Holds, claims, views and counters --------------------------------------------------

    #[test]
    fn a_hold_moves_the_epoch_and_records_the_cancellation() {
        let mut state = SlotState::new(2, 0);
        state.hold(0, 400, true);
        assert_eq!(state.held[0], 400);
        assert_eq!(state.epoch[0], 1);
        assert!(state.cancelled[0]);
        state.hold(0, -5, false); // a negative count clamps to zero
        assert_eq!(state.held[0], 0);
        assert_eq!(state.epoch[0], 2);
        assert!(!state.cancelled[0]);
    }

    #[test]
    fn a_solo_run_keeps_its_prompt_and_every_token_but_the_last() {
        let mut state = SlotState::new(2, 0);
        state.solo_kept(Some(1), 100, 5, false, 42.0);
        assert_eq!(state.held[1], 104); // 100 + 5 - 1
        assert_eq!(state.used[1], 42.0);
        state.solo_kept(None, 100, 5, false, 42.0); // no slot: nothing recorded
        state.solo_kept(Some(0), 100, 0, false, 7.0); // nothing generated: the slot holds nothing
        assert_eq!(state.held[0], 0);
        assert_eq!(state.used[0], 7.0);
    }

    #[test]
    fn a_claim_binds_the_slot_to_its_session_and_thread() {
        let mut state = SlotState::new(2, 0);
        state.claim_slot(0, Some("s"));
        assert_eq!(state.owner.get(&0).map(String::as_str), Some("s"));
        assert!(state.thread[0].is_some());
        state.claim_slot(1, None); // no session: the thread is still recorded
        assert!(state.thread[1].is_some());
        assert_eq!(state.owner.get(&1), None);
    }

    #[test]
    fn the_slot_view_names_the_running_thread_and_the_held_tokens() {
        let mut state = SlotState::new(2, 0);
        state.busy[0] = true;
        state.claim_slot(0, Some("s"));
        state.held[1] = 99;
        let view = state.slot_view();
        assert_eq!(view.len(), 2);
        assert_eq!(view[0].owner, state.thread[0]);
        assert_eq!(view[0].held, 0);
        assert_eq!(view[1].owner, None, "an idle slot names no thread");
        assert_eq!(view[1].held, 99);
    }

    #[test]
    fn the_queue_depth_counts_waiters_and_admission_places() {
        let mut state = SlotState::new(2, 0);
        assert_eq!(state.queue_depth(), 0);
        let ticket = state.admission.join(None);
        assert_eq!(state.queue_depth(), 1);
        state.waiting = 2;
        assert_eq!(state.queue_depth(), 3);
        state.admission.leave(ticket);
        assert_eq!(state.queue_depth(), 2);
    }

    #[test]
    fn a_shorter_waiting_prompt_gives_way_only_when_a_slot_is_free() {
        let mut state = SlotState::new(2, 0);
        state.wait_lens = vec![WaitEntry { id: 0, plen: 10, gave_way: false }];
        // both slots free: a shorter waiting prompt (10 * 2 <= 100) gives way
        assert!(state.shorter_waiting(100, 1));
        // no slot free
        state.busy[0] = true;
        state.busy[1] = true;
        assert!(!state.shorter_waiting(100, 1));
        state.busy = vec![false; 2];
        // no waiting prompt under half the length
        assert!(!state.shorter_waiting(10, 1));
    }}
