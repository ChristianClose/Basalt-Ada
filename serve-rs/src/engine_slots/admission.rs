#[allow(unused_imports)]
use super::*;

#[derive(Clone, Debug)]
pub(super) struct Waiter {
    /// The request's ticket — its unique handle in the line.
    pub(super) ticket: usize,
    /// The session this request is pinned to, if any.
    pub(super) pinned_session: Option<String>,
}

/// A request's place in the line for KV room: `arrival` orders it, `ends` is the slot-end count
/// when it last asked. Python's `slots.RoomWaiter`.
#[derive(Clone, Debug)]
pub(super) struct RoomWaiter {
    /// Arrival order — older requests are served first.
    pub(super) arrival: usize,
    /// The slot-end count when it last asked; `None` until then.
    pub(super) ends: Option<usize>,
}

/// The oldest eligible request takes the next free slot. Python's `slots.AdmissionQueue`.
///
/// The queue owns every waiter and hands out `usize` handles (tickets and arrival numbers), so it
/// stays `Send` — the `Engine` is cloned across threads by the vision-encoder bridge, and
/// identity-by-handle is identity-by-object because tickets and arrivals are unique.
#[derive(Clone, Debug, Default)]
pub struct AdmissionQueue {
    /// Requests waiting for the engine or a free slot that hold no place yet.
    pub(super) waiters: Vec<Waiter>,
    /// Next ticket to hand out.
    pub(super) next_ticket: usize,
    /// Every request's place in the room line, by arrival.
    pub(super) room_waiters: Vec<RoomWaiter>,
    /// Next arrival to hand out.
    pub(super) next_arrival: usize,
    /// The requests currently in the room line, by arrival, oldest first.
    pub(super) room_line: Vec<usize>,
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
    pub(super) fn room_enter(&mut self, arrival: usize) {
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
pub(super) fn first_max_by<T, K, F>(items: &[T], mut key: F) -> Option<&T>
where
    K: PartialOrd,
    F: FnMut(&T) -> K,
{
    items
        .iter()
        .reduce(|best, item| if key(item) > key(best) { item } else { best })
}

/// The element with the minimum key, the FIRST one on ties — Python's `min`.
pub(super) fn first_min_by<T, K, F>(items: &[T], mut key: F) -> Option<&T>
where
    K: PartialOrd,
    F: FnMut(&T) -> K,
{
    items
        .iter()
        .reduce(|best, item| if key(item) < key(best) { item } else { best })
}

pub(super) static NEXT_THREAD_IDENT: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Each thread's stable numeric identity, for `slot_thread` — Python's `threading.get_ident()`.
    pub(super) static THREAD_IDENT: u64 = NEXT_THREAD_IDENT.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn thread_ident() -> u64 {
    THREAD_IDENT.with(|ident| *ident)
}
