#[allow(unused_imports)]
use super::*;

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
