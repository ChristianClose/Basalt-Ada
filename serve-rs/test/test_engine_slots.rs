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
}

