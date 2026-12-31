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

#[test]
fn drain_slot_and_release_slot_handle_infinite_end_without_panicking() {
    let q = crate::engine_run::Queue::new();
    q.put_line("BT 0 248046".to_string());
    q.put_line("BDONE 0 1 stop 10.0 5.0 1 1 0 0 0 0".to_string());
    let cancel = WakeEvent::new();
    let is_current = || true;
    let alive = || true;
    let batch_progress = || monotonic_secs();
    let on_silence = |what: &str| SoloFailure::Died(what.to_string());
    let seams = DrainSeams {
        is_current: &is_current,
        alive: &alive,
        batch_progress: &batch_progress,
        on_silence: &on_silence,
    };
    let mut received = Some(0i64);
    let outcome = drain_slot(&q, 0, f64::INFINITY, Some(&cancel), 300.0, &seams, &mut received);
    match outcome {
        DrainState::Done(fields) => {
            assert_eq!(fields[0], "BDONE");
            assert_eq!(fields[1], "0");
            assert_eq!(fields[2], "1");
            assert_eq!(fields[3], "stop");
        }
        other => panic!(
            "expected DrainState::Done, got {}",
            match other {
                DrainState::Gone => "Gone",
                DrainState::Wait => "Wait",
                DrainState::Done(_) => unreachable!(),
            }
        ),
    }
    assert_eq!(received, Some(1));

    // Also cover the `SlotBackground::run` (`end = f64::INFINITY, stop_ev = None`) path.
    let run = Arc::new(EngineRun::new(false, 1));
    run.queues().slot_q[0].put_line("BDONE 0 2 stop 10.0 5.0 1 1 0 0 0 0".to_string());
    let slots = Arc::new(Mutex::new(SlotState::new(1, 1)));
    slots.lock().unwrap().busy[0] = true;
    let slots_cv = Arc::new(Condvar::new());
    let slot_drafts = Arc::new(Mutex::new(HashMap::new()));
    let gen = Arc::new(AtomicU64::new(1));
    let bg = SlotBackground {
        q: Arc::clone(&run.queues().slot_q[0]),
        run,
        slots: Arc::clone(&slots),
        slots_cv,
        slot_drafts,
        slot: 0,
        prompt_size: Some(10),
        received: Some(2),
        cancel: None,
        gen,
        born: 1,
        silence_s: 300.0,
    };
    bg.run();
    assert!(!slots.lock().unwrap().busy[0], "SlotBackground::run must free the slot after BDONE");
}

#[test]
fn release_slot_when_done_with_unset_cancel_frees_slot_without_panicking() {
    let run = Arc::new(EngineRun::new(false, 1));
    run.queues().slot_q[0].put_line("BDONE 0 3 stop 10.0 5.0 1 1 0 0 0 0".to_string());
    let slots = Arc::new(Mutex::new(SlotState::new(1, 1)));
    slots.lock().unwrap().busy[0] = true;
    let slots_cv = Arc::new(Condvar::new());
    let ctl = Arc::new(Ctl::new());
    let prompt_lock = Arc::new(Mutex::new(()));
    let slot_drafts = Arc::new(Mutex::new(HashMap::new()));
    let gen = Arc::new(AtomicU64::new(1));
    let is_current = || true;
    let alive = || true;
    let death_note = || String::new();
    let batch_progress = || monotonic_secs();
    let info = Mutex::new(HashMap::new());
    let run_figs = Mutex::new(crate::engine::RunFigures::default());
    let ctx = BatchCtx {
        run: &run,
        slots: &slots,
        slots_cv: &slots_cv,
        ctl: &ctl,
        prompt_lock: &prompt_lock,
        slot_drafts: &slot_drafts,
        gen: &gen,
        is_current: &is_current,
        alive: &alive,
        death_note: &death_note,
        batch_progress: &batch_progress,
        silence_s: 300.0,
        info: &info,
        max_context: 4096,
        run_figs: &run_figs,
    };
    let cancel = Arc::new(WakeEvent::new());
    match release_slot_when_done(&ctx, 0, Some(10), 1.0, Some(&cancel), 1, Some(3)) {
        SlotRelease::Freed(Some(fields)) => {
            assert_eq!(fields[0], "BDONE");
            assert_eq!(fields[2], "3");
        }
        other => panic!("expected SlotRelease::Freed(Some(..)), got {other:?}"),
    }
    assert!(!slots.lock().unwrap().busy[0], "slot 0 must be freed on normal EOS completion");
}
