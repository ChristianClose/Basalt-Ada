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
