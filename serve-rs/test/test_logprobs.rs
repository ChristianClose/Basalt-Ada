use super::*;

/// The spec's `lp` helper: an entry for `token` with logprob -0.5 and no alternatives.
fn lp(token: &str) -> LpEntry {
    LpEntry {
        token: token.to_string(),
        logprob: -0.5,
        bytes: token.as_bytes().to_vec(),
        top_logprobs: Vec::new(),
    }
}

// ---- checked / engine_key (Check.test_fields, Check.test_engine_key) ---------------

#[test]
fn the_request_check() {
    assert_eq!(checked(None, None), Ok(None));
    assert_eq!(checked(Some(&json!(false)), None), Ok(None));
    assert_eq!(checked(Some(&json!(true)), None), Ok(Some(0)));
    assert_eq!(
        checked(Some(&json!(true)), Some(&json!(20))),
        Ok(Some(20))
    );
    // A string `logprobs`, an out-of-range `top_logprobs`, a float, a bool, a `top_logprobs`
    // without `logprobs: true`, and a false `logprobs` with a `top_logprobs`.
    for bad in [
        json!({ "logprobs": "yes" }),
        json!({ "logprobs": true, "top_logprobs": 21 }),
        json!({ "logprobs": true, "top_logprobs": -1 }),
        json!({ "logprobs": true, "top_logprobs": 2.0 }),
        json!({ "logprobs": true, "top_logprobs": true }),
        json!({ "top_logprobs": 3 }),
        json!({ "logprobs": false, "top_logprobs": 3 }),
    ] {
        assert!(
            checked(bad.get("logprobs"), bad.get("top_logprobs")).is_err(),
            "{bad}"
        );
    }
    // The error messages, verbatim.
    assert_eq!(
        checked(Some(&json!("yes")), None).unwrap_err(),
        "logprobs: expected true or false"
    );
    assert_eq!(
        checked(Some(&json!(true)), Some(&json!(21))).unwrap_err(),
        "top_logprobs: an integer from 0 to 20"
    );
    assert_eq!(
        checked(Some(&json!(true)), Some(&json!(2.0))).unwrap_err(),
        "top_logprobs: an integer from 0 to 20"
    );
    assert_eq!(
        checked(None, Some(&json!(3))).unwrap_err(),
        "top_logprobs: requires logprobs to be true"
    );
}

#[test]
fn the_engine_key() {
    assert_eq!(engine_key(None), "");
    assert_eq!(engine_key(Some(0)), " logprobs=0");
    assert_eq!(engine_key(Some(5)), " logprobs=5");
    // A negative count is not a key (the checked count never is one, but the guard is the port's).
    assert_eq!(engine_key(Some(-1)), "");
}

// ---- parse_line / token (Check.test_line_and_token) --------------------------------

#[test]
fn the_p_line_and_its_pick() {
    let fields: Vec<String> = "7 -0.5 7:-0.5 9:-1.25".split(' ').map(str::to_string).collect();
    let parsed = parse_line(&fields);
    assert_eq!(parsed, Some((7, -0.5, vec![(7, -0.5), (9, -1.25)])));
    // A line without a logprob, and a malformed alternative, are refused.
    assert_eq!(parse_line(&["7".to_string()]), None);
    assert_eq!(parse_line(&["7".to_string(), "x".to_string()]), None);
    let malformed: Vec<String> = "7 -0.5 zz:-0.5".split(' ').map(str::to_string).collect();
    assert_eq!(parse_line(&malformed), None);

    let pick = token(7, parsed.clone());
    assert_eq!(pick.id, 7);
    assert_eq!(pick.lp, Some((-0.5, vec![(7, -0.5), (9, -1.25)])));
    // A line for another id is not this pick's.
    assert_eq!(token(8, parsed).lp, None);
}

// ---- entry / logprobs_part ---------------------------------------------------------

#[test]
fn the_entry_shape() {
    let parsed = Some((7, -0.5, vec![(7, -0.5), (9, -1.25)]));
    let pick = token(7, parsed);
    let bytes_of = |id: i64| -> Vec<u8> { format!("<t{id}>").into_bytes() };
    let out = entry(&bytes_of, &pick);
    assert_eq!(out.token, "<t7>");
    assert_eq!(out.logprob, -0.5);
    assert_eq!(out.bytes, b"<t7>".to_vec());
    assert_eq!(out.top_logprobs.len(), 2);
    assert_eq!(out.top_logprobs[1].token, "<t9>");
    assert_eq!(out.top_logprobs[1].logprob, -1.25);
    // The JSON keeps Python's key order.
    let json = out.to_json();
    let keys: Vec<&String> = json.as_object().unwrap().keys().collect();
    assert_eq!(keys, vec!["token", "logprob", "bytes", "top_logprobs"]);
}

#[test]
fn the_logprobs_object_orders_reasoning_and_calls() {
    let mut tools: BTreeMap<usize, Vec<LpEntry>> = BTreeMap::new();
    tools.insert(1, vec![lp("<call")]);
    tools.insert(0, vec![lp("<c"), lp(">")]);
    let part = logprobs_part(&[lp("Hi")], &[lp("hm")], &tools);
    assert_eq!(
        part["content"][0]["token"], "Hi"
    );
    assert_eq!(part["reasoning_content"][0]["token"], "hm");
    let calls = part["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["index"], 0);
    assert_eq!(calls[0]["content"][1]["token"], ">");
    assert_eq!(calls[1]["index"], 1);
    // Empty reasoning and tools leave the object with content alone.
    let bare = logprobs_part(&[lp("Hi")], &[], &BTreeMap::new());
    assert!(bare.get("reasoning_content").is_none());
    assert!(bare.get("tool_calls").is_none());
}

// ---- Channels (ChannelRules) -------------------------------------------------------

/// The spec's `Event(kind, text)` / tool events.
fn reasoning(text: &str) -> Event {
    Event::reasoning(text.to_string())
}

fn content(text: &str) -> Event {
    Event::content(text.to_string())
}

fn tool_event(kind: EventKind) -> Event {
    Event::with_call(kind, String::new(), None)
}

fn tokens(out: &[(Channel, LpEntry, Option<usize>)]) -> Vec<(Channel, String, Option<usize>)> {
    out.iter()
        .map(|(channel, entry, index)| (*channel, entry.token.clone(), *index))
        .collect()
}

#[test]
fn thinking_answer_and_held_tokens() {
    // ChannelRules.test_thinking_answer_and_held_tokens
    let mut channels = Channels::new(true);
    let mut out = Vec::new();
    out.extend(channels.token(Some(lp("Let")), "reasoning", "reasoning", &[reasoning("Let")], 0));
    out.extend(channels.token(Some(lp("</th")), "reasoning", "reasoning", &[], 0)); // a held piece of the close
    out.extend(channels.token(Some(lp("ink>")), "reasoning", "content", &[], 0)); // the close: in neither text
    out.extend(channels.token(Some(lp("\n\n")), "content", "content", &[], 0)); // the blank after it: held
    out.extend(channels.token(Some(lp("Hi")), "content", "content", &[content("Hi")], 0));
    assert_eq!(
        tokens(&out),
        vec![(Channel::Reasoning, "Let".to_string(), None), (Channel::Content, "Hi".to_string(), None)]
    );
}

#[test]
fn held_reasoning_text_goes_with_the_close() {
    // ChannelRules.test_held_reasoning_text_goes_with_the_close
    let mut channels = Channels::new(true);
    assert!(channels.token(Some(lp("\n")), "reasoning", "reasoning", &[], 0).is_empty());
    let out = channels.token(
        Some(lp("</think>")),
        "reasoning",
        "content",
        &[reasoning("\n")],
        0,
    );
    assert_eq!(
        tokens(&out),
        vec![(Channel::Reasoning, "\n".to_string(), None)]
    );
}

#[test]
fn calls_and_their_markup() {
    // ChannelRules.test_calls_and_their_markup
    let mut channels = Channels::new(false);
    let mut out = Vec::new();
    out.extend(channels.token(Some(lp("\n\n")), "content", "content", &[], 0));
    out.extend(channels.token(Some(lp("<calls>")), "content", "call", &[], 0));
    out.extend(
        channels.token(Some(lp("<invoke read>")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
    );
    out.extend(
        channels.token(Some(lp("</invoke>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
    );
    out.extend(channels.token(Some(lp("<invoke bash>")), "call", "call", &[], 0));
    out.extend(
        channels.token(Some(lp("</invoke>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
    );
    out.extend(channels.token(Some(lp("</calls>")), "call", "content", &[], 0));
    out.extend(channels.finish(&[], false));
    assert_eq!(
        tokens(&out),
        vec![
            (Channel::Tool, "\n\n".to_string(), Some(0)),
            (Channel::Tool, "<calls>".to_string(), Some(0)),
            (Channel::Tool, "<invoke read>".to_string(), Some(0)),
            (Channel::Tool, "</invoke>".to_string(), Some(0)),
            (Channel::Tool, "<invoke bash>".to_string(), Some(1)),
            (Channel::Tool, "</invoke>".to_string(), Some(1)),
            (Channel::Tool, "</calls>".to_string(), Some(1)),
        ]
    );
}

#[test]
fn written_by_the_server() {
    // ChannelRules.test_written_by_the_server: entry None is a token the server wrote itself.
    let mut channels = Channels::new(true);
    let mut out = channels.token(Some(lp("hm")), "reasoning", "reasoning", &[], 0);
    out.extend(channels.token(None, "reasoning", "content", &[reasoning("hm")], 0)); // the budget's close
    assert_eq!(
        tokens(&out),
        vec![(Channel::Reasoning, "hm".to_string(), None)]
    );
}

#[test]
fn finish_after_unclosed_tool_start_keeps_call_index() {
    // ChannelRules.test_finish_after_unclosed_tool_start_keeps_call_index: call 0 opened
    // (tool_start) and cut off before tool_call: the index must stay 0, never -1.
    let mut channels = Channels::new(false);
    let mut out = Vec::new();
    out.extend(
        channels.token(Some(lp("<call")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
    );
    out.extend(channels.token(Some(lp("arg")), "call", "call", &[], 0));
    out.extend(channels.finish(&[], false));
    assert_eq!(
        tokens(&out),
        vec![
            (Channel::Tool, "<call".to_string(), Some(0)),
            (Channel::Tool, "arg".to_string(), Some(0)),
        ]
    );
    // Call 0 done, call 1 opened and cut off: pending tokens belong to call 1, not call 0.
    let mut channels2 = Channels::new(false);
    let mut out2 = Vec::new();
    out2.extend(
        channels2.token(Some(lp("<a")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
    );
    out2.extend(
        channels2.token(Some(lp("/>")), "call", "call", &[tool_event(EventKind::ToolCall)], 0),
    );
    out2.extend(
        channels2.token(Some(lp("<b")), "call", "call", &[tool_event(EventKind::ToolStart)], 0),
    );
    out2.extend(channels2.token(Some(lp("tail")), "call", "call", &[], 0));
    out2.extend(channels2.finish(&[], false));
    assert_eq!(
        tokens(&out2),
        vec![
            (Channel::Tool, "<a".to_string(), Some(0)),
            (Channel::Tool, "/>".to_string(), Some(0)),
            (Channel::Tool, "<b".to_string(), Some(1)),
            (Channel::Tool, "tail".to_string(), Some(1)),
        ]
    );
}

#[test]
fn the_blank_between_thinking_and_answer_is_dropped() {
    // The `_flush` rule: with thinking on and the answer not yet emitted, leading blanks are the
    // blank between the thinking and the answer, and they stay out of the answer's entries. This
    // is the tail of ChannelRules.test_thinking_answer_and_held_tokens: the close leaves the held
    // pieces out, the blank after it is held, and the answer's flush drops the blank.
    let mut channels = Channels::new(true);
    channels.token(Some(lp("hm")), "reasoning", "reasoning", &[reasoning("hm")], 0);
    // The blank after the thinking's close: held, emits nothing.
    assert!(channels.token(Some(lp("\n")), "content", "content", &[], 0).is_empty());
    // The answer's flush drops the leading blank.
    let out = channels.token(Some(lp("Hi")), "content", "content", &[content("Hi")], 0);
    assert_eq!(
        tokens(&out),
        vec![(Channel::Content, "Hi".to_string(), None)]
    );
    // Once the answer has been emitted, a later blank is the answer's own text and stays.
    channels.token(Some(lp(" there")), "content", "content", &[], 0);
    let out = channels.token(Some(lp("\n")), "content", "content", &[content("\n")], 0);
    assert_eq!(tokens(&out), vec![(Channel::Content, " there".to_string(), None), (Channel::Content, "\n".to_string(), None)]);
}

#[test]
fn framing_tokens_stay_out_of_the_text_channels() {
    // The inkling2/museglimmer rule, over the framing states and tokens directly (the full parser
    // drives arrive with the dialects in p5): a token the parser holds while the state is framing
    // waits in the frame, and a between-token is never kept.
    let mut channels = Channels::new(true);
    // A between-token fed while framing stays out (and emits nothing).
    assert!(channels.token(Some(lp("<|eom|>")), "between", "between", &[], 0).is_empty());
    assert!(channels.finish(&[], false).is_empty());
    // A header state holding a non-between token: it waits in the frame until the body shows.
    let mut channels = Channels::new(true);
    assert!(channels.token(Some(lp("<|content_")), "header", "header", &[], 0).is_empty());
    // The frame falls back to body text when the header token shows text.
    let out = channels.token(Some(lp("hm")), "header", "reasoning", &[reasoning("hm")], 0);
    assert_eq!(
        tokens(&out),
        vec![(Channel::Reasoning, "<|content_".to_string(), None), (Channel::Reasoning, "hm".to_string(), None)]
    );
    // A standalone EOT fed in header emits nothing (museglimmer test tail).
    let mut channels = Channels::new(true);
    assert!(channels.token(Some(lp("<|eot|>")), "header", "header", &[], 0).is_empty());
    assert!(channels.finish(&[], false).is_empty());
}
