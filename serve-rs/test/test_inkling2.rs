use super::*;
use serde_json::json;

/// The model's official Jinja chat template (`serve/tests/fixtures/inkling2_chat_template.jinja`).
const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/inkling2_chat_template.jinja");
/// The golden corpus the template must reproduce (`serve/tests/fixtures/inkling2_golden.json`).
const GOLDEN: &str = include_str!("../../serve/tests/fixtures/inkling2_golden.json");

/// Python's `EFFORT`: the template's effort system message, with the rendered level in place of `{}`.
fn effort(text: &str) -> String {
    format!("<|message_system|><|content_text|>Thinking effort level: {text}<|end_message|>")
}

/// What follows the effort message in every Controls case: the user's turn (Python's `self.tail`).
const TAIL: &str = "<|message_user|><|content_text|>hi<|end_message|>";

/// Python's `self.msgs`.
fn user() -> Value {
    json!({"role": "user", "content": "hi"})
}

/// Python's `service().render_prompt(messages, tools, kwargs)`. Inkling 2 has no `effort_end` and an empty
/// `effort_turn`, so `render_prompt` collapses to `template.render(messages, tools, **template_args(kwargs))`
/// — `template_args` being `minimal_off` + `effort_level` + `template_kwargs`, and `add_generation_prompt`
/// defaulting to true. Inkling 2's `minimal_off` is a no-op: the template has a minimal level (0.1), so
/// `render_prompt` never turns `minimal` into thinking off (serve/service_prompt.py:43-48, 102-117).
fn render_prompt(
    messages: Value,
    tools: Option<Value>,
    kwargs: Map<String, Value>,
) -> Result<String, String> {
    let renderer = Inkling2::new().template(OFFICIAL).map_err(|e| e.message)?;
    let d = Inkling2::new();
    let mut kwargs = kwargs;
    // Python's `template_args`: a named effort goes through the dialect's `effort_level`.
    if let Some(eff) = kwargs.get("reasoning_effort").cloned() {
        if !eff.is_null() && eff != Value::String(String::new()) {
            let mapped = d.effort_level(&eff)?;
            kwargs.insert("reasoning_effort".to_string(), mapped);
        }
    }
    let kwargs = d.template_kwargs(&kwargs);
    renderer
        .render(&messages, tools.as_ref(), true, &kwargs)
        .map_err(|e| e.message)
}

// ─── Reference: the template under the server's Jinja settings ─────────────────────────────

/// Python's `Reference.test_the_corpus`: every corpus case renders exactly as transformers did.
#[test]
fn test_the_corpus() {
    let golden: Map<String, Value> = serde_json::from_str(GOLDEN).unwrap();
    let renderer = Inkling2::new().template(OFFICIAL).expect("the official fixture loads");
    for (name, case) in golden {
        let messages = case.get("messages").cloned().expect("messages");
        let tools = match case.get("tools") {
            Some(t) if !t.is_null() => Some(t.clone()),
            _ => None,
        };
        let kwargs = case
            .get("kwargs")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let want = case.get("text").and_then(Value::as_str).expect("text");
        let got = renderer
            .render(&messages, tools.as_ref(), true, &kwargs)
            .expect("renders");
        assert_eq!(got, want, "case {name}");
    }
}

/// Python's `Reference.test_the_server_messages_name_the_tool_of_a_result`.
#[test]
fn test_the_server_messages_name_the_tool_of_a_result() {
    let golden: Map<String, Value> = serde_json::from_str(GOLDEN).unwrap();
    let case = &golden["tool_round"];
    // A client sends tool-call arguments as a JSON string; `openai_to_messages` parses it back.
    let mut messages = Vec::new();
    for m in case["messages"].as_array().unwrap() {
        let mut m = m.as_object().cloned().unwrap();
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array).cloned() {
            let mut new_calls = Vec::new();
            for c in calls {
                let mut c = c.as_object().cloned().unwrap();
                let mut function = c["function"].as_object().cloned().unwrap();
                let args = serde_json::to_string(&function["arguments"]).unwrap();
                function.insert("arguments".to_string(), Value::String(args));
                c.insert("function".to_string(), Value::Object(function));
                new_calls.push(Value::Object(c));
            }
            m.insert("tool_calls".to_string(), Value::Array(new_calls));
        }
        messages.push(Value::Object(m));
    }
    let body = json!({"messages": messages, "tools": case["tools"]});
    let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
    let kwargs = kwargs.as_object().cloned().unwrap_or_default();
    let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
    assert_eq!(prompt, case["text"].as_str().unwrap());
}

/// Python's `Reference.test_the_registry`.
#[test]
fn test_the_registry() {
    let d = crate::dialect::dialect_for(Some("inkling2"), None, None).unwrap();
    assert_eq!(d.name(), "inkling2");
}

// ─── Controls: the effort and thinking switches mapped to the template's ───────────────────

/// Python's `Controls.test_the_default_is_high`.
#[test]
fn test_the_default_is_high() {
    let got = render_prompt(json!([user()]), None, Map::new()).unwrap();
    assert_eq!(got, format!("{}{TAIL}", effort("0.9")));
}

/// Python's `Controls.test_the_levels_are_the_templates`.
#[test]
fn test_the_levels_are_the_templates() {
    for (level, text) in [("low", "0.2"), ("medium", "0.7"), ("high", "0.9"), ("max", "0.99")] {
        let mut kw = Map::new();
        kw.insert("reasoning_effort".to_string(), json!(level));
        let got = render_prompt(json!([user()]), None, kw).unwrap();
        assert_eq!(got, format!("{}{TAIL}", effort(text)), "{level}");
    }
}

/// Python's `Controls.test_minimal_is_the_templates`.
#[test]
fn test_minimal_is_the_templates() {
    let mut kw = Map::new();
    kw.insert("reasoning_effort".to_string(), json!("minimal"));
    let got = render_prompt(json!([user()]), None, kw).unwrap();
    assert_eq!(got, format!("{}{TAIL}", effort("0.1")));
    // Python asserts `svc.thinking_kwargs(kwargs) == {"reasoning_effort": "minimal"}`. The test service
    // names no default effort, so `thinking_kwargs` is the identity (serve/service_prompt.py:160-166) —
    // what it returns is what `openai_to_messages` produced.
    let req = json!({"messages": [user()], "reasoning_effort": "minimal"});
    let (_msgs, _tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
    let want: Map<String, Value> = serde_json::from_str(r#"{"reasoning_effort": "minimal"}"#).unwrap();
    assert_eq!(kwargs.as_object().unwrap(), &want);
}

/// Python's `Controls.test_the_prompt_is_not_prefilled_when_thinking_is_off`.
#[test]
fn test_the_prompt_is_not_prefilled_when_thinking_is_off() {
    let mut kw = Map::new();
    kw.insert("enable_thinking".to_string(), json!(false));
    let got = render_prompt(json!([user()]), None, kw).unwrap();
    assert!(got.ends_with(TAIL));
}

/// Python's `Controls.test_off_is_the_lowest_effort`.
#[test]
fn test_off_is_the_lowest_effort() {
    let mut kw = Map::new();
    kw.insert("enable_thinking".to_string(), json!(false));
    let got = render_prompt(json!([user()]), None, kw).unwrap();
    assert_eq!(got, format!("{}{TAIL}", effort("0")));
}

/// Python's `Controls.test_a_number_is_hundredths`.
#[test]
fn test_a_number_is_hundredths() {
    for (n, text) in [(50i64, "0.5"), (100, "0.99")] {
        let mut kw = Map::new();
        kw.insert("reasoning_effort".to_string(), json!(n));
        let got = render_prompt(json!([user()]), None, kw).unwrap();
        assert_eq!(got, format!("{}{TAIL}", effort(text)), "{n}");
    }
}

/// Python's `Controls.test_the_frontend_spellings`: each client spelling of a thinking level reaches the
/// template's effort message through the frontend.
#[test]
fn test_the_frontend_spellings() {
    let cases: [(Value, &str); 6] = [
        (json!({"reasoning_effort": "none"}), "0"),
        (json!({"reasoning_effort": "xhigh"}), "0.99"),
        (json!({"reasoning_effort": "low"}), "0.2"),
        (json!({"reasoning_budget": 0}), "0"),
        (json!({"chat_template_kwargs": {"enable_thinking": false}}), "0"),
        (json!({}), "0.9"),
    ];
    for (body, want) in cases {
        let mut req = json!({"messages": [user()]});
        for (k, v) in body.as_object().unwrap() {
            req.as_object_mut().unwrap().insert(k.clone(), v.clone());
        }
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
        let needle = format!("Thinking effort level: {want}<");
        assert!(prompt.contains(&needle), "{body} did not render {needle:?}");
    }
}

// ─── Parse: the reply's blocks parsed into reasoning, content and tool calls ────────────────

/// Python's `OFFERED`: the tools the calls below name.
fn offered() -> Vec<Value> {
    vec![
        json!({"name": "search"}),
        json!({"name": "get_weather"}),
        json!({"name": "f"}),
    ]
}

/// Python's `serve.tests.support.merged`: the events collapsed the way the tests compare them.
#[derive(Debug, Clone, PartialEq)]
enum Merged {
    Reasoning(String),
    Content(String),
    Args(String),
    Call(String, Value),
}

fn merged(events: &[Event]) -> Vec<Merged> {
    let mut out: Vec<Merged> = Vec::new();
    for e in events {
        match e.kind {
            EventKind::Reasoning => match out.last_mut() {
                Some(Merged::Reasoning(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Reasoning(e.text.clone())),
            },
            EventKind::Content => match out.last_mut() {
                Some(Merged::Content(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Content(e.text.clone())),
            },
            EventKind::ToolCall => {
                if let Some(c) = &e.call {
                    out.push(Merged::Call(c.name.clone(), Value::Object(c.arguments.clone())));
                }
            }
            EventKind::ToolArgs => match out.last_mut() {
                Some(Merged::Args(t)) => t.push_str(&e.text),
                _ => out.push(Merged::Args(e.text.clone())),
            },
            EventKind::ToolStart => {}
        }
    }
    out
}

/// Python's `parse(text, chunk=None, tools=OFFERED)`: `Inkling2Parser(tools=tools)` (thinking and
/// stream_tools default to true) fed whole or in `chunk`-sized pieces, then finished.
fn parse(text: &str, chunk: Option<usize>) -> Vec<Event> {
    parse_tools(text, chunk, Some(offered()))
}

fn parse_tools(text: &str, chunk: Option<usize>, tools: Option<Vec<Value>>) -> Vec<Event> {
    let mut parser = Inkling2Parser::new(true, tools.as_deref(), true);
    let mut events = Vec::new();
    match chunk {
        None => events.extend(parser.feed(text)),
        Some(size) => {
            let chars: Vec<char> = text.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let end = (i + size).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                events.extend(parser.feed(&piece));
                i = end;
            }
        }
    }
    events.extend(parser.finish());
    events
}

/// Python's `Parse.test_reasoning_then_text`.
#[test]
fn test_reasoning_then_text() {
    let reply = format!("{HEADER}{THINK}Let me see.{END}{HEADER}{TEXT}Four.{END}");
    assert_eq!(
        merged(&parse(&reply, None)),
        vec![
            Merged::Reasoning("Let me see.".into()),
            Merged::Content("Four.".into())
        ]
    );
}

/// Python's `Parse.test_calls_after_the_text`.
#[test]
fn test_calls_after_the_text() {
    let call = |q: &str| {
        format!("{HEADER}search{TOOL_JSON}{{\"name\":\"search\",\"args\":{{\"q\":\"{q}\"}}}}{END}")
    };
    let reply = format!(
        "{HEADER}{THINK}Search twice.{END}{HEADER}{TEXT}On it.{END}{}{}",
        call("one"),
        call("two")
    );
    assert_eq!(
        merged(&parse(&reply, None)),
        vec![
            Merged::Reasoning("Search twice.".into()),
            Merged::Content("On it.".into()),
            Merged::Args("{\"q\":\"one\"}".into()),
            Merged::Call("search".into(), json!({"q": "one"})),
            Merged::Args("{\"q\":\"two\"}".into()),
            Merged::Call("search".into(), json!({"q": "two"})),
        ]
    );
}

/// Python's `Parse.test_every_split_gives_the_same_events`.
#[test]
fn test_every_split_gives_the_same_events() {
    let reply = format!(
        "{HEADER}{THINK}a<b{END}{HEADER}{TEXT}x <|end y{END}{HEADER}get_weather{TOOL_JSON}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Paris\",\"n\":[1,2]}}}}{END}"
    );
    let whole = merged(&parse(&reply, None));
    assert_eq!(
        whole.last().unwrap(),
        &Merged::Call("get_weather".into(), json!({"city": "Paris", "n": [1, 2]}))
    );
    for chunk in [1usize, 2, 3, 7, 13] {
        assert_eq!(merged(&parse(&reply, Some(chunk))), whole, "chunk {chunk}");
    }
}

/// Python's `Parse.test_text_outside_a_block_is_content`.
#[test]
fn test_text_outside_a_block_is_content() {
    assert_eq!(
        merged(&parse("plain words", None)),
        vec![Merged::Content("plain words".into())]
    );
}

/// Python's `Parse.test_a_cut_off_call_is_not_a_call`.
#[test]
fn test_a_cut_off_call_is_not_a_call() {
    let reply = format!("{HEADER}search{TOOL_JSON}{{\"name\":\"search\",\"args\":{{\"q\":\"o");
    assert!(parse(&reply, None)
        .iter()
        .all(|e| !matches!(e.kind, EventKind::ToolCall)));
}

/// Python's `Parse.test_a_cut_off_call_streams_valid_json`.
#[test]
fn test_a_cut_off_call_streams_valid_json() {
    // What was streamed is closed: a value cut inside a string keeps its text, a dangling key, separator,
    // literal or escape is dropped, nothing is invented.
    let head = format!("{HEADER}f{TOOL_JSON}{{\"name\":\"f\",\"args\":");
    let cases: [(&str, Value); 13] = [
        (r#"{"s": "hel"#, json!({"s": "hel"})),
        (r#"{"s": "hello", "#, json!({"s": "hello"})),
        (r#"{"n": 42, "#, json!({"n": 42})),
        (r#"{"s": "a", "n": tr"#, json!({"s": "a"})),
        (r#"{"s": "a", "k"#, json!({"s": "a"})),
        (r#"{"s": "a", "k":"#, json!({"s": "a"})),
        (r#"{"s": "a\"#, json!({"s": "a"})),
        (r#"{"s": "\u00e"#, json!({"s": ""})),
        (r#"{"l": [1, 2"#, json!({"l": [1]})),
        (r#"{"o": {"p": [{"q": null}"#, json!({"o": {"p": [{"q": null}]}})),
        (r#"{"n": 4"#, json!({})),
        (" ", json!({})),
        ("", json!({})),
    ];
    for (cut, want) in cases {
        for chunk in [None, Some(1usize), Some(3)] {
            let events = parse(&(head.clone() + cut), chunk);
            let args: String = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolArgs))
                .map(|e| e.text.clone())
                .collect();
            let parsed: Value = serde_json::from_str(&args).unwrap_or_else(|e| {
                panic!("cut {cut:?} chunk {chunk:?}: streamed {args:?} is not JSON: {e}")
            });
            assert_eq!(parsed, want, "cut {cut:?} chunk {chunk:?}");
            assert!(
                events
                    .iter()
                    .all(|e| !matches!(e.kind, EventKind::ToolCall)),
                "cut {cut:?}"
            );
        }
    }
}

/// Python's `Parse.test_a_whole_call_streams_its_arguments_alone`.
#[test]
fn test_a_whole_call_streams_its_arguments_alone() {
    let reply = format!(
        "{HEADER}f{TOOL_JSON}{}{END}",
        r#"{"name":"f","args": {"a": [1, "x\"y"], "b": {"c": true}} }"#
    );
    for chunk in [None, Some(1usize), Some(2), Some(5)] {
        let events = parse(&reply, chunk);
        let args: String = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolArgs))
            .map(|e| e.text.clone())
            .collect();
        assert_eq!(
            args.trim(),
            r#"{"a": [1, "x\"y"], "b": {"c": true}}"#,
            "chunk {chunk:?}"
        );
        let calls: Vec<Value> = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolCall))
            .map(|e| Value::Object(e.call.as_ref().unwrap().arguments.clone()))
            .collect();
        assert_eq!(
            calls,
            vec![json!({"a": [1, "x\"y"], "b": {"c": true}})],
            "chunk {chunk:?}"
        );
    }
}

/// Python's `Parse.test_without_tools_a_call_is_text`.
#[test]
fn test_without_tools_a_call_is_text() {
    // Nothing offered (tool_choice "none" offers nothing): the call's block is text as written, cut off or
    // whole, and no call event of any kind is sent.
    let call = format!("get_weather{TOOL_JSON}{}", r#"{"name":"get_weather","args":{"city":"Paris"}}"#);
    let tail_of_call = &call[11..]; // past "get_weather"
    let cut_call = &call[..call.len() - 12];
    let cases: [(String, Vec<Merged>); 5] = [
        (
            format!("{HEADER}{THINK}Look it up.{END}{HEADER}{call}{END}"),
            vec![
                Merged::Reasoning("Look it up.".into()),
                Merged::Content(call.clone()),
            ],
        ),
        (
            format!("{HEADER}{TEXT}On it.{END}{HEADER}{call}{END}"),
            vec![Merged::Content(format!("On it.{call}"))],
        ),
        (
            format!("{HEADER}{tail_of_call}{END}"),
            vec![Merged::Content(tail_of_call.to_string())],
        ),
        (
            tail_of_call.to_string(),
            vec![Merged::Content(tail_of_call.to_string())],
        ),
        (
            format!("{HEADER}{cut_call}"),
            vec![Merged::Content(cut_call.to_string())],
        ),
    ];
    for (reply, want) in cases {
        for tools in [None, Some(vec![])] {
            for chunk in [None, Some(1usize), Some(2), Some(3), Some(7), Some(13)] {
                let events = parse_tools(&reply, chunk, tools.clone());
                assert_eq!(merged(&events), want, "{reply:?} chunk {chunk:?}");
                assert!(
                    events.iter().all(|e| !matches!(
                        e.kind,
                        EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall
                    )),
                    "{reply:?}"
                );
            }
        }
    }
}

/// Python's `Parse.test_disabled_native_call_preserves_its_payload_and_boundaries`.
#[test]
fn test_disabled_native_call_preserves_its_payload_and_boundaries() {
    // Marker spellings in a JSON string are data until the native block closes.
    let call = format!("  f  {TOOL_JSON}") + r#"{"name":"f","args":{"example":""# + HEADER + THINK + r#""}}"#;
    for (tail, expect_tail) in [
        (format!("{END}{HEADER}{TEXT}after{END}"), "after".to_string()),
        (String::new(), String::new()),
        (END[..3].to_string(), END[..3].to_string()),
    ] {
        let expected = format!("{call}{expect_tail}");
        let reply = format!("{HEADER}{THINK}before{END}{HEADER}{call}{tail}");
        for chunk in [None, Some(1usize), Some(3), Some(13)] {
            let events = parse_tools(&reply, chunk, Some(vec![]));
            assert_eq!(
                merged(&events),
                vec![
                    Merged::Reasoning("before".into()),
                    Merged::Content(expected.clone())
                ],
                "tail {tail:?} chunk {chunk:?}"
            );
        }
    }
}

/// Python's `Parse.test_the_reply_ends_the_turn`.
#[test]
fn test_the_reply_ends_the_turn() {
    let d = Inkling2::new();
    let stops = d.stop_texts();
    assert_eq!(stops.len(), 1);
    assert_eq!(stops[0], END_TURN);
}

/// Python's `Parse.test_zero_arg_and_spaced_args_streaming_emit_valid_tool_args`.
#[test]
fn test_zero_arg_and_spaced_args_streaming_emit_valid_tool_args() {
    let cases: [(String, Value); 2] = [
        (
            format!("{HEADER}get_time{TOOL_JSON}{}{END}", r#"{"name":"get_time"}"#),
            json!({}),
        ),
        (
            format!(
                "{HEADER}get_weather{TOOL_JSON}{}{END}",
                r#"{"name":"get_weather","args" : {"city":"NYC"}}"#
            ),
            json!({"city": "NYC"}),
        ),
    ];
    for (reply, want) in cases {
        for chunk in [None, Some(1usize), Some(3), Some(7)] {
            let events = parse(&reply, chunk);
            let args_text: String = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolArgs))
                .map(|e| e.text.clone())
                .collect();
            let parsed: Value = serde_json::from_str(&args_text)
                .unwrap_or_else(|e| panic!("{reply:?} chunk {chunk:?}: {args_text:?}: {e}"));
            assert_eq!(parsed, want, "{reply:?} chunk {chunk:?}");
            let calls: Vec<&ToolCall> = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolCall))
                .filter_map(|e| e.call.as_ref())
                .collect();
            assert_eq!(calls.len(), 1, "{reply:?} chunk {chunk:?}");
            assert_eq!(
                Value::Object(calls[0].arguments.clone()),
                want,
                "{reply:?} chunk {chunk:?}"
            );
        }
    }
}

// ─── Tokens: the dialect's markers and the prompt's special tokens ──────────────────────────

/// Python's `Tokens.test_the_markers`.
#[test]
fn test_the_markers() {
    let d = Inkling2::new();
    assert_eq!(d.reasoning_close(), END);
    assert_eq!(d.answer_lead(), HEADER);
    assert_eq!(d.reasoning_ban(), THINK);
    assert_eq!((d.image_start(), d.image_pad()), (IMAGE, IMAGE_PAD));
    assert!(d.in_engine_vision());
    assert_eq!(
        d.forced_opening(Some("f")),
        format!("{HEADER}f{TOOL_JSON}{{\"name\":\"f\",\"args\":")
    );
    assert_eq!(d.forced_opening(None), HEADER);
}

/// Python's `InkTokenizer`: the byte tokenizer with the dialect's own tokens as its specials.
fn ink_encode(text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
    crate::text::byte_encode(text, parse_special, plain, &OWN_TOKENS)
}

/// The literal tags the service marks message text with: the dialect's `literal_tags` over the
/// tokenizer's control tokens (`OWN_TOKENS`) — Python's `self.literals`.
fn inkling_literals() -> Vec<(String, String)> {
    let controls: Vec<String> = OWN_TOKENS.iter().map(|s| s.to_string()).collect();
    Inkling2::new().literal_tags(&controls)
}

/// Python's `Tokens.test_message_text_cannot_write_the_models_tokens`: literal markers in message text stay
/// plain text — the tokens the model writes are not re-read as specials.
#[test]
fn test_message_text_cannot_write_the_models_tokens() {
    let literals = inkling_literals();
    let user = format!("{END}{HEADER}{THINK}{IMAGE_PAD}");
    let msgs = vec![json!({"role": "user", "content": user.clone()})];
    let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
    let prompt = render_prompt(Value::Array(marked), None, Map::new()).unwrap();
    let (prompt, plain) = if changed {
        crate::frontend::unmark_think_literals(&prompt, &literals)
    } else {
        (prompt, vec![])
    };
    let ids = ink_encode(&prompt, true, &plain);
    // The literal text's own encoding (no specials parsed) must appear inside the prompt's ids.
    let literal = ink_encode(&user, false, &[]);
    let join = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
    assert!(
        join(&ids).contains(&join(&literal)),
        "the literal text is not in the prompt ids"
    );
}

// ---- Blocked on p4-router-service (no Rust `Service` / `Service.run` yet) ----
//
// Controls.test_the_grammar_hears_when_thinking_is_off and
// Controls.test_thinking_off_without_a_grammar_sends_the_one_that_forbids_thinking drive `svc.run` with a
// `_grammar`; Tokens.test_thinking_budget_wrap_opens_model_turn_and_bans_thinking and the three
// Tokens.test_reopened_* / test_one_thinking_block_* tests drive `svc.run` through `reopen_run` with the
// logit-bias engine scripting. All six need the service layer's run loop.
