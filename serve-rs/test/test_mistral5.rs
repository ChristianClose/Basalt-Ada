use super::*;
use crate::dialect::{dialect_for, Dialect};
use serde_json::json;

fn tool() -> Value {
    json!({"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}})
}

fn tc(id: &str, name: &str, arguments: Value) -> Value {
    json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
}

fn render(messages: Value, tools: Option<Value>, kwargs: &[(&str, Value)]) -> String {
    let kwargs: Map<String, Value> =
        kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    Mistral5Template
        .render(&messages, tools.as_ref(), &kwargs)
        .unwrap()
}

fn render_spans(
    messages: Value,
    tools: Option<Value>,
    kwargs: &[(&str, Value)],
) -> (String, Vec<(usize, usize)>, Vec<usize>) {
    let kwargs: Map<String, Value> =
        kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
    Mistral5Template
        .render_spans(&messages, tools.as_ref(), &kwargs)
        .unwrap()
}

/// The wrapped tool the tools block writes for [`tool`].
const TOOLS_JSON: &str = r#"[{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]"#;

/// Python's `test_renders_match_the_instruct_tokenizer` over the `cases` table.
#[test]
fn renders_match_the_instruct_tokenizer() {
    // two_calls
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "ok", "tool_calls": [
            tc("a", "f", json!("{}")), tc("b", "f", json!("{\"a\": 1}"))]},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "y"},
    ]);
    assert_eq!(
        render(messages, Some(json!([tool()])), &[]),
        format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{{}}[TOOL_CALLS]f[ARGS]{{\"a\": 1}}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]")
    );

    // two_sys: each system message renders its own block; the settings lead the user turn
    let messages = json!([
        {"role": "system", "content": "S1"},
        {"role": "system", "content": "S2"},
        {"role": "user", "content": "y"},
    ]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]y[/INST]"
    );

    // think_old: both replies keep their thinking
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
        {"role": "user", "content": "y"},
        {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
        {"role": "user", "content": "z"},
    ]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]"
    );

    // think_call: a null-content assistant reply with thinking and one call
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": null, "reasoning_content": "T", "tool_calls": [tc("a", "f", json!("{}"))]},
        {"role": "tool", "content": "r"},
    ]);
    assert_eq!(
        render(messages, Some(json!([tool()])), &[]),
        format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]")
    );

    // effort_max
    let messages = json!([{"role": "user", "content": "x"}]);
    assert_eq!(
        render(messages.clone(), None, &[("reasoning_effort", json!("max"))]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]x[/INST]"
    );

    // parts: text parts of one message touch
    let messages = json!([{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]ab[/INST]"
    );

    // users_join: consecutive user messages are one turn, their texts a blank line apart
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "user", "content": "y"},
        {"role": "user", "content": "z"},
    ]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x\n\ny\n\nz[/INST]"
    );

    // users_parts: an empty message adds nothing
    let messages = json!([
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "user", "content": ""},
        {"role": "user", "content": "c"},
        {"role": "user", "content": [{"type": "text", "text": "d"}]},
    ]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]ab\n\nc\n\nd[/INST]"
    );

    // users_after_results: the head leads the first user turn only
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "ok", "tool_calls": [tc("a", "f", json!("{}"))]},
        {"role": "tool", "content": "r"},
        {"role": "user", "content": "y"},
        {"role": "user", "content": "z"},
    ]);
    assert_eq!(
        render(messages, Some(json!([tool()])), &[]),
        format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]y\n\nz[/INST]")
    );

    // assistants_join: only the last piece loses its trailing spaces
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "a "},
        {"role": "assistant", "content": "b "},
        {"role": "user", "content": "y"},
    ]);
    assert_eq!(
        render(messages, None, &[]),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST]a \n\nb</s>[INST]y[/INST]"
    );

    // assistants_calls
    let messages = json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "a"},
        {"role": "assistant", "content": "b", "tool_calls": [
            tc("a", "f", json!("{}")), tc("b", "f", json!("{\"a\": 1}"))]},
        {"role": "tool", "content": "r1"},
        {"role": "tool", "content": "r2"},
    ]);
    assert_eq!(
        render(messages, Some(json!([tool()])), &[]),
        format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{{}}[TOOL_CALLS]f[ARGS]{{\"a\": 1}}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]")
    );
}

/// Python's `test_fragmented_turn_keeps_one_span_per_text_run`.
#[test]
fn fragmented_turn_keeps_one_span_per_text_run() {
    let picture = json!({"type": "image"});
    let part = |text: &str| json!({"type": "text", "text": text});
    let fragmented = json!([
        {"role": "user", "content": [part("a"), part(""), part("b"), picture, part("a"), part(""), part("b")]},
        {"role": "user", "content": ""},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": [part("a"), part(""), part("b")]},
        {"role": "assistant", "content": "d "},
        {"role": "assistant", "reasoning_content": "think", "content": "e"},
        {"role": "assistant", "content": "f  "},
    ]);
    let joined = json!([
        {"role": "user", "content": [part("ab"), picture, part("ab\n\nc")]},
        {"role": "assistant", "content": "ab\n\nd "},
        {"role": "assistant", "reasoning_content": "think", "content": "e\n\nf"},
    ]);
    assert_eq!(render_spans(fragmented, None, &[]), render_spans(joined, None, &[]));
}

/// Python's `test_thinking_of_a_joined_reply_stays_ahead_of_its_own_text`.
#[test]
fn thinking_of_a_joined_reply_stays_ahead_of_its_own_text() {
    let out = render(json!([
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
        {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
        {"role": "assistant", "content": "A3"},
    ]), None, &[]);
    assert!(out.ends_with(
        "[INST]x[/INST][THINK]T1[/THINK]A1[THINK]T2[/THINK]A2\n\nA3</s>"
    ));
}

/// Python's `test_a_picture_between_user_messages_takes_no_blank_line`.
#[test]
fn a_picture_between_user_messages_takes_no_blank_line() {
    let picture = json!({"type": "image"});
    let out = render(json!([
        {"role": "user", "content": [{"type": "text", "text": "a"}, picture]},
        {"role": "user", "content": "b"},
        {"role": "user", "content": [picture, {"type": "text", "text": "c"}]},
    ]), None, &[]);
    assert!(out.ends_with("[INST]a[IMG]b[IMG]c[/INST]"));
}

/// Python's `test_a_picture_after_all_of_a_user_turns_text_leads_the_turn`.
#[test]
fn a_picture_after_all_of_a_user_turns_text_leads_the_turn() {
    let picture = json!({"type": "image"});
    let text = |t: &str| json!({"type": "text", "text": t});
    let user = |content: Value| json!({"role": "user", "content": content});
    let cases: Vec<(Value, &str)> = vec![
        (json!([user(json!([text("a"), picture]))]), "[INST][IMG]a[/INST]"),
        (
            json!([user(json!([text("a"), text("b"), picture]))]),
            "[INST][IMG]ab[/INST]",
        ),
        (
            json!([user(json!([text("a")])), user(json!([text("b"), picture]))]),
            "[INST][IMG]a\n\nb[/INST]",
        ),
        (
            json!([user(json!([text("a")])), user(json!([picture.clone()]))]),
            "[INST][IMG]a[/INST]",
        ),
        (
            json!([user(json!([picture, text("a")]))]),
            "[INST][IMG]a[/INST]",
        ),
        (json!([user(json!([picture]))]), "[INST][IMG][/INST]"),
        (
            json!([user(json!([text("a"), picture, text("b")]))]),
            "[INST]a[IMG]b[/INST]",
        ),
        (
            json!([user(json!([text("a"), picture])), user(json!([text("b")]))]),
            "[INST]a[IMG]b[/INST]",
        ),
        (
            json!([user(json!([text("a"), picture, picture]))]),
            "[INST]a[IMG][IMG][/INST]",
        ),
        (
            json!([user(json!([picture, text("a"), picture]))]),
            "[INST][IMG]a[IMG][/INST]",
        ),
        (
            json!([
                user(json!([text("a"), picture])),
                user(json!([text("b"), picture])),
            ]),
            "[INST]a[IMG]b[IMG][/INST]",
        ),
    ];
    for (messages, want) in cases {
        let out = render(messages, None, &[]);
        assert!(out.ends_with(want), "want {want:?}, got {out:?}");
    }
    // The literal "[IMG]" inside the text stays a data span.
    let (prompt, plain, _) =
        render_spans(json!([user(json!([text("say [IMG]"), picture]))]), None, &[]);
    assert!(prompt.ends_with("[INST][IMG]say [IMG][/INST]"));
    let chars: Vec<char> = prompt.chars().collect();
    let (a, b) = *plain.last().unwrap();
    assert_eq!(chars[a..b].iter().collect::<String>(), "say [IMG]");
}

/// Python's `test_a_picture_after_the_text_of_a_tool_result_keeps_its_place`.
#[test]
fn a_picture_after_the_text_of_a_tool_result_keeps_its_place() {
    let call = json!({"role": "assistant", "content": "", "tool_calls": [tc("a", "f", json!("{}"))]});
    let result = json!({"role": "tool", "content": [
        {"type": "text", "text": "a"}, {"type": "image"}]});
    let out = render(
        json!([{"role": "user", "content": "x"}, call, result]),
        None,
        &[],
    );
    assert!(out.ends_with("[TOOL_RESULTS]a[IMG][/TOOL_RESULTS]"));
}

/// Python's `test_a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused`.
#[test]
fn a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused() {
    let picture = json!({"type": "image"});
    let call = json!({"role": "assistant", "content": "", "tool_calls": [tc("a", "f", json!("{}"))]});
    for effort in ["high", "max"] {
        let out = render(
            json!([
                {"role": "user", "content": "x"},
                call.clone(),
                {"role": "tool", "content": [
                    {"type": "text", "text": "a"}, picture, {"type": "text", "text": "b"}]},
            ]),
            None,
            &[("reasoning_effort", json!(effort))],
        );
        assert!(out.ends_with("[TOOL_RESULTS]a[IMG]b[/TOOL_RESULTS]"));
    }
    let err = Mistral5Template
        .render(
            &json!([{"role": "user", "content": "x"},
                    {"role": "assistant", "content": [picture]}]),
            None,
            &Map::new(),
        )
        .unwrap_err();
    assert_eq!(err.message, "an assistant message cannot hold an image");
}

/// Python's `test_a_json_response_format_puts_its_schema_in_the_settings`.
#[test]
fn a_json_response_format_puts_its_schema_in_the_settings() {
    let dialect = Mistral5::new();
    let schema = json!({
        "type": "object",
        "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}},
        "required": ["z", "a"],
        "additionalProperties": false,
    });
    // The schema as the request wrote it, non-ASCII text kept.
    let text = r#"{"type": "object", "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}}, "required": ["z", "a"], "additionalProperties": false}"#;
    let any_json = r#"{"anyOf": [{"type": "object"}, {"type": "array"}]}"#;
    let named = json!({"type": "json_schema", "json_schema": {"name": "w", "schema": schema}});
    let strict = json!({"type": "json_schema", "json_schema": {
        "name": "w", "description": "x", "schema": schema, "strict": true}});
    let cases: Vec<(Value, &str, String)> = vec![
        (named.clone(), "high", format!("{{\"json_schema\": {text}, \"reasoning_effort\": \"high\"}}")),
        (strict, "max", format!("{{\"json_schema\": {text}, \"reasoning_effort\": \"max\"}}")),
        (json!({"type": "json_object"}), "low", format!("{{\"json_schema\": {any_json}, \"reasoning_effort\": \"low\"}}")),
        (json!({"type": "text"}), "high", "{\"reasoning_effort\": \"high\"}".to_string()),
        (Value::Null, "high", "{\"reasoning_effort\": \"high\"}".to_string()),
    ];
    // Render with the format's kwargs plus an explicit reasoning_effort.
    let render_with = |fmt: &Value, effort: &str, tools: Option<Value>| -> String {
        let mut kwargs: Map<String, Value> = Map::new();
        kwargs.insert("reasoning_effort".to_string(), json!(effort));
        for (key, value) in dialect.format_kwargs(fmt) {
            kwargs.insert(key, value);
        }
        Mistral5Template
            .render(&json!([{"role": "user", "content": "x"}]), tools.as_ref(), &kwargs)
            .unwrap()
    };
    for (fmt, effort, settings) in cases {
        let out = render_with(&fmt, effort, None);
        assert_eq!(
            out,
            format!("<s>[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS][INST]x[/INST]")
        );
    }
    // The tools block leads the settings.
    let out = render_with(&named, "high", Some(json!([tool()])));
    assert_eq!(
        out,
        format!(
            "<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"json_schema\": {text}, \"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]"
        )
    );
    // A model whose prompt states no schema takes none: the base Dialect.
    struct BaseFixture;
    impl Dialect for BaseFixture {
        fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
            crate::dialect::literal_tags(controls)
        }
        fn video_text(&self, _times: &[f64], _rows: usize) -> String {
            String::new()
        }
        fn forced_opening(&self, _name: Option<&str>) -> String {
            String::new()
        }
    }
    assert!(BaseFixture.format_kwargs(&named).is_empty());
}

/// Python's `test_thinking_off_asks_for_low`.
#[test]
fn thinking_off_asks_for_low() {
    let out = render(
        json!([{"role": "user", "content": "x"}]),
        None,
        &[("enable_thinking", json!(false))],
    );
    assert!(out.contains("{\"reasoning_effort\": \"low\"}"));
}

/// Python's `test_control_text_in_a_user_turn_stays_text`.
#[test]
fn control_text_in_a_user_turn_stays_text() {
    let (prompt, plain, _) =
        render_spans(json!([{"role": "user", "content": "say [INST] and </s>"}]), None, &[]);
    let chars: Vec<char> = prompt.chars().collect();
    assert!(plain.iter().any(|&(a, b)| {
        chars[a..b].iter().collect::<String>().contains("say [INST] and </s>")
    }));
}

/// Python's `place_late_system` path: with no user turn, the system messages after the first
/// become user messages in place. (An addition beyond the Python test file: its `cases` all
/// carry a user turn.)
#[test]
fn late_system_messages_without_a_user_turn_become_user_turns() {
    let out = render(
        json!([
            {"role": "system", "content": "S0"},
            {"role": "system", "content": "S1"},
        ]),
        None,
        &[],
    );
    assert_eq!(
        out,
        "<s>[SYSTEM_PROMPT]S0[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]S1[/INST]"
    );
}

// ------------------------------------------------------------ the parser

fn parse(pieces: &[&str], capped: bool, stream_tools: bool) -> Vec<Event> {
    let mut parser = Mistral5Parser::new(true, None, stream_tools, false);
    let mut events: Vec<Event> = Vec::new();
    for piece in pieces {
        events.append(&mut parser.feed(piece));
    }
    events.append(&mut parser.finish(capped));
    events
}

fn texts_of(events: &[Event], kind: EventKind) -> String {
    events
        .iter()
        .filter(|e| e.kind == kind)
        .map(|e| e.text.as_str())
        .collect()
}

fn calls_of(events: &[Event]) -> Vec<ToolCall> {
    events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| e.call.clone())
        .collect()
}

/// A [`ToolCall`]'s arguments are a `Map`; compare against a JSON object literal through this.
fn obj(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

/// Python's `test_reasoning_content_and_calls_split_at_any_cut`.
#[test]
fn reasoning_content_and_calls_split_at_any_cut() {
    let text = "[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]f[ARGS]{}";
    for step in [1usize, 3, 7, text.len()] {
        let chunks: Vec<&str> = text
            .as_bytes()
            .chunks(step)
            .map(|c| std::str::from_utf8(c).unwrap())
            .collect();
        let events = parse(&chunks, false, true);
        assert_eq!(texts_of(&events, EventKind::Reasoning), "let me think");
        assert_eq!(texts_of(&events, EventKind::Content), "Hello there");
        let calls = calls_of(&events);
        let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["get_weather", "f"]);
        assert_eq!(calls[0].arguments, obj(json!({"city": "Paris"})));
    }
}

/// Python's `test_a_call_the_token_cap_cuts_is_dropped_not_text`.
#[test]
fn a_call_the_token_cap_cuts_is_dropped_not_text() {
    let head = "[THINK]t[/THINK]Looking.";
    let call = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}";
    let ends = [
        CALL.len(),
        call.find("ather").unwrap(),
        call.find('{').unwrap(),
        call.find("Paris").unwrap() + 2,
        call.len() - 1,
    ];
    for end in ends {
        for step in [1usize, 7, head.len() + end] {
            for stream in [true, false] {
                let text = format!("{}{}", head, &call[..end]);
                let chunks: Vec<&str> = text
                    .as_bytes()
                    .chunks(step)
                    .map(|c| std::str::from_utf8(c).unwrap())
                    .collect();
                let events = parse(&chunks, true, stream);
                assert_eq!(texts_of(&events, EventKind::Content), "Looking.");
                assert!(
                    !events
                        .iter()
                        .any(|e| matches!(e.kind, EventKind::ToolCall | EventKind::ToolArgs | EventKind::ToolStart)),
                    "end={end} step={step} stream={stream}"
                );
            }
        }
    }
    // a call that is whole at the cap is a call, and the calls before a cut one are kept
    let whole = parse(&[head, call], true, true);
    let calls = calls_of(&whole);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, obj(json!({"city": "Paris"})));

    let two = parse(
        &[head, call, "[TOOL_CALLS]f[ARGS]{\"a\": "],
        true,
        true,
    );
    let kinds: Vec<EventKind> = two
        .iter()
        .filter(|e| matches!(e.kind, EventKind::ToolCall | EventKind::ToolArgs | EventKind::ToolStart))
        .map(|e| e.kind)
        .collect();
    assert_eq!(
        kinds,
        [EventKind::ToolStart, EventKind::ToolArgs, EventKind::ToolCall]
    );
    let two_calls = calls_of(&two);
    let names: Vec<&str> = two_calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["get_weather"]);
    assert_eq!(texts_of(&two, EventKind::Content), "Looking.");

    // at a stop the arguments that do not parse are still the model's own text
    let stopped = parse(&[head, &call[..call.len() - 3]], false, true);
    assert_eq!(
        texts_of(&stopped, EventKind::Content),
        "Looking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pari"
    );
}

/// The Detokenizer's marks stand for the two control IDs: a marked reply parses to the same
/// events as the literal one, and the emitted text carries the literal tags. (An addition
/// beyond the Python test file, which only exercises the unmarked mode.)
#[test]
fn marked_controls_parse_to_the_same_events() {
    let mark_call = CALL_MARK;
    let mark_args = ARGS_MARK;
    let text = format!(
        "[THINK]let me think[/THINK]\n\nHello there{mark_call}get_weather{mark_args}{{\"city\": \"Paris\"}}{mark_call}f{mark_args}{{}}"
    );
    for step in [1usize, 3, 7, text.chars().count()] {
        let chunks: Vec<String> = text
            .chars()
            .collect::<Vec<_>>()[..]
            .chunks(step)
            .map(|c| c.iter().collect())
            .collect();
        let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
        let marked_events = {
            let mut parser = Mistral5Parser::new(true, None, true, true);
            let mut events: Vec<Event> = Vec::new();
            for chunk in &refs {
                events.append(&mut parser.feed(chunk));
            }
            events.append(&mut parser.finish(false));
            events
        };
        let literal = {
            let plain = "[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]f[ARGS]{}";
            parse(&plain.as_bytes().chunks(step).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>(), false, true)
        };
        assert_eq!(
            marked_events
                .iter()
                .map(|e| (e.kind, e.text.clone()))
                .collect::<Vec<_>>(),
            literal
                .iter()
                .map(|e| (e.kind, e.text.clone()))
                .collect::<Vec<_>>(),
            "step={step}"
        );
    }
}

/// Python's `test_dialect_is_registered`.
#[test]
fn dialect_is_registered() {
    let dialect = dialect_for(Some("mistral5"), None, None).unwrap();
    assert_eq!(dialect.name(), "mistral5");
    assert_eq!(dialect.marked_controls(), [CALL, ARGS]);
    assert!(dialect.capped_finish());
    assert!(dialect.late_system());
    assert!(dialect.none_effort());
    assert!(dialect.in_engine_vision());
    assert_eq!(dialect.image_pad(), "[IMG]");
    assert_eq!(dialect.image_start(), "");
    assert_eq!(dialect.stop_texts(), [EOS]);
    assert_eq!(dialect.reasoning_close(), "[/THINK]");
    assert_eq!(dialect.reasoning_ban(), "[THINK]");
    assert_eq!(dialect.call_newlines(), 0);
    assert_eq!(
        dialect.forced_opening(Some("f")),
        "[TOOL_CALLS]f[ARGS]"
    );
    assert_eq!(dialect.forced_opening(None), "[TOOL_CALLS]");
    assert_eq!(
        dialect.control_mark(CALL),
        CALL_MARK.to_string()
    );
    assert_eq!(dialect.control_mark(ARGS), ARGS_MARK.to_string());
}

/// The effort mapping the settings take: minimal/low → low, medium/high → high, xhigh/max →
/// max; an int (Python's `isinstance(level, int)` admits a bool) is refused.
#[test]
fn effort_level_maps_the_frontend_levels() {
    let d = Mistral5::new();
    assert_eq!(d.effort_level(&json!("minimal")).unwrap(), json!("low"));
    assert_eq!(d.effort_level(&json!("low")).unwrap(), json!("low"));
    assert_eq!(d.effort_level(&json!("medium")).unwrap(), json!("high"));
    assert_eq!(d.effort_level(&json!("high")).unwrap(), json!("high"));
    assert_eq!(d.effort_level(&json!("xhigh")).unwrap(), json!("max"));
    assert_eq!(d.effort_level(&json!("max")).unwrap(), json!("max"));
    // An unknown level passes through, as Python's `.get(level, level)` does.
    assert_eq!(d.effort_level(&json!("none")).unwrap(), json!("none"));
    assert!(d.effort_level(&json!(5)).is_err());
    assert!(d.effort_level(&json!(true)).is_err());
    assert!(d
        .effort_level(&json!(5))
        .unwrap_err()
        .contains("use none, low, medium, high or max"));
}

/// Non-finite tool arguments fail the parse and stay the model's own text, as Python's
/// `_finite_number` raises through `json.loads`.
#[test]
fn non_finite_arguments_stay_text() {
    for raw in ["NaN", "Infinity", "-Infinity", "1e400"] {
        let text = format!("[TOOL_CALLS]f[ARGS]{{\"a\": {raw}}}");
        let events = parse(&[&text], false, true);
        let calls = calls_of(&events);
        assert!(calls.is_empty(), "{raw} parsed as a call");
        assert_eq!(
            texts_of(&events, EventKind::Content),
            format!("[TOOL_CALLS]f[ARGS]{{\"a\": {raw}}}"),
            "{raw}"
        );
    }
    // A finite float parses as a call.
    let events = parse(&["[TOOL_CALLS]f[ARGS]{\"a\": 1.5}"], false, true);
    assert_eq!(calls_of(&events)[0].arguments, obj(json!({"a": 1.5})));
}

/// A call header inside another call's arguments leaves the whole span as text, whether it
/// hides inside a JSON string (the span parses, the embedded header refuses it) or a missing
/// quote lets it form accidental fragments. The embedded-header check reads the Detokenizer's
/// marks, so these run in marked mode — the production path (Python's unmarked mode carries
/// literal tags the mark pattern never matches).
#[test]
fn an_embedded_call_header_is_text_not_two_calls() {
    let mark_call = CALL_MARK.to_string();
    let mark_args = ARGS_MARK.to_string();

    // The inner header hides inside a JSON string: the arguments parse, but the embedded
    // header refuses the call — the whole span stays the model's own text (emitted unmarked).
    let text = format!(
        "{mark_call}f{mark_args}{{\"code\": \"{mark_call}g{mark_args}{{}}\"}}"
    );
    let mut parser = Mistral5Parser::new(true, None, true, true);
    let mut events: Vec<Event> = Vec::new();
    events.append(&mut parser.feed(&text));
    events.append(&mut parser.finish(false));
    assert!(calls_of(&events).is_empty());
    assert_eq!(
        texts_of(&events, EventKind::Content),
        "[TOOL_CALLS]f[ARGS]{\"code\": \"[TOOL_CALLS]g[ARGS]{}\"}"
    );

    // A missing quote lets a second header form accidental fragments: each fragment's
    // arguments fail to parse, and both stay text (the first loses its trailing space to the
    // arguments' `strip`).
    let text = format!("{mark_call}f{mark_args}{{\"code\": {mark_call}g{mark_args}1}}");
    let mut parser = Mistral5Parser::new(true, None, true, true);
    let mut events: Vec<Event> = Vec::new();
    events.append(&mut parser.feed(&text));
    events.append(&mut parser.finish(false));
    assert!(calls_of(&events).is_empty());
    assert_eq!(
        texts_of(&events, EventKind::Content),
        "[TOOL_CALLS]f[ARGS]{\"code\":[TOOL_CALLS]g[ARGS]1}"
    );
}

// ------------------------------------------------------------ the literal markers

/// Feed `text` in fixed-size character chunks, as Python's `parse(text, chunk)` does.
fn parse_chunked(text: &str, chunk: usize, stream_tools: bool) -> Vec<Event> {
    let chars: Vec<char> = text.chars().collect();
    let pieces: Vec<String> = chars.chunks(chunk).map(|c| c.iter().collect()).collect();
    let refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
    parse(&refs, false, stream_tools)
}

/// Python's `QUOTING`: a body that quotes both control tags, a Windows path and an escaped
/// quote — every one of them data inside the arguments' JSON string.
fn quoting() -> String {
    r##"CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\x" and a \" quote then [TOOL_CALLS]"##
        .to_string()
}

/// Python's `test_markers_quoted_in_a_string_stay_in_the_arguments`.
#[test]
fn markers_quoted_in_a_string_stay_in_the_arguments() {
    let body = quoting();
    let args = json!({"body": body, "to": "x"});
    let text = format!(
        "{CALL}send_message{ARGS}{}",
        py_json_dumps(&args, false)
    );
    for chunk in [1usize, 2, 3, 5, 7, 11, 10000] {
        let events = parse_chunked(&text, chunk, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1, "chunk={chunk}");
        assert_eq!(calls[0].name, "send_message", "chunk={chunk}");
        assert_eq!(calls[0].arguments, obj(args.clone()), "chunk={chunk}");
        let kinds: Vec<EventKind> = events
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolStart | EventKind::Content))
            .map(|e| e.kind)
            .collect();
        assert_eq!(kinds, vec![EventKind::ToolStart], "chunk={chunk}");
        let streamed: String = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolArgs)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(parse_json_args(&streamed), Some(args.clone()), "chunk={chunk}");
    }
}

/// Python's `test_a_marker_split_across_chunks_inside_a_string`.
#[test]
fn a_marker_split_across_chunks_inside_a_string() {
    let first = format!("{CALL}f{ARGS}{{\"a\": \"x[TOOL_C");
    let second = "ALLS]y\"}".to_string();
    let events = parse(&[first.as_str(), second.as_str()], false, true);
    let calls = calls_of(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "f");
    assert_eq!(calls[0].arguments, obj(json!({"a": "x[TOOL_CALLS]y"})));
}

/// Python's `test_an_escaped_quote_does_not_end_the_string`.
#[test]
fn an_escaped_quote_does_not_end_the_string() {
    let value = "say \"[TOOL_CALLS]g[ARGS]{}\" now";
    let args = json!({"a": value});
    let text = format!("{CALL}f{ARGS}{}", py_json_dumps(&args, false));
    for chunk in [1usize, 4, 10000] {
        let events = parse_chunked(&text, chunk, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1, "chunk={chunk}");
        assert_eq!(calls[0].arguments, obj(args.clone()), "chunk={chunk}");
    }
}

/// Python's `test_a_second_call_after_the_first_closed_still_starts`.
#[test]
fn a_second_call_after_the_first_closed_still_starts() {
    let first_args = json!({"body": quoting()});
    let second_args = json!({"k": 1});
    let text = format!(
        "{CALL}send_message{ARGS}{}{CALL}g{ARGS}{}",
        py_json_dumps(&first_args, false),
        py_json_dumps(&second_args, false)
    );
    for chunk in [1usize, 6, 10000] {
        let events = parse_chunked(&text, chunk, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 2, "chunk={chunk}");
        assert_eq!(calls[0].name, "send_message", "chunk={chunk}");
        assert_eq!(calls[0].arguments, obj(first_args.clone()), "chunk={chunk}");
        assert_eq!(calls[1].name, "g", "chunk={chunk}");
        assert_eq!(calls[1].arguments, obj(second_args.clone()), "chunk={chunk}");
    }
}

/// Python's `test_a_call_cut_off_inside_a_string_ends_as_text`.
#[test]
fn a_call_cut_off_inside_a_string_ends_as_text() {
    let text = format!("{CALL}f{ARGS}{{\"a\": \"unfinished [TOOL_CALLS]");
    let events = parse_chunked(&text, 5, true);
    assert!(calls_of(&events).is_empty());
    assert_eq!(texts_of(&events, EventKind::Content), text);
}

/// Python's `test_a_marker_outside_a_string_still_separates_calls`.
#[test]
fn a_marker_outside_a_string_still_separates_calls() {
    let text: String = [CALL, "f", ARGS, "{\"a\": 1", CALL, "g", ARGS, "{}"].concat();
    let events = parse_chunked(&text, 3, true);
    let calls = calls_of(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "g");
    assert_eq!(calls[0].arguments, obj(json!({})));
    let content = texts_of(&events, EventKind::Content);
    let first: String = [CALL, "f", ARGS, "{\"a\": 1"].concat();
    assert!(content.contains(&first), "content={content:?}");
}

/// Python's `test_plain_calls_are_unchanged`.
#[test]
fn plain_calls_are_unchanged() {
    let text = format!("hello {CALL}f{ARGS}{{\"a\": \"b\"}}");
    let events = parse_chunked(&text, 2, true);
    let calls = calls_of(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, obj(json!({"a": "b"})));
    assert_eq!(texts_of(&events, EventKind::Content), "hello ");
}
