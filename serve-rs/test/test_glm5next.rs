use super::*;
use crate::dialect::dialect_for;
use serde_json::json;

/// The release's own chat template (serve/tests/fixtures/glm5next_chat_template.jinja).
const TEMPLATE: &str = include_str!("../../serve/tests/fixtures/glm5next_chat_template.jinja");

/// The weather tool, as a dialect's parser takes it: the function, not its wrapper.
fn tools() -> Vec<Value> {
    vec![json!({
        "name": "get_weather",
        "description": "The weather of a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "hours": {"type": "number"},
                "alerts": {"type": "boolean"},
                "where": {"type": "object"},
            },
            "required": ["city"],
        },
    })]
}

fn messages() -> Value {
    json!([{"role": "user", "content": "Weather in Paris?"}])
}

/// One call exactly as the release's template writes it: the name, then each parameter between
/// its own pair.
fn call(name: &str, args: &[(&str, &str)]) -> String {
    let mut text = String::from(CALL);
    text.push_str(name);
    for (key, value) in args {
        text.push_str(KEY);
        text.push_str(key);
        text.push_str(KEY_END);
        text.push_str(VALUE);
        text.push_str(value);
        text.push_str(VALUE_END);
    }
    text.push_str(CALL_END);
    text
}

/// `(reasoning, answer, calls, streamed arguments)` from feeding `text` to the parser in pieces
/// cut at `cuts` (Python's `parse`).
fn parse(
    text: &str,
    thinking: bool,
    tools: Option<&[Value]>,
    cuts: &[usize],
) -> (String, String, Vec<ToolCall>, String) {
    let mut parser = GlmParser::new(thinking, tools, true);
    let mut events: Vec<Event> = Vec::new();
    let mut last = 0;
    let mut cuts: Vec<usize> = cuts.iter().copied().filter(|c| *c > 0 && *c < text.len()).collect();
    cuts.sort_unstable();
    cuts.dedup();
    for at in cuts {
        events.extend(parser.feed(&text[last..at]));
        last = at;
    }
    events.extend(parser.feed(&text[last..]));
    events.extend(parser.finish());
    let join = |kind: EventKind| -> String {
        events
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.text.as_str())
            .collect()
    };
    let calls: Vec<ToolCall> = events
        .iter()
        .filter(|e| e.kind == EventKind::ToolCall)
        .filter_map(|e| e.call.clone())
        .collect();
    (
        join(EventKind::Reasoning),
        join(EventKind::Content),
        calls,
        join(EventKind::ToolArgs),
    )
}

fn parse_default(text: &str) -> (String, String, Vec<ToolCall>, String) {
    let tools = tools();
    parse(text, true, Some(&tools), &[])
}

/// Every cut of `1..text.len()` (Python's `range(1, len(text))`).
fn all_cuts(text: &str) -> Vec<usize> {
    (1..text.len()).collect()
}

fn render(
    msgs: &Value,
    tools: Option<&Value>,
    add_generation_prompt: bool,
    kwargs: Value,
) -> String {
    let kwargs = kwargs.as_object().cloned().unwrap_or_default();
    let template = Glm5Next::new().template(TEMPLATE).expect("the template compiles");
    template
        .render(msgs, tools, add_generation_prompt, &kwargs)
        .expect("the template renders")
}

fn json_of(text: &str) -> Value {
    serde_json::from_str(text).expect("the streamed arguments are JSON")
}

// -- test_glm5next_dialect.py::Registry ------------------------------------------------

#[test]
fn both_architecture_names_of_the_pack_select_it() {
    // the pack's meta.arch is `glm5next`, its gguf_kv general.architecture `glm5-next`
    for arch in ["glm5-next", "glm5next"] {
        let dialect = dialect_for(Some(arch), None, None).expect("a dialect");
        assert_eq!(dialect.name(), "glm5next");
    }
    assert_ne!(
        dialect_for(Some("glm5-next"), None, None).unwrap().name(),
        "qwen",
        "it is not the Qwen dialect"
    );
}

#[test]
fn the_stops_and_the_thinking_close_are_the_packs_own() {
    let dialect = Glm5Next::new();
    assert_eq!(
        dialect.stop_texts(),
        &["<|endoftext|>", "<|user|>", "<|observation|>"]
    );
    assert_eq!(dialect.reasoning_close(), THINK_END);
    assert_eq!((dialect.image_pad(), dialect.video_pad()), ("<|image|>", "<|video|>"));
}

// -- test_glm5next_dialect.py::Parser ---------------------------------------------------

#[test]
fn reasoning_answer_and_one_call_with_typed_arguments() {
    let text = format!(
        "{THINK}Two days ahead.{THINK_END}Rain likely in Paris.{}",
        call(
            "get_weather",
            &[
                ("city", "Paris"),
                ("days", "3"),
                ("hours", "2.5"),
                ("alerts", "true"),
                ("where", "{\"lat\": 48.86}"),
            ]
        )
    );
    let (reasoning, answer, calls, streamed) = parse_default(&text);
    assert_eq!((reasoning.as_str(), answer.as_str()), ("Two days ahead.", "Rain likely in Paris."));
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    // a string argument stays as written, the rest follows its schema's type
    assert_eq!(
        calls[0].arguments,
        json!({"city": "Paris", "days": 3, "hours": 2.5, "alerts": true, "where": {"lat": 48.86}})
            .as_object()
            .unwrap()
            .clone()
    );
    // the pieces join into the arguments
    assert_eq!(json_of(&streamed), Value::Object(calls[0].arguments.clone()));
}

#[test]
fn two_calls_of_one_turn_end_the_answer() {
    let text = format!(
        "{THINK}two cities{THINK_END}Checking both.{}\n{}",
        call("get_weather", &[("city", "Paris")]),
        call("get_weather", &[("city", "Nice"), ("days", "2")])
    );
    let (_, answer, calls, _) = parse_default(&text);
    assert_eq!(answer, "Checking both.");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}).as_object().unwrap().clone());
    assert_eq!(
        calls[1].arguments,
        json!({"city": "Nice", "days": 2}).as_object().unwrap().clone()
    );
}

#[test]
fn string_or_object_parameter_keeps_its_type() {
    let tools = [json!({
        "name": "send",
        "parameters": {"type": "object", "properties": {
            "message": {"anyOf": [{"type": "string"},
                                  {"type": "object", "properties": {"type": {"const": "stop"}}}]}
        }}
    })];
    let cases = [
        ("a\n\nb", json!("a\n\nb")),
        ("42", json!("42")),
        ("true", json!("true")),
        ("{\"type\": \"stop\"}", json!({"type": "stop"})),
    ];
    for (raw, want) in cases {
        let text = call("send", &[("message", raw)]);
        for cuts in [vec![], all_cuts(&text)] {
            let (_, _, calls, streamed) =
                parse(&text, false, Some(&tools), &cuts);
            assert_eq!(calls[0].arguments, json!({"message": &want}).as_object().unwrap().clone());
            assert_eq!(json_of(&streamed), json!({"message": &want}));
        }
    }
}

#[test]
fn nullable_string_and_string_enum_parameters_stay_text() {
    let tools = [json!({
        "name": "lookup",
        "parameters": {"type": "object", "properties": {
            "ticket_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "note": {"oneOf": [{"type": "string"}, {"type": "null"}]},
            "version": {"type": ["string", "null"]},
            "code": {"enum": ["1", "2", "true", "null"]},
        }}
    })];
    let cases = [
        (
            vec![("ticket_id", "12345"), ("note", "true"), ("version", "1.0"), ("code", "true")],
            json!({"ticket_id": "12345", "note": "true", "version": "1.0", "code": "true"}),
        ),
        (
            vec![("ticket_id", "null"), ("note", "null"), ("version", "null"), ("code", "null")],
            json!({"ticket_id": null, "note": null, "version": null, "code": "null"}),
        ),
    ];
    for (raw_args, want) in cases {
        let text = call("lookup", &raw_args);
        for cuts in [vec![], all_cuts(&text)] {
            let (_, _, calls, streamed) = parse(&text, false, Some(&tools), &cuts);
            assert_eq!(calls[0].arguments, want.as_object().unwrap().clone());
            assert_eq!(json_of(&streamed), want);
        }
    }
}

#[test]
fn boolean_schema_parameter_parses_cleanly() {
    let tools = [
        json!({"name": "empty", "parameters": {"type": "object", "properties": {"raw": {}}}}),
        json!({"name": "disabled", "parameters": {"type": "object", "properties": {"raw": false}}}),
        json!({"name": "direct", "parameters": {"type": "object", "properties": {"raw": true}}}),
        json!({"name": "via_ref", "parameters": {
            "type": "object", "properties": {},
            "oneOf": [{"type": "object", "properties": {"flag": {"$ref": "#/$defs/a~1b"}}}],
            "$defs": {"a/b": true}}}),
    ];
    let cases = [
        ("empty", "raw", "42"),
        ("disabled", "raw", "42"),
        ("direct", "raw", "hello"),
        ("via_ref", "flag", "42"),
    ];
    for (fn_name, key, val) in cases {
        let text = call(fn_name, &[(key, val)]);
        for cuts in [vec![], all_cuts(&text)] {
            let (_, _, calls, streamed) = parse(&text, false, Some(&tools), &cuts);
            assert_eq!(calls[0].arguments, json!({key: val}).as_object().unwrap().clone());
            assert_eq!(json_of(&streamed), json!({key: val}));
        }
    }
}

#[test]
fn a_call_that_takes_no_arguments_is_still_a_call() {
    let text = format!("{THINK}just do it{THINK_END}{}", call("ping", &[]));
    let (_, _, calls, streamed) = parse_default(&text);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "ping");
    assert!(calls[0].arguments.is_empty());
    assert_eq!(json_of(&streamed), json!({}));
}

#[test]
fn every_split_of_one_reply_parses_the_same_way() {
    // a marker split across two pieces is never read as the answer, however it is cut
    let text = format!(
        "{THINK}hmm{THINK_END}\nAnswer.\n{}\n{}",
        call("get_weather", &[("city", "Paris")]),
        call("get_weather", &[("city", "Nice"), ("days", "2")])
    );
    let flat = |(reasoning, answer, calls, streamed): (String, String, Vec<ToolCall>, String)| {
        (
            reasoning,
            answer,
            calls.into_iter().map(|c| (c.name, c.arguments)).collect::<Vec<_>>(),
            streamed,
        )
    };
    let once = flat(parse_default(&text));
    // deterministic pseudo-random cuts (Python's random.Random(7))
    let mut state = 7u64;
    let mut next = move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    for _ in 0..60 {
        let count = 1 + next() % 12.min(text.len().saturating_sub(1).max(1));
        let mut pairs: Vec<(usize, usize)> = (1..text.len()).map(|i| (i, next())).collect();
        pairs.sort_by_key(|(_, r)| *r);
        pairs.truncate(count);
        let mut cuts: Vec<usize> = pairs.into_iter().map(|(i, _)| i).collect();
        cuts.sort_unstable();
        let got = flat(parse(&text, true, Some(&tools()), &cuts));
        assert_eq!(got, once, "the same reply cut at {cuts:?}");
    }
    let got = flat(parse(&text, true, Some(&tools()), &all_cuts(&text)));
    assert_eq!(got, once, "piece by piece");
}

#[test]
fn the_think_block_the_prompt_opened_is_not_answered_as_text() {
    let text = format!("{THINK}thought{THINK_END}answer");
    let (reasoning, answer, _, _) = parse_default(&text);
    assert_eq!((reasoning.as_str(), answer.as_str()), ("thought", "answer"));
}

#[test]
fn a_think_block_the_model_opens_late_is_still_reading() {
    let text = "Straight answer.<think>afterthought</think>";
    let (reasoning, answer, _, _) = parse(text, false, None, &[]);
    assert_eq!((reasoning.as_str(), answer.as_str()), ("afterthought", "Straight answer."));
}

#[test]
fn thinking_off_treats_a_late_block_as_reasoning() {
    let text = format!("{THINK}despite the switch{THINK_END}answer");
    let (reasoning, answer, _, _) = parse(&text, false, None, &[]);
    assert_eq!((reasoning.as_str(), answer.as_str()), ("despite the switch", "answer"));
}

#[test]
fn reasoning_that_never_closed_is_reasoning() {
    let text = format!("{THINK}thinking and thinking");
    let (reasoning, answer, calls, _) = parse_default(&text);
    assert_eq!(reasoning, "thinking and thinking");
    assert_eq!(answer, "");
    assert!(calls.is_empty());
}

#[test]
fn a_call_cut_off_mid_way_is_not_reported() {
    let text = format!(
        "{}\n{CALL}get_weather{KEY}city{KEY_END}{VALUE}2",
        call("get_weather", &[("city", "Paris")])
    );
    let (_, _, calls, streamed) = parse(&text, false, None, &[]);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}).as_object().unwrap().clone());
    assert_eq!(json_of(&streamed), json!({"city": "Paris"}));
}

#[test]
fn a_call_cut_off_mid_markup_does_not_leak_raw_tags() {
    let cases = [
        format!("{CALL}get_wea"),
        format!("{CALL}get_weather{KEY}city"),
        format!("{CALL}get_weather{KEY}city{KEY_END}{VALUE}Paris</arg_val"),
        format!("{CALL}get_weather{KEY}city{KEY_END}{VALUE}Paris{VALUE_END}{KEY}days"),
    ];
    for text in cases {
        let (_, answer, calls, _) = parse(&text, false, None, &[]);
        assert_eq!((answer.as_str(), calls.len()), ("", 0), "leaked raw tags for {text:?}");
    }
}

#[test]
fn a_call_cut_off_after_an_argument_closes_streamed_json() {
    let text = format!(
        "{CALL}get_weather{KEY}city{KEY_END}{VALUE}Paris{VALUE_END}{KEY}days"
    );
    let (_, _, calls, streamed) = parse(&text, false, None, &[]);
    assert!(calls.is_empty());
    assert_eq!(json_of(&streamed), json!({"city": "Paris"}));
    // with streaming off, finish() closes nothing and reports nothing
    let mut parser = GlmParser::new(false, None, false);
    parser.feed(&text);
    assert!(parser.finish().is_empty());
    assert!(parser.finish().is_empty());
}

#[test]
fn a_nearer_miss_of_a_marker_stays_answer_text() {
    let text = format!("Answer: {} is not how the format opens one.", KEY.replacen('>', " >", 1));
    let (reasoning, answer, calls, _) = parse(&text, false, None, &[]);
    assert_eq!(answer, text);
    assert!(calls.is_empty());
    assert!(reasoning.is_empty());
}

#[test]
fn the_forced_opening_of_a_tool_choice_is_read_back_as_a_call() {
    let dialect = Glm5Next::new();
    let text = format!(
        "{}city{KEY_END}{VALUE}Paris{VALUE_END}{CALL_END}",
        dialect.forced_opening(Some("get_weather"))
    );
    let (_, _, calls, _) = parse(&text, false, None, &[]);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].name, "get_weather");
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}).as_object().unwrap().clone());
}

#[test]
fn the_forced_opening_is_the_templates_own_tight_form() {
    assert_eq!(Glm5Next::new().forced_opening(Some("get_weather")), "<tool_call>get_weather<arg_key>");
    assert_eq!(Glm5Next::new().forced_opening(None), "<tool_call>");
}

// -- test_glm5next_dialect.py::Template ------------------------------------------------

#[test]
fn the_generation_prompt_opens_the_think_block_the_server_closes() {
    let prompt = render(&messages(), None, true, json!({}));
    assert!(prompt.ends_with(THINK), "the prompt ends with the think opener");
}

#[test]
fn a_turn_is_its_role_token_and_text() {
    let msgs = json!([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": format!("{THINK}thinking{THINK_END}hello")}
    ]);
    let prompt = render(&msgs, None, false, json!({}));
    assert!(prompt.contains("<|system|>Be brief."));
    assert!(prompt.contains("<|user|>hi"));
    assert!(prompt.contains("<|assistant|>"));
    assert!(prompt.contains(&format!("{THINK}thinking{THINK_END}hello")));
}

#[test]
fn a_tool_result_comes_back_between_the_response_tokens() {
    let msgs = json!([
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    ]);
    let prompt = render(&msgs, None, false, json!({}));
    assert!(prompt.contains(&format!("{RESPONSE}sunny{RESPONSE_END}")));
    assert!(prompt.contains("<|observation|>"));
}

#[test]
fn the_effort_line_writes_the_level_the_template_knows() {
    // the template accepts only `low` and `high`; anything else is its own `max`
    assert!(render(&messages(), None, true, json!({"reasoning_effort": "low"}))
        .contains("Reasoning Effort: Low"));
    assert!(render(&messages(), None, true, json!({"reasoning_effort": "high"}))
        .contains("Reasoning Effort: High"));
    assert!(render(&messages(), None, true, json!({"reasoning_effort": "medium"}))
        .contains("Reasoning Effort: Max"));
}

#[test]
fn the_tool_instruction_spells_the_grammar_the_parser_reads() {
    let spelled = format!(
        "{CALL}{{function-name}}{KEY}{{arg-key-1}}{KEY_END}{VALUE}{{arg-value-1}}{VALUE_END}\
             {KEY}{{arg-key-2}}{KEY_END}{VALUE}{{arg-value-2}}{VALUE_END}...{CALL_END}"
    );
    let tool_list = json!(tools());
    let prompt = render(&messages(), Some(&tool_list), true, json!({}));
    assert!(prompt.contains(&spelled), "the template spells the call grammar");
}

#[test]
fn an_assistant_call_is_written_back_the_way_the_model_writes_it() {
    let msgs = json!([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "sure", "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
    ]);
    let tool_list = json!(tools());
    let prompt = render(&msgs, Some(&tool_list), false, json!({}));
    assert!(prompt.contains(&call("get_weather", &[("city", "Paris"), ("days", "3")])));
}

#[test]
fn clear_thinking_keeps_only_the_last_turns_thinking() {
    let msgs = json!([
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": format!("{THINK}first thought{THINK_END}a1")},
        {"role": "user", "content": "two"}
    ]);
    let kept = render(&msgs, None, true, json!({"clear_thinking": false}));
    let cleared = render(&msgs, None, true, json!({"clear_thinking": true}));
    assert!(kept.contains(&format!("{THINK}first thought{THINK_END}")));
    assert!(!cleared.contains(&format!("{THINK}first thought{THINK_END}")));
}

#[test]
fn an_earlier_turn_without_thinking_is_written_as_an_empty_block() {
    // `` is the template's own no-thinking turn, so the parser's reasoning state must not
    // swallow the answer
    let msgs = json!([
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "two"}
    ]);
    let prompt = render(&msgs, None, false, json!({}));
    assert!(prompt.contains(&format!("{THINK}{THINK_END}")));
}

// -- test_glm5next_dialect.py::Switches -------------------------------------------------

#[test]
fn effort_levels_map_to_the_two_the_template_names_plus_its_default() {
    let dialect = Glm5Next::new();
    assert_eq!(dialect.effort_level(&json!("low")).unwrap(), json!("low"));
    assert_eq!(dialect.effort_level(&json!("minimal")).unwrap(), json!("low"));
    assert_eq!(dialect.effort_level(&json!("medium")).unwrap(), json!("high"));
    assert_eq!(dialect.effort_level(&json!("high")).unwrap(), json!("high"));
    assert_eq!(dialect.effort_level(&json!("max")).unwrap(), json!("max"));
    assert_eq!(dialect.effort_level(&json!(1024)).unwrap(), json!("low"));
    assert_eq!(dialect.effort_level(&json!(8192)).unwrap(), json!("high"));
}

#[test]
fn preserving_reasoning_is_the_templates_clear_thinking() {
    let dialect = Glm5Next::new();
    assert_eq!(
        dialect.template_kwargs(&json!({"preserve_reasoning": true}).as_object().unwrap().clone()),
        json!({"clear_thinking": false}).as_object().unwrap().clone()
    );
    assert_eq!(
        dialect.template_kwargs(&json!({"preserve_reasoning": false}).as_object().unwrap().clone()),
        json!({"clear_thinking": true}).as_object().unwrap().clone()
    );
    assert_eq!(
        dialect.template_kwargs(&json!({"reasoning_effort": "low"}).as_object().unwrap().clone()),
        json!({"reasoning_effort": "low"}).as_object().unwrap().clone()
    );
}

#[test]
fn the_template_states_the_effort_itself_so_the_server_adds_no_turn() {
    assert_eq!(Glm5Next::new().effort_turn(), "");
}
