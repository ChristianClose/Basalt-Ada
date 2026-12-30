use super::*;
// The prompt-read counter the progress tests move their source through.
use std::sync::atomic::{AtomicI64, Ordering};
// The done line's facts: only the tests name the type (the emitter matches the item).
use crate::anthropic::DoneFacts;
// The thinking-effort levels and the reply parser: the tests name them; the wired handler
// reaches them through the service layer.
use crate::output_parser::OutputParser;
use crate::qwen4::ReasoningEffort;

#[test]
fn the_request_carries_the_stop_fields() {
    // Python's `stop_strings(req)` reads `stop` / `stop_sequences` off the request
    // (serve/util/text.py:113); the handler validates them and rides the valid ones on the
    // sampling, where the run's StopMatcher cuts the answer at them.
    let req: ChatRequest = serde_json::from_value(json!({
        "model": "m",
        "messages": [],
        "stop": ["\n\n"],
        "stop_sequences": ["END"],
    }))
    .unwrap();
    assert_eq!(req.stop, Some(json!(["\n\n"])));
    assert_eq!(req.stop_sequences, Some(json!(["END"])));
    // Absent stops are no stops: the handler leaves the sampling without a `stop` key.
    let req: ChatRequest = serde_json::from_value(json!({ "model": "m", "messages": [] })).unwrap();
    assert_eq!(req.stop, None);
    assert_eq!(req.stop_sequences, None);
}

#[test]
fn checked_max_tokens_picks_the_first_non_zero() {
    assert_eq!(checked_max_tokens(None, None).unwrap(), 0);
    assert_eq!(checked_max_tokens(None, Some(100)).unwrap(), 100);
    assert_eq!(checked_max_tokens(Some(50), Some(100)).unwrap(), 50);
    // 0 means "rest of context", never picked.
    assert_eq!(checked_max_tokens(Some(0), Some(0)).unwrap(), 0);
    assert!(checked_max_tokens(None, Some(-5)).is_err());
}

#[test]
fn checked_n_rejects_anything_but_one() {
    assert!(checked_n(None).is_ok());
    assert!(checked_n(Some(1)).is_ok());
    assert!(checked_n(Some(2)).is_err());
}

#[test]
fn checked_stream_options_rejects_a_non_object_and_a_non_boolean() {
    // Mirrors test_openai_surface.py::test_bad_stream_options_is_a_400: the three bad bodies.
    let list = json!([]);
    assert_eq!(
        checked_stream_options(Some(&list), Some(true)).unwrap_err(),
        "stream_options: expected an object"
    );
    for options in [json!({"include_usage": "yes"}), json!({"include_usage": 1})] {
        assert_eq!(
            checked_stream_options(Some(&options), Some(true)).unwrap_err(),
            "stream_options.include_usage: expected a boolean"
        );
    }
}

#[test]
fn checked_stream_options_needs_the_flag_and_a_stream() {
    // Absent, empty, null and false all read as absent.
    assert!(!checked_stream_options(None, Some(true)).unwrap());
    assert!(!checked_stream_options(Some(&json!({})), Some(true)).unwrap());
    assert!(!checked_stream_options(Some(&json!({"include_usage": null})), Some(true)).unwrap());
    assert!(!checked_stream_options(Some(&json!({"include_usage": false})), Some(true)).unwrap());
    // OpenAI ignores the flag without a stream to end (test_include_usage_does_not_change_a_non_streaming_reply).
    assert!(!checked_stream_options(Some(&json!({"include_usage": true})), None).unwrap());
    assert!(!checked_stream_options(Some(&json!({"include_usage": true})), Some(false)).unwrap());
    // The flag with a stream ends it with the usage-only chunk.
    assert!(checked_stream_options(Some(&json!({"include_usage": true})), Some(true)).unwrap());
    // Other stream_options keys are ignored.
    assert!(checked_stream_options(
        Some(&json!({"include_usage": true, "other": [1, 2]})),
        Some(true)
    )
    .unwrap());
}

#[test]
fn checked_return_progress_rejects_a_non_boolean_and_needs_a_stream() {
    assert!(!checked_return_progress(None, Some(true)).unwrap());
    assert!(!checked_return_progress(Some(&json!(null)), Some(true)).unwrap());
    // The 400 names the value Python-repr style, as `checked_return_progress` does.
    assert_eq!(
        checked_return_progress(Some(&json!(1)), Some(true)).unwrap_err(),
        "return_progress: expected a boolean, not 1"
    );
    assert_eq!(
        checked_return_progress(Some(&json!("yes")), None).unwrap_err(),
        "return_progress: expected a boolean, not 'yes'"
    );
    // The flag only counts with a stream to report on.
    assert!(!checked_return_progress(Some(&json!(true)), None).unwrap());
    assert!(!checked_return_progress(Some(&json!(true)), Some(false)).unwrap());
    assert!(checked_return_progress(Some(&json!(true)), Some(true)).unwrap());
    assert!(!checked_return_progress(Some(&json!(false)), Some(true)).unwrap());
}

#[test]
fn the_usage_shapes_follow_the_flag() {
    // Mirrors test_openai_surface.py's stream_options tests at the chunk level: without the flag
    // the counts ride the finish chunk; with it the finish chunk carries `usage: null` and the
    // counts ride a chunk of their own with no choices.
    let usage = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});

    let finish = final_chunk_value("cid", 7, "basalt", "stop", usage.clone());
    assert_eq!(finish["usage"], usage);
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");

    let finish = final_chunk_value("cid", 7, "basalt", "stop", Value::Null);
    assert!(finish["usage"].is_null());
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");

    let last = usage_chunk_value("cid", 7, "basalt", &usage);
    assert_eq!(last["choices"], json!([]));
    assert_eq!(last["usage"], usage);
    assert_eq!(last["object"], "chat.completion.chunk");
    assert_eq!(last["usage"]["total_tokens"], 5);
}

/// The thinking controls a request may carry, as `openai_to_messages` reads them.
fn thinking_req<'a>(
    reasoning_budget: Option<&'a Value>,
    reasoning_effort: Option<&'a Value>,
    reasoning: Option<&'a Value>,
    enable_thinking: Option<&'a Value>,
    chat_template_kwargs: Option<&'a Value>,
) -> qwen4::ThinkingRequest<'a> {
    qwen4::ThinkingRequest {
        reasoning_budget,
        reasoning_effort,
        reasoning,
        enable_thinking,
        chat_template_kwargs,
    }
}

#[test]
fn reasoning_effort_labels_resolve_to_the_qwen4_levels() {
    // The client spellings and the levels the Qwen4 encoder takes, end to end.
    let cases = [
        ("xhigh", ReasoningEffort::XHigh),
        ("max", ReasoningEffort::XHigh),
        ("maximum", ReasoningEffort::XHigh),
        ("high", ReasoningEffort::High),
        ("medium", ReasoningEffort::High), // medium runs as the model's own high
        ("low", ReasoningEffort::Low),
        ("minimal", ReasoningEffort::Off), // qwen4 has no minimal level: thinking off
        ("off", ReasoningEffort::Off),
        ("none", ReasoningEffort::Off),
        ("disabled", ReasoningEffort::Off),
        ("no_think", ReasoningEffort::Off),
    ];
    for (label, want) in cases {
        let value = json!(label);
        let kwargs = qwen4::thinking_kwargs(&thinking_req(None, Some(&value), None, None, None)).unwrap();
        assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), want, "{label}");
    }
    // An unknown spelling is a 400 naming the value Python-repr style.
    let turbo = json!("turbo");
    let kwargs = qwen4::thinking_kwargs(&thinking_req(None, Some(&turbo), None, None, None));
    assert_eq!(
        kwargs.unwrap_err(),
        "unknown reasoning effort 'turbo': use none, low, medium, high or max"
    );
}

#[test]
fn reasoning_budget_and_off_switches_collapse_to_off_or_a_level() {
    // llama.cpp's reasoning_budget: 0 is off, -1 is the highest, N is a token budget.
    let zero = json!(0);
    let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&zero), None, None, None, None)).unwrap();
    assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
    let neg = json!(-1);
    let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&neg), None, None, None, None)).unwrap();
    assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::XHigh);
    let budget = json!(500);
    let kwargs = qwen4::thinking_kwargs(&thinking_req(Some(&budget), None, None, None, None)).unwrap();
    assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Low);
    // A non-whole-number budget is a 400.
    let lots = json!("lots");
    let err = qwen4::thinking_kwargs(&thinking_req(Some(&lots), None, None, None, None)).unwrap_err();
    assert!(err.starts_with("reasoning_budget: expected a whole number"), "{err}");
    // The top-level and chat_template_kwargs switches turn thinking off.
    let off = json!(false);
    let kwargs = qwen4::thinking_kwargs(&thinking_req(None, None, None, Some(&off), None)).unwrap();
    assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
    let switch = json!({"enable_thinking": false});
    let kwargs = qwen4::thinking_kwargs(&thinking_req(None, None, None, None, Some(&switch))).unwrap();
    assert_eq!(qwen4::thinking_effort(&kwargs).unwrap(), ReasoningEffort::Off);
}

#[test]
fn model_selection_matches_by_name_or_defaults_to_the_first() {
    let models = vec![
        ModelInfo { name: "qwen4".into() },
        ModelInfo { name: "other".into() },
    ];
    assert_eq!(select_model_index(&models, Some("other")), Some(1));
    assert_eq!(select_model_index(&models, None), Some(0));
    assert_eq!(select_model_index(&models, Some("missing")), None);
    assert_eq!(select_model_index(&[], None), None);
}

#[test]
fn split_thinking_separates_reasoning_from_content() {
    let (reasoning, content) = split_thinking("think this\n</think>\nthe answer", true);
    assert_eq!(reasoning, "think this\n");
    assert_eq!(content, "the answer"); // the newlines after the close are trimmed
}

#[test]
fn split_thinking_without_a_close_tag_is_all_reasoning() {
    let (reasoning, content) = split_thinking("still thinking", true);
    assert_eq!(reasoning, "still thinking");
    assert_eq!(content, "");
}

#[test]
fn split_thinking_with_thinking_off_is_all_content() {
    let (reasoning, content) = split_thinking("just the answer", false);
    assert_eq!(reasoning, "");
    assert_eq!(content, "just the answer");
}

#[test]
fn splitter_emits_reasoning_then_content_across_one_delta() {
    let mut splitter = ThinkingSplitter::new(true);
    let (reasoning, content) = splitter.push("reasoning</think>answer");
    assert_eq!(reasoning, "reasoning");
    assert_eq!(content, "answer");
    assert_eq!(splitter.flush(), (String::new(), String::new()));
}

#[test]
fn splitter_holds_a_close_tag_split_across_deltas() {
    let mut splitter = ThinkingSplitter::new(true);
    // "reasoning</th" holds its last 7 characters (a possible partial tag), so only "reason" is safe.
    let (reasoning, content) = splitter.push("reasoning</th");
    assert_eq!(reasoning, "reason");
    assert_eq!(content, "");
    // The next delta completes the tag; the held "ing" is reasoning and "answer" is content.
    let (reasoning, content) = splitter.push("ink>answer");
    assert_eq!(reasoning, "ing");
    assert_eq!(content, "answer");
}

#[test]
fn splitter_trims_newlines_after_the_close_tag() {
    let mut splitter = ThinkingSplitter::new(true);
    let (reasoning, content) = splitter.push("r</think>\n\n");
    assert_eq!(reasoning, "r");
    assert_eq!(content, ""); // the newlines are not the answer's
    let (reasoning, content) = splitter.push("answer");
    assert_eq!(reasoning, "");
    assert_eq!(content, "answer");
}

#[test]
fn splitter_with_thinking_off_passes_everything_through() {
    let mut splitter = ThinkingSplitter::new(false);
    let (reasoning, content) = splitter.push("the answer");
    assert_eq!(reasoning, "");
    assert_eq!(content, "the answer");
    assert_eq!(splitter.flush(), (String::new(), String::new()));
}

#[test]
fn splitter_flushes_an_unfinished_close_tag_as_reasoning() {
    let mut splitter = ThinkingSplitter::new(true);
    let (first, _content) = splitter.push("thinking</th");
    assert_eq!(first, "think"); // the last 7 characters are held as a possible partial tag
    let (reasoning, content) = splitter.flush();
    assert_eq!(reasoning, "ing</th"); // the held partial tag is reasoning, not answer text
    assert_eq!(content, "");
}

#[test]
fn floor_char_boundary_lands_on_a_character_start() {
    assert_eq!(floor_char_boundary("abc", 3), 3);
    // "中" is 3 bytes (E4 B8 AD); flooring mid-character steps back to its start.
    let text = "中";
    assert_eq!(floor_char_boundary(text, 2), 0);
    assert_eq!(floor_char_boundary(text, 3), 3);
}

#[test]
fn completion_id_has_the_openai_shape() {
    let id = completion_id();
    assert!(id.starts_with("chatcmpl-"));
    assert_eq!(id.len(), "chatcmpl-".len() + COMPLETION_ID_HEX_LEN);
}

// ── M2: tool-call wiring ─────────────────────────────────────────────────────────────

fn call(name: &str, arguments: Value, id: &str) -> ToolCall {
    ToolCall {
        name: name.to_string(),
        arguments: arguments.as_object().unwrap().clone(),
        id: id.to_string(),
    }
}

#[test]
fn bare_tools_unwraps_openai_wrappers_and_passes_bare_through() {
    let nested = json!([
        {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}},
        {"name": "plain", "parameters": {}},
    ]);
    let bare = bare_tools(Some(&nested)).unwrap();
    assert_eq!(bare[0], json!({"name": "bash", "parameters": {"type": "object"}}));
    assert_eq!(bare[1], json!({"name": "plain", "parameters": {}}));
    // Absent, null and a falsy value are no tools, as `req.get("tools")` treats them.
    assert!(bare_tools(None).unwrap().is_empty());
    assert!(bare_tools(Some(&Value::Null)).unwrap().is_empty());
    assert!(bare_tools(Some(&json!([]))).unwrap().is_empty());
    assert!(bare_tools(Some(&json!(""))).unwrap().is_empty());
}

#[test]
fn bare_tools_rejects_malformed_tool_lists() {
    // The shapes the Python suite rejects, each naming "tools" in the error.
    for tools in [
        json!("auto"),
        json!(["get_weather"]),
        json!([{"description": "no name"}]),
        json!({"name": "x"}),
        json!([{"type": "function", "function": "get_weather"}]),
        json!([{"type": "function", "function": {"name": ""}}]),
    ] {
        let err = bare_tools(Some(&tools)).unwrap_err();
        assert!(err.contains("tools"), "{err}");
    }
    // A double-encoded JSON string is decoded and accepted, as `_object_list` does.
    let encoded = json!(json!([{"name": "f", "parameters": {}}]).to_string());
    assert_eq!(bare_tools(Some(&encoded)).unwrap(), vec![json!({"name": "f", "parameters": {}})]);
}

#[test]
fn bare_tools_validates_tool_schemas() {
    // A schema that is not an object names the tool and its index.
    for parameters in [json!("x"), json!(["a"]), json!(5)] {
        let err = bare_tools(Some(&json!(
            [{"type": "function", "function": {"name": "f", "parameters": parameters}}]
        )))
        .unwrap_err();
        assert!(err.contains("tools[0] (f)"), "{err}");
        assert!(err.contains("must be an object"), "{err}");
    }
    let err = bare_tools(Some(&json!([{"name": "f", "parameters": {"properties": ["a"]}}]))).unwrap_err();
    assert!(err.contains("tools[0] (f)"), "{err}");
    assert!(err.contains("\"parameters.properties\" must be an object"), "{err}");
    // Absent, null and empty schemas go on unchanged.
    let tools = json!([{"name": "f"}, {"name": "g", "parameters": null}]);
    assert_eq!(bare_tools(Some(&tools)).unwrap(), vec![json!({"name": "f"}), json!({"name": "g", "parameters": null})]);
}

#[test]
fn bare_tools_renames_mcp_input_schema() {
    // An MCP tools/list entry carries "inputSchema"; it becomes "parameters" before validation, and
    // a non-object schema there is still a 400.
    let schema = json!({"type": "object", "properties": {"path": {"type": "string"}}});
    let tools = json!([{"name": "fs", "inputSchema": schema}]);
    let bare = bare_tools(Some(&tools)).unwrap();
    let mut expected = json!({"name": "fs"});
    expected.as_object_mut().unwrap().insert("parameters".to_string(), schema);
    assert_eq!(bare[0], expected);
    let err = bare_tools(Some(&json!([{"name": "fs", "inputSchema": "bad"}]))).unwrap_err();
    assert!(err.contains("tools[0] (fs)"), "{err}");
    // An entry carrying both keeps its "parameters".
    let both = json!([{"name": "f", "inputSchema": {"a": 1}, "parameters": {"b": 2}}]);
    assert_eq!(bare_tools(Some(&both)).unwrap(), vec![json!({"name": "f", "inputSchema": {"a": 1}, "parameters": {"b": 2}})]);
}

/// A two-call assistant turn followed by its results in reverse order — the shape
/// `serve/tests/test_chat_tool_results.py` sends.
fn reversed_results() -> Value {
    json!([
        {"role": "user", "content": "Read a.txt and b.txt."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_a", "type": "function",
             "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}},
            {"id": "call_b", "type": "function",
             "function": {"name": "read_file", "arguments": "{\"path\": \"b.txt\"}"}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": "RESULT_FROM_B"},
        {"role": "tool", "tool_call_id": "call_a", "content": "RESULT_FROM_A"},
    ])
}

fn tool_contents(messages: &[Value]) -> Vec<String> {
    messages
        .iter()
        .filter(|m| m.get("role").and_then(Value::as_str) == Some("tool"))
        .map(|m| m["content"].as_str().unwrap_or_default().to_string())
        .collect()
}

#[test]
fn order_chat_tool_results_restores_the_call_order() {
    let ordered = order_chat_tool_results(reversed_results().as_array().unwrap());
    assert_eq!(tool_contents(&ordered), ["RESULT_FROM_A", "RESULT_FROM_B"]);
    // The rest of the conversation is untouched.
    assert_eq!(ordered[0], json!({"role": "user", "content": "Read a.txt and b.txt."}));
}

#[test]
fn order_chat_tool_results_leaves_ambiguous_runs_as_received() {
    // An id no call offered: the id sets differ, so the run stays.
    let mut messages = reversed_results();
    messages[2]["tool_call_id"] = json!("call_unknown");
    let ordered = order_chat_tool_results(messages.as_array().unwrap());
    assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

    // A duplicate id: the results are not duplicate-free, so the run stays.
    let mut messages = reversed_results();
    messages[2]["tool_call_id"] = json!("call_a");
    let ordered = order_chat_tool_results(messages.as_array().unwrap());
    assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

    // A length mismatch: an extra result with no call stays the run untouched.
    let mut messages = reversed_results();
    messages
        .as_array_mut()
        .unwrap()
        .push(json!({"role": "tool", "tool_call_id": "call_c", "content": "RESULT_FROM_C"}));
    let ordered = order_chat_tool_results(messages.as_array().unwrap());
    assert_eq!(
        tool_contents(&ordered),
        ["RESULT_FROM_B", "RESULT_FROM_A", "RESULT_FROM_C"]
    );
}

#[test]
fn order_chat_tool_results_scopes_each_run_to_its_own_assistant() {
    // A user message between the assistant and the run breaks the pairing: the run stays.
    let mut messages = reversed_results();
    messages
        .as_array_mut()
        .unwrap()
        .insert(2, json!({"role": "user", "content": "are you there?"}));
    let ordered = order_chat_tool_results(messages.as_array().unwrap());
    assert_eq!(tool_contents(&ordered), ["RESULT_FROM_B", "RESULT_FROM_A"]);

    // Two runs: each is restored against its own assistant turn.
    let mut twice = reversed_results();
    let second: Vec<Value> = reversed_results().as_array().unwrap()[1..].to_vec();
    twice.as_array_mut().unwrap().extend(second);
    let ordered = order_chat_tool_results(twice.as_array().unwrap());
    assert_eq!(
        tool_contents(&ordered),
        ["RESULT_FROM_A", "RESULT_FROM_B", "RESULT_FROM_A", "RESULT_FROM_B"]
    );
}

#[test]
fn is_json_detects_complete_documents() {
    assert!(is_json("{\"a\": 1}"));
    assert!(is_json("[]"));
    assert!(!is_json("{\"a\":"));
    assert!(!is_json(""));
}

#[test]
fn collect_reply_builds_reasoning_content_and_tool_calls() {
    let events = vec![
        OutEvent::reasoning("plan ".into()),
        OutEvent::reasoning("now".into()),
        OutEvent::content("hi ".into()),
        OutEvent::with_call(
            EventKind::ToolCall,
            String::new(),
            Some(call("bash", json!({"command": "ls"}), "call_0")),
        ),
    ];
    let parts = collect_reply(&events, "stop");
    assert_eq!(parts.reasoning, "plan now");
    assert_eq!(parts.content, "hi ");
    assert_eq!(parts.finish, "tool_calls");
    assert_eq!(parts.tool_calls, vec![json!({
        "id": "call_0",
        "type": "function",
        "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"},
    })]);
}

#[test]
fn collect_reply_without_calls_keeps_the_engine_finish() {
    let events = vec![OutEvent::content("hello".into())];
    let parts = collect_reply(&events, "stop");
    assert_eq!(parts.finish, "stop");
    assert!(parts.tool_calls.is_empty());
    assert_eq!(parts.content, "hello");
}

#[test]
fn forced_named_call_completes_from_the_continuation() {
    // Mirrors test_forced_without_thinking_ends_the_prompt with a named tool: the prompt ends with
    // the forced opening, and the model continues the call. The parser reads the opening as if the
    // model had written it, so the continuation parses as that one call.
    let tools = vec![json!({
        "name": "search",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
    })];
    let mut parser = OutputParser::new(false, &tools, false);
    let mut events = parser.feed("<tool_call>\n<function=search>\n", false);
    events.extend(parser.feed("<parameter=q>\n2+2\n</parameter>\n</function>\n</tool_call>", false));
    events.extend(parser.finish(false));
    let parts = collect_reply(&events, "stop");
    assert_eq!(parts.finish, "tool_calls");
    assert_eq!(parts.tool_calls.len(), 1);
    let entry = &parts.tool_calls[0];
    assert_eq!(entry["function"]["name"], "search");
    assert_eq!(entry["function"]["arguments"], "{\"q\": \"2+2\"}");
    assert!(entry["id"].as_str().unwrap().starts_with("call_"));
}

#[test]
fn forced_required_call_lets_the_model_choose_the_tool() {
    // Mirrors test_forced_without_thinking_ends_the_prompt with tool_choice=required and several
    // tools: the opening is just the call start, and the model picks the tool and completes it.
    let tools = vec![
        json!({"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}),
        json!({"name": "bash", "parameters": {"type": "object"}}),
    ];
    let mut parser = OutputParser::new(false, &tools, false);
    let mut events = parser.feed("<tool_call>\n", false);
    events.extend(
        parser.feed(
            "<function=search>\n<parameter=q>\nweather\n</parameter>\n</function>\n</tool_call>",
            false,
        ),
    );
    events.extend(parser.finish(false));
    let parts = collect_reply(&events, "stop");
    assert_eq!(parts.finish, "tool_calls");
    assert_eq!(parts.tool_calls.len(), 1);
    assert_eq!(parts.tool_calls[0]["function"]["name"], "search");
    assert_eq!(parts.tool_calls[0]["function"]["arguments"], "{\"q\": \"weather\"}");
}

#[test]
fn collect_reply_with_a_call_but_a_capped_finish_is_not_tool_calls() {
    let events = vec![OutEvent::with_call(
        EventKind::ToolCall,
        String::new(),
        Some(call("bash", json!({"command": "ls"}), "call_0")),
    )];
    let parts = collect_reply(&events, "length");
    assert_eq!(parts.finish, "length");
    // The arguments are whole JSON, so the call survives the filter.
    assert_eq!(parts.tool_calls.len(), 1);
}

#[test]
fn tool_streamer_emits_the_opening_then_argument_pieces() {
    let mut streamer = ToolStreamer::new();
    let c0 = call("lookup", json!({"q": "alpha"}), "call_0");

    let start = OutEvent::with_call(EventKind::ToolStart, String::new(), Some(c0.clone()));
    assert_eq!(
        streamer.on_event(&start),
        Some(StreamDelta::ToolCalls(json!([{
            "index": 0,
            "id": "call_0",
            "type": "function",
            "function": {"name": "lookup", "arguments": ""},
        }]))),
    );

    let args = OutEvent::with_call(EventKind::ToolArgs, "{\"q\":".into(), Some(c0.clone()));
    assert_eq!(
        streamer.on_event(&args),
        Some(StreamDelta::ToolCalls(json!([{"index": 0, "function": {"arguments": "{\"q\":"}}]))),
    );

    // The final tool_call only completes the streamed call: no chunk, and the finish becomes tool_calls.
    let done = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c0));
    assert_eq!(streamer.on_event(&done), None);
    assert_eq!(streamer.finish_reason("stop"), "tool_calls");
}

#[test]
fn tool_streamer_a_cut_off_call_is_not_tool_calls() {
    let mut streamer = ToolStreamer::new();
    let c0 = call("lookup", json!({"q": "alpha"}), "call_0");
    let start = OutEvent::with_call(EventKind::ToolStart, String::new(), Some(c0));
    streamer.on_event(&start);
    // No final tool_call arrived: the call was cut off.
    assert_eq!(streamer.finish_reason("stop"), "stop");
}

#[test]
fn tool_streamer_passes_reasoning_and_content_and_skips_empty_text() {
    let mut streamer = ToolStreamer::new();
    assert_eq!(
        streamer.on_event(&OutEvent::reasoning("th".into())),
        Some(StreamDelta::Reasoning("th".into()))
    );
    assert_eq!(
        streamer.on_event(&OutEvent::content("Hi".into())),
        Some(StreamDelta::Content("Hi".into()))
    );
    assert_eq!(streamer.on_event(&OutEvent::reasoning(String::new())), None);
    assert_eq!(streamer.finish_reason("stop"), "stop");
}

#[test]
fn tool_streamer_indices_increase_across_whole_calls() {
    let mut streamer = ToolStreamer::new();
    let c0 = call("first", json!({"a": 1}), "call_0");
    let c1 = call("second", json!({"b": 2}), "call_1");
    // Whole calls (never streamed): each takes the next index.
    let whole0 = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c0));
    let whole1 = OutEvent::with_call(EventKind::ToolCall, String::new(), Some(c1));
    match streamer.on_event(&whole0) {
        Some(StreamDelta::ToolCalls(arr)) => assert_eq!(arr[0]["index"], 0),
        _ => panic!("expected a tool_calls delta"),
    }
    match streamer.on_event(&whole1) {
        Some(StreamDelta::ToolCalls(arr)) => assert_eq!(arr[0]["index"], 1),
        _ => panic!("expected a tool_calls delta"),
    }
}

// ---- stable_tool_order (serve/frontend.py): cross-request tool-order stability ----

fn tool_named(name: &str) -> Value {
    json!({"name": name, "description": format!("does {name}")})
}

fn tool_names(tools: &[Value]) -> Vec<String> {
    tools.iter().map(tool_name).collect()
}

fn want(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

#[test]
fn first_sight_is_as_sent_and_a_known_order_is_restored() {
    // Mirrors test_first_sight_is_as_sent and test_reordered_list_renders_identical_prompt.
    let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
    let names = want(&["read", "write", "edit", "bash", "grep"]);
    // First sight: the cache is empty, so the order sent is kept.
    let first: Vec<Value> = names.iter().map(|n| tool_named(n)).collect();
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &first)), names);
    // A reversed list is put back into the order now remembered.
    let reversed: Vec<Value> = names.iter().rev().map(|n| tool_named(n)).collect();
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &reversed)), names);
    // So is another permutation of the same set.
    let rotated: Vec<Value> = names[2..].iter().chain(names[..2].iter()).map(|n| tool_named(n)).collect();
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &rotated)), names);
}

#[test]
fn an_added_tool_follows_the_known_order() {
    // Mirrors test_added_tool_follows_the_known_order: the known tools keep their order and the
    // new one follows.
    let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
    let base: Vec<Value> = ["a", "b", "c"].iter().copied().map(tool_named).collect();
    stable_tool_order(&mut cache, &base);
    let mixed = vec![tool_named("c"), tool_named("a"), tool_named("d"), tool_named("b")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &mixed)), want(&["a", "b", "c", "d"]));
}

#[test]
fn a_removed_tool_keeps_the_order_of_the_rest() {
    // Mirrors test_removed_tool_keeps_the_order.
    let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
    let base: Vec<Value> = ["a", "b", "c", "d"].iter().copied().map(tool_named).collect();
    stable_tool_order(&mut cache, &base);
    let subset = vec![tool_named("d"), tool_named("a"), tool_named("c")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &subset)), want(&["a", "c", "d"]));
}

#[test]
fn unrelated_duplicate_and_single_lists_are_left_alone() {
    // Mirrors test_unrelated_set_and_odd_lists_are_left_alone.
    let mut cache = ToolOrderCache::new(TOOL_ORDERS_MAX);
    let base: Vec<Value> = ["a", "b", "c"].iter().copied().map(tool_named).collect();
    stable_tool_order(&mut cache, &base);
    // An unrelated set shares no names (fewer than half), so it is left as sent.
    let other = vec![tool_named("p3"), tool_named("p1"), tool_named("p2")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &other)), want(&["p3", "p1", "p2"]));
    // Duplicate names are left as sent.
    let dup = vec![tool_named("d"), tool_named("d")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &dup)), want(&["d", "d"]));
    // A single tool is left as sent.
    let one = vec![tool_named("solo")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &one)), want(&["solo"]));
}

#[test]
fn the_cache_evicts_the_least_recent_order_beyond_its_cap() {
    // A cache capped at two forgets the oldest order once a third arrives.
    let mut cache = ToolOrderCache::new(2);
    for group in [["a", "b"], ["c", "d"], ["e", "f"]] {
        let tools: Vec<Value> = group.iter().copied().map(tool_named).collect();
        stable_tool_order(&mut cache, &tools);
    }
    // Only the two most recent orders are remembered, so "a","b" is gone: a list of just a and b
    // is left as sent rather than restored to a forgotten order.
    let ab = vec![tool_named("b"), tool_named("a")];
    assert_eq!(tool_names(&stable_tool_order(&mut cache, &ab)), want(&["b", "a"]));
}

// -- the service-item emitter (the port of serve/api/openai.py) ----------

fn done_facts(finish: &str) -> Box<DoneFacts> {
    Box::new(DoneFacts {
        finish: finish.to_string(),
        completion_tokens: 7,
        reasoning_tokens: 3,
        reused: Some(2),
        prompt_tokens: 11,
        stop_sequence: None,
        timings: None,
        reasoning_wrap_up: None,
        tool_markup_retry: None,
        unread_tool_markup: None,
    })
}

#[test]
fn the_emitter_folds_a_run_into_openai_chunks() {
    let mut emitter = Emitter::new("x", "m", false, false);
    let intro = emitter.start();
    let Wire::Data(chunk) = &intro else {
        panic!("the intro is a chunk")
    };
    assert_eq!(chunk["object"], json!("chat.completion.chunk"));
    assert_eq!(
        chunk["choices"][0]["delta"],
        json!({ "role": "assistant", "content": "" })
    );
    assert_eq!(chunk["choices"][0]["finish_reason"], Value::Null);

    let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hello".to_string())));
    assert_eq!(folded.len(), 1);
    let Wire::Data(chunk) = &folded[0] else {
        panic!("a content delta is a chunk")
    };
    assert_eq!(chunk["choices"][0]["delta"], json!({ "content": "hello" }));

    let folded = emitter.feed(&ServiceItem::Event(OutEvent::reasoning("hmm".to_string())));
    let Wire::Data(chunk) = &folded[0] else {
        panic!("a reasoning delta is a chunk")
    };
    assert_eq!(
        chunk["choices"][0]["delta"],
        json!({ "reasoning_content": "hmm" })
    );

    // The ping is the keep-alive beat: Python's handler writes the SSE comment when the
    // chunk generator goes quiet; the service's Ping is that quiet beat.
    assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);

    // The done line: the finish reason and the usage totals, the reasoning tokens included.
    let folded = emitter.feed(&ServiceItem::Done(done_facts("stop")));
    assert_eq!(folded.len(), 1);
    let Wire::Data(last) = &folded[0] else {
        panic!("the finish is a chunk")
    };
    assert_eq!(last["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(
        last["usage"],
        json!({
            "prompt_tokens": 11,
            "completion_tokens": 7,
            "total_tokens": 18,
            "prompt_tokens_details": { "cached_tokens": 2 },
            "completion_tokens_details": { "reasoning_tokens": 3 },
        })
    );
    assert!(last.get("timings").is_none());
}

/// The prompt-read figures a `return_progress` stream reports, as the engine states them: a
/// prompt of `total` tokens, `cache` of them cached, `processed` read so far. The counter is
/// the read's own progress, so a test can move the read forward and back.
fn progress_source(
    processed: Arc<AtomicI64>,
) -> Box<dyn Fn() -> Option<PromptProgressView> + Send> {
    Box::new(move || {
        Some(PromptProgressView {
            total: 8,
            cache: 2,
            processed: processed.load(Ordering::SeqCst),
            time_ms: 12,
        })
    })
}

#[test]
fn a_prompt_progress_stream_reports_the_read_until_the_answer_lands() {
    // Mirrors the `return_progress` behaviour of `openai_chunks` (serve/api/openai.py:80-117):
    // while the prompt is read every ping carries the read's figures, a read that has not
    // moved is not reported twice, and the first answer lands one final complete read of its
    // own ahead of its chunk.
    let processed = Arc::new(AtomicI64::new(4));
    let mut emitter = Emitter::new("x", "m", false, false);
    emitter.start();
    emitter.enable_progress(progress_source(Arc::clone(&processed)));

    // A ping while the prompt is read carries the figures, in place of a quiet keep-alive.
    let folded = emitter.feed(&ServiceItem::Ping);
    assert_eq!(folded.len(), 1);
    let Wire::Data(chunk) = &folded[0] else {
        panic!("a progress ping is a chunk")
    };
    // Python's `progress_chunk`: an empty assistant delta carrying `prompt_progress`.
    assert_eq!(
        chunk["choices"][0]["delta"],
        json!({ "role": "assistant", "content": null })
    );
    assert_eq!(
        chunk["prompt_progress"],
        json!({ "total": 8, "cache": 2, "processed": 4, "time_ms": 12 })
    );

    // The read has not moved: its figures are not sent twice (Python's `sent`), so the ping
    // is the quiet beat again.
    assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);

    // The read moves on, and the next ping reports it.
    processed.store(6, Ordering::SeqCst);
    let folded = emitter.feed(&ServiceItem::Ping);
    let Wire::Data(chunk) = &folded[0] else {
        panic!("a moved read is reported")
    };
    assert_eq!(chunk["prompt_progress"]["processed"], json!(6));

    // The first answer ends the read, so a final `prompt_progress` — the whole prompt
    // processed — goes out AHEAD of the answer's own chunk.
    let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hi".to_string())));
    assert_eq!(folded.len(), 2, "the final read rides ahead of the answer");
    let Wire::Data(final_read) = &folded[0] else {
        panic!("the final read is a chunk")
    };
    assert_eq!(
        final_read["prompt_progress"],
        json!({ "total": 8, "cache": 2, "processed": 8, "time_ms": 12 })
    );
    let Wire::Data(answer) = &folded[1] else {
        panic!("the answer is a chunk")
    };
    assert_eq!(answer["choices"][0]["delta"], json!({ "content": "hi" }));

    // The read is over: later pings are quiet beats, with no figures of their own.
    processed.store(8, Ordering::SeqCst);
    assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);
}

#[test]
fn a_stream_that_did_not_ask_for_progress_never_reports_it() {
    // `return_progress` off: the ping is the quiet beat, and the answer is not preceded by a
    // read it never asked for (Python's `reading = progress`, serve/api/openai.py:100).
    let mut emitter = Emitter::new("x", "m", false, false);
    emitter.start();
    assert_eq!(emitter.feed(&ServiceItem::Ping), vec![Wire::KeepAlive]);
    let folded = emitter.feed(&ServiceItem::Event(OutEvent::content("hi".to_string())));
    assert_eq!(folded.len(), 1);
    let Wire::Data(chunk) = &folded[0] else {
        panic!("the answer is a chunk")
    };
    assert_eq!(chunk["choices"][0]["delta"], json!({ "content": "hi" }));
    assert!(chunk.get("prompt_progress").is_none());
}

#[test]
fn include_usage_moves_the_counts_to_their_own_chunk() {
    let mut emitter = Emitter::new("x", "m", true, false);
    emitter.start();
    let folded = emitter.feed(&ServiceItem::Done(done_facts("length")));
    // The finish chunk carries no counts; the counts ride a chunk of their own.
    assert_eq!(folded.len(), 2);
    let Wire::Data(last) = &folded[0] else {
        panic!("the finish is a chunk")
    };
    assert_eq!(last["choices"][0]["finish_reason"], json!("length"));
    assert_eq!(last["usage"], Value::Null);
    let Wire::Data(usage) = &folded[1] else {
        panic!("the counts ride a chunk")
    };
    assert_eq!(usage["object"], json!("chat.completion.chunk"));
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["completion_tokens"], json!(7));
    assert_eq!(usage["usage"]["completion_tokens_details"]["reasoning_tokens"], json!(3));
}

#[test]
fn streamed_tool_calls_finish_on_tool_calls() {
    let mut emitter = Emitter::new("x", "m", false, false);
    emitter.start();
    // A streamed tool call: its opening, then an argument piece, then the whole call.
    let opening = ToolCall {
        name: "get_weather".to_string(),
        arguments: Default::default(),
        id: "call_1".to_string(),
    };
    let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
        EventKind::ToolStart,
        String::new(),
        Some(opening),
    )));
    assert_eq!(folded.len(), 1);
    let Wire::Data(chunk) = &folded[0] else {
        panic!("a tool opening is a chunk")
    };
    assert_eq!(
        chunk["choices"][0]["delta"]["tool_calls"][0]["id"],
        json!("call_1")
    );
    assert_eq!(
        chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        json!("get_weather")
    );

    let piece = ToolCall {
        name: String::new(),
        arguments: Default::default(),
        id: "call_1".to_string(),
    };
    let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
        EventKind::ToolArgs,
        "{\"q\":".to_string(),
        Some(piece),
    )));
    let Wire::Data(chunk) = &folded[0] else {
        panic!("an argument piece is a chunk")
    };
    assert_eq!(
        chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"],
        json!("{\"q\":")
    );

    // The whole call does not stream again: the streamer already emitted its pieces.
    let whole = ToolCall {
        name: "get_weather".to_string(),
        arguments: serde_json::Map::from_iter([("q".to_string(), json!("Oslo"))]),
        id: "call_1".to_string(),
    };
    let folded = emitter.feed(&ServiceItem::Event(OutEvent::with_call(
        EventKind::ToolCall,
        String::new(),
        Some(whole),
    )));
    assert!(folded.is_empty());

    // The finish: the streamer emitted tool calls and the engine stopped, so the reply
    // finished on tool calls — ToolStreamer::finish_reason, as the old direct path did.
    let folded = emitter.feed(&ServiceItem::Done(done_facts("stop")));
    let Wire::Data(last) = &folded[0] else {
        panic!("the finish is a chunk")
    };
    assert_eq!(last["choices"][0]["finish_reason"], json!("tool_calls"));
}

#[test]
fn collect_builds_the_non_streaming_reply() {
    let mut emitter = Emitter::new("x", "m", false, false);
    let mut wires = vec![emitter.start()];
    wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::content("hel".to_string()))));
    wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::content("lo".to_string()))));
    wires.extend(emitter.feed(&ServiceItem::Event(OutEvent::reasoning("th".to_string()))));
    // A keep-alive on the way: the collector drops it, as Python's openai_collect does.
    wires.push(Wire::KeepAlive);
    wires.extend(emitter.feed(&ServiceItem::Done(done_facts("stop"))));
    let out = collect_completion(&wires);
    assert_eq!(out["object"], json!("chat.completion"));
    assert_eq!(out["choices"][0]["message"]["content"], json!("hello"));
    assert_eq!(out["choices"][0]["message"]["reasoning_content"], json!("th"));
    assert_eq!(out["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(out["usage"]["completion_tokens"], json!(7));
    assert_eq!(out["usage"]["prompt_tokens"], json!(11));
    assert_eq!(out["usage"]["total_tokens"], json!(18));
}

#[test]
fn collect_merges_tool_calls_and_drops_an_unfinished_one() {
    let piece = |delta: Value| {
        Wire::Data(json!({
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{ "index": 0, "delta": delta, "finish_reason": null }],
        }))
    };
    let wires = vec![
        piece(json!({ "tool_calls": [{ "index": 0, "id": "c1", "type": "function",
            "function": { "name": "f", "arguments": "" } }] })),
        piece(json!({ "tool_calls": [{ "index": 0,
            "function": { "arguments": "{\"a\": 1}" } }] })),
        // A second call the output ends inside: its arguments never close.
        piece(json!({ "tool_calls": [{ "index": 1, "id": "c2", "type": "function",
            "function": { "name": "g", "arguments": "{\"b\":" } }] })),
        Wire::Data(json!({
            "id": "x",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "m",
            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3 },
        })),
    ];
    let out = collect_completion(&wires);
    let calls = out["choices"][0]["message"]["tool_calls"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    // The whole call survives; the one the output ended inside is dropped.
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], json!("c1"));
    assert_eq!(calls[0]["function"]["name"], json!("f"));
    assert_eq!(calls[0]["function"]["arguments"], json!("{\"a\": 1}"));
    assert_eq!(out["usage"]["total_tokens"], json!(3));
}

// -- the wired route, end to end -----------------------------------------

/// A scripted engine that replays one reply and records every prompt it is handed. Only
/// `max_context` and `generate` are stated; every other fact
/// [`crate::service_core::EngineFacts`] defaults. This is the double that lets the **route**
/// be driven without spawning an engine — the reason no test of `chat_completions` existed
/// until its engine facts moved off `AppState::engines` onto the granted replica.
struct RouteReplayEngine {
    reply: Vec<u32>,
    prompts: Mutex<Vec<Vec<u32>>>,
    /// The start-up `INFO` facts the engine states, or `None` for an engine that states none.
    /// The route's logit-bias check reads these off the granted replica.
    info: Option<Map<String, Value>>,
}

impl crate::service_core::EngineFacts for RouteReplayEngine {
    fn max_context(&self) -> u64 {
        4096
    }
    fn info(&self) -> Option<Map<String, Value>> {
        self.info.clone()
    }
    fn generate(
        &self,
        pass: &mut crate::service_core::EnginePass<'_>,
        emit: &mut dyn FnMut(crate::engine_solo::SoloYield) -> crate::engine_solo::SoloFlow,
    ) -> Result<(), crate::engine_solo::SoloFailure> {
        use crate::engine_solo::{SoloFlow, SoloYield};
        // Record the prompt, as `service_unit.rs`'s double does.
        let ids: Vec<u32> = match &mut pass.prompt {
            crate::service_core::PassPrompt::Ids(v) => v.to_vec(),
            crate::service_core::PassPrompt::Text(pt) => pt.ids(),
        };
        self.prompts.lock().unwrap().push(ids);
        for &token in self.reply.iter() {
            let yielded = SoloYield::Token(logprobs::PickToken {
                id: token as i64,
                lp: None,
            });
            if emit(yielded) == SoloFlow::Stop {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// The reply's tokens: the script's text plus the turn's end, as the service's doubles script
/// them (`IM_END` is what ends a turn).
fn scripted_reply(text: &str) -> Vec<u32> {
    let tok = crate::text::ByteTokenizer;
    let mut ids = tok.encode_simple(text, true);
    ids.extend_from_slice(&tok.encode_simple(qwen4::IM_END, true));
    ids
}

/// The route's state over one scripted model. The router serves a real
/// [`crate::service_unit::ServiceUnit`] whose engine replays a reply; `engines` and
/// `tokenizers` stay empty because the route reads its engine facts off the granted replica
/// and its tokenizer lives in the service.
fn routed_state(reply: Vec<u32>) -> Arc<AppState> {
    routed_state_stating(None, reply)
}

/// [`routed_state`] with an engine that states the given start-up `INFO` facts.
fn routed_state_stating(
    info: Option<Map<String, Value>>,
    reply: Vec<u32>,
) -> Arc<AppState> {
    let engine = Arc::new(RouteReplayEngine {
        reply,
        prompts: Mutex::new(Vec::new()),
        info,
    });
    let template = crate::chat_template::ChatTemplate::new(include_str!(
        "../../serve/chat_template.jinja"
    ))
    .expect("the qwen template compiles");
    let core = crate::service_core::ServiceCore::new(
        engine,
        crate::text::ByteTokenizer,
        Box::new(crate::qwen::Qwen::new()),
        "m",
        None,
    )
    .with_template(template, false);
    let unit = Arc::new(crate::service_unit::ServiceUnit::new(core, None))
        as Arc<dyn RouterUnit>;
    let router = Router::new(vec![unit], crate::router::RouterConfig::default())
        .expect("a router over one service builds");
    Arc::new(AppState {
        logs: Arc::new(crate::logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: vec![ModelInfo {
            name: "m".to_string(),
        }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router,
        grammar: super::super::GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// The route's answer as a JSON value, whatever its status.
async fn answer_json(response: Response) -> (u16, Value) {
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the body reads");
    let value: Value = serde_json::from_slice(&bytes).expect("the body is JSON");
    (status, value)
}

/// **The chat route answers a real completion.** Every test in this module until now drove a
/// pure helper — a validator, a splitter, the emitter — so nothing proved the wired handler
/// turns a request into an OpenAI completion at all. This drives `chat_completions` itself:
/// the model resolves through the router, the turn is joined and granted, the prompt is
/// prepared on the replica, the run replays a reply, and the answer is a 200 carrying the
/// reply's text and its usage.
#[tokio::test]
async fn the_chat_route_answers_a_completion_end_to_end() {
    let state = routed_state(scripted_reply("hello from the engine"));
    let body = json!({
        "model": "m",
        "messages": [{ "role": "user", "content": "hi" }],
    });
    let (status, out) = answer_json(
        chat_completions(
            State(state.clone()),
            HeaderMap::new(),
            Bytes::from(body.to_string()),
        )
        .await,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK.as_u16(),
        "a well-formed request over a live model is a 200; got {out}"
    );
    let choice = &out["choices"][0];
    assert_eq!(
        choice["message"]["content"],
        json!("hello from the engine"),
        "the reply's text reached the client; got {out}"
    );
    assert_eq!(choice["finish_reason"], json!("stop"));
    assert_eq!(out["model"], json!("m"));
    // The usage counts the prompt and the reply, as Python's `usage` does.
    assert!(
        out["usage"]["completion_tokens"].as_u64().unwrap_or(0) > 0,
        "the reply's tokens are counted; got {out}"
    );
    assert!(
        out["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0,
        "the prompt is counted; got {out}"
    );
    assert_eq!(
        out["usage"]["total_tokens"],
        json!(
            out["usage"]["prompt_tokens"].as_u64().unwrap_or(0)
                + out["usage"]["completion_tokens"].as_u64().unwrap_or(0)
        )
    );
}

/// The same route over a **streaming** request: the reply goes out as `content` deltas and
/// the stream ends with the done frame. The non-streaming test above cannot cover this — the
/// two paths build their answer separately (`stream_chat` versus the collected emitter).
#[tokio::test]
async fn the_chat_route_streams_a_completion_end_to_end() {
    let state = routed_state(scripted_reply("streamed from the engine"));
    let body = json!({
        "model": "m",
        "messages": [{ "role": "user", "content": "hi" }],
        "stream": true,
    });
    let response = chat_completions(
        State(state.clone()),
        HeaderMap::new(),
        Bytes::from(body.to_string()),
    )
    .await;
    assert_eq!(
        response.status(),
        StatusCode::OK,
        "a streaming request is a 200 SSE answer"
    );
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the stream reads");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    assert!(
        text.contains("data: [DONE]"),
        "the stream ends with its done frame; got {text:?}"
    );
    // The reply goes out one token per frame, so the text is only visible joined: every
    // `content` delta concatenated is the answer (the `reasoning_content` deltas before it are
    // the model's thinking, which Python's stream carries the same way).
    let mut answer = String::new();
    let mut saw_finish = false;
    for line in text.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        let frame: Value = serde_json::from_str(payload).expect("a frame is JSON");
        if let Some(content) = frame["choices"][0]["delta"]["content"].as_str() {
            answer.push_str(content);
        }
        if frame["choices"][0]["finish_reason"].is_string() {
            saw_finish = true;
        }
    }
    assert_eq!(
        answer, "streamed from the engine",
        "the content deltas join into the reply"
    );
    assert!(saw_finish, "a frame carries the finish reason");
}

/// **The logit-bias check reads the granted replica's engine.** Python is
/// `checked(req, self.svc.engine)` — the replica the turn resolved to. This asks for a bias
/// from an engine that states `context` (so the check runs) but no `logit_bias` vocab (so this
/// build cannot apply it), which is the one refusal that can only happen when the replica's
/// own facts are consulted: an engine stating nothing at all leaves the check unstarted, and
/// the same request would be a 200. Reading the server's engine list instead — or nothing —
/// turns this into a 200.
#[tokio::test]
async fn the_chat_route_checks_a_logit_bias_against_the_granted_replica() {
    let mut facts = Map::new();
    facts.insert("context".to_string(), json!("4096"));
    let state = routed_state_stating(Some(facts), scripted_reply("checked"));
    let body = json!({
        "model": "m",
        "messages": [{ "role": "user", "content": "hi" }],
        "logit_bias": { "7": -1.5 },
    });
    let (status, out) = answer_json(
        chat_completions(
            State(state),
            HeaderMap::new(),
            Bytes::from(body.to_string()),
        )
        .await,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::BAD_REQUEST.as_u16(),
        "a bias this engine build cannot apply is refused; got {out}"
    );
    assert!(
        out["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("logit_bias"),
        "the refusal names the bias; got {out}"
    );
}
