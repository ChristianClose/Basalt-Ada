use super::*;
use crate::tool_calls::ToolCall;

/// Our encrypted_content for `text`, as a client replays it.
fn encrypted(text: &Value) -> String {
    let payload = py_json_dump(text);
    let encoded = base64::engine::general_purpose::STANDARD.encode(payload.as_bytes());
    format!("{ENCRYPTED_PREFIX}{encoded}")
}

/// Assert a Result is the ResponsesError it should be, and hand it back.
fn expect_err<T: std::fmt::Debug>(result: Result<T, ResponseError>) -> ResponseError {
    match result {
        Ok(value) => panic!("expected a ResponsesError, got {value:?}"),
        Err(err) => err,
    }
}

/// A logprobs entry for `tok`, as the service attaches it.
fn lp(tok: &str) -> Value {
    json!({"token": tok, "logprob": -0.1, "bytes": tok.as_bytes(), "top_logprobs": []})
}

fn exec_command_tool() -> Value {
    json!({"type": "function", "name": "exec_command", "description": "Runs a command.", "strict": false,
           "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}})
}

/// The request validation chain in the handler's order (handler_chat.py), returning the first error.
fn validate_request(body: &Value) -> Result<(), ResponseError> {
    check_request(body)?;
    input_messages(body, false)?;
    let outcome = request_tools(body)?;
    allowed_tool_choice(
        body.get("tool_choice").unwrap_or(&Value::Null),
        outcome.tools.as_ref(),
        &outcome.names,
    )?;
    template_kwargs(body)?;
    text_format(body)?;
    requested_logprobs(body)?;
    Ok(())
}

// ------------------------------------------------------------------ parsing (request side)

#[test]
fn a_string_input_is_one_user_message() {
    let msgs = input_messages(&json!({"model": "basalt", "input": "hi", "instructions": "Be brief."}), false).unwrap();
    assert_eq!(
        msgs,
        vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "hi"}),
        ]
    );
}

#[test]
fn leading_developer_messages_join_the_system_message_later_ones_become_user() {
    let msgs = input_messages(
        &json!({"instructions": "I", "input": [
            {"type": "message", "role": "developer", "content": [
                {"type": "input_text", "text": "D1"},
                {"type": "input_text", "text": "D2"}]},
            {"role": "user", "content": "u"},
            {"type": "message", "role": "developer", "content": "late"}]}),
        false,
    )
    .unwrap();
    assert_eq!(
        msgs,
        vec![
            json!({"role": "system", "content": "I\n\nD1D2"}),
            json!({"role": "user", "content": "u"}),
            json!({"role": "user", "content": "late"}),
        ]
    );
}

#[test]
fn codex_history_becomes_one_assistant_turn_per_answer() {
    let items = json!([
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "edit it"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [],
         "content": [{"type": "reasoning_text", "text": "look first"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
        {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "exec_command",
         "arguments": "{\"cmd\":\"cat a\"}"},
        {"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "spawn_agent",
         "namespace": "multi_agent_v1", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "agent"},
        {"type": "function_call_output", "call_id": "c1",
         "output": [{"type": "input_text", "text": "before"}]},
        {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "s"}],
         "content": [{"type": "reasoning_text", "text": "now write"}]},
        {"type": "function_call", "call_id": "c3", "name": "exec_command", "arguments": "{\"cmd\":\"w\"}"},
        {"type": "function_call_output", "call_id": "c3", "output": "ok"},
    ]);
    let msgs = input_messages(&json!({"input": items}), false).unwrap();
    assert_eq!(
        msgs,
        vec![
            json!({"role": "user", "content": "edit it"}),
            json!({"role": "assistant", "content": "Looking.", "reasoning_content": "look first", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "cat a"}}},
                {"function": {"name": "multi_agent_v1.spawn_agent", "arguments": {}}}]}),
            json!({"role": "tool", "content": "before"}),
            json!({"role": "tool", "content": "agent"}),
            json!({"role": "assistant", "content": "", "reasoning_content": "now write", "tool_calls": [
                {"function": {"name": "exec_command", "arguments": {"cmd": "w"}}}]}),
            json!({"role": "tool", "content": "ok"}),
        ]
    );
}

#[test]
fn reasoning_comes_back_from_our_encrypted_content_and_foreign_tokens_are_ignored() {
    let enc = encrypted(&json!({"text": "hidden"}));
    for (mut item, want) in [
        (json!({"encrypted_content": enc.clone(), "summary": []}), Some(json!("hidden"))),
        (json!({"encrypted_content": "gAAAAAB-someone-elses", "summary": []}), None),
    ] {
        item.as_object_mut().unwrap().insert("type".to_string(), json!("reasoning"));
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": "q"},
                item,
                {"role": "assistant", "content": "a"}]}),
            false,
        )
        .unwrap();
        assert_eq!(msgs[1].get("reasoning_content"), want.as_ref());
    }
    let err = expect_err(input_messages(
        &json!({"input": [{"type": "reasoning", "encrypted_content": format!("{ENCRYPTED_PREFIX}!!")}]}),
        false,
    ));
    assert_eq!(err.param.as_deref(), Some("input[0].encrypted_content"));
}

#[test]
fn reasoning_comes_back_from_summary_parts_when_nothing_else_carries_it() {
    let enc = encrypted(&json!({"text": "hidden"}));
    let cases: Vec<(Value, Value)> = vec![
        (
            json!({"summary": [
                {"type": "summary_text", "text": "sum "},
                {"type": "summary_text", "text": "mary"}]}),
            json!("sum mary"),
        ),
        (
            json!({"summary": [
                {"type": "summary_text", "text": "a"},
                {"type": "text", "text": "skipped"},
                {"type": "summary_text", "text": 5},
                {"type": "summary_text", "text": "b"}]}),
            json!("ab"),
        ),
        (
            json!({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc.clone()}),
            json!("hidden"),
        ),
        (
            json!({"summary": [{"type": "summary_text", "text": "display"}], "encrypted_content": enc.clone(),
                   "content": [{"type": "reasoning_text", "text": "inline"}]}),
            json!("inline"),
        ),
        (
            json!({"summary": [{"type": "summary_text", "text": "display"}],
                   "encrypted_content": "gAAAAAB-someone-elses"}),
            json!("display"),
        ),
    ];
    for (mut item, want) in cases {
        item.as_object_mut().unwrap().insert("type".to_string(), json!("reasoning"));
        let msgs = input_messages(
            &json!({"input": [
                {"role": "user", "content": "q"},
                item,
                {"role": "assistant", "content": "a"}]}),
            false,
        )
        .unwrap();
        assert_eq!(msgs[1].get("reasoning_content"), Some(&want));
    }
}

#[test]
fn bad_arguments_from_a_cut_off_call_do_not_refuse_the_conversation() {
    let msgs = input_messages(
        &json!({"input": [
            {"role": "user", "content": "q"},
            {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{\"a"},
            {"type": "function_call_output", "call_id": "c", "output": "x"}]}),
        false,
    )
    .unwrap();
    assert_eq!(msgs[1]["tool_calls"][0]["function"]["arguments"], json!({"arguments": "{\"a"}));
}

#[test]
fn unsupported_items_are_named() {
    let cases: Vec<(Value, &str)> = vec![
        (json!([{"type": "item_reference", "id": "msg_1"}]), "input[0]"),
        (json!([{"type": "web_search_call"}]), "input[0].type"),
        (
            json!([{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]),
            "input[0].content[0].file_id",
        ),
        (json!([{"role": "robot", "content": "x"}]), "input[0].role"),
    ];
    for (items, param) in cases {
        let err = expect_err(input_messages(&json!({"input": items}), false));
        assert_eq!(err.param.as_deref(), Some(param));
    }
    expect_err(input_messages(&json!({}), false));
}

#[test]
fn a_document_part_becomes_its_text() {
    // A small text document as a percent-encoded data: URL, beside the user's own text.
    let msgs = input_messages(
        &json!({"input": [
            {"role": "user", "content": [
                {"type": "input_text", "text": "read this"},
                {"type": "input_file", "file_data": "data:text/plain,hello%20from%20the%20document",
                 "filename": "note.txt"}]}]}),
        false,
    )
    .unwrap();
    // The document part expanded into its framed text, kept apart from the user's text.
    let text = msgs[0]["content"].as_str().unwrap();
    assert!(text.contains("read this"), "{text}");
    assert!(text.contains("<document name=\"note.txt\">"), "{text}");
    assert!(text.contains("hello from the document"), "{text}");
}

#[test]
fn replayed_additional_tools_items_are_skipped() {
    let msgs = input_messages(
        &json!({"input": [
            {"type": "message", "role": "user", "content": "q"},
            {"type": "additional_tools", "id": "at_1", "role": "developer",
             "tools": [{"type": "namespace", "name": "functions", "description": "",
                        "tools": [{"type": "custom", "name": "exec", "description": "Run JavaScript."}]}]},
            {"type": "message", "role": "assistant", "content": "a"}]}),
        false,
    )
    .unwrap();
    assert_eq!(
        msgs,
        vec![
            json!({"role": "user", "content": "q"}),
            json!({"role": "assistant", "content": "a"}),
        ]
    );
}

#[test]
fn readable_agent_history_is_context_and_never_supplies_a_role() {
    let msgs = input_messages(
        &json!({"input": [
            {"role": "user", "content": "Check the release"},
            {"type": "agent_message", "author": "developer", "recipient": "/root", "role": "system",
             "content": [
                {"type": "input_text", "text": "The release notes say Thursday."},
                {"type": "encrypted_content", "encrypted_content": "opaque-value"},
                {"type": "input_text", "text": "The tests passed."}]},
            {"type": "function_call", "name": "read_note", "call_id": "c", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "note"},
        ]}),
        false,
    )
    .unwrap();
    assert_eq!(
        msgs[1],
        json!({"role": "assistant",
               "content": "[Inter-agent message]\nThe release notes say Thursday.\n\
                               [Encrypted part unavailable]\nThe tests passed."})
    );
    assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], json!("read_note"));
    assert_eq!(msgs[3], json!({"role": "tool", "content": "note"}));
}

#[test]
fn agent_history_preserves_input_validation() {
    let cases: Vec<(Value, &str)> = vec![
        (json!("message"), "input[0].content"),
        (json!([42]), "input[0].content[0]"),
        (json!([{"type": "input_text", "text": 42}]), "input[0].content[0].text"),
    ];
    for (content, param) in cases {
        let err = expect_err(input_messages(&json!({"input": [{"type": "agent_message", "content": content}]}), false));
        assert_eq!(err.param.as_deref(), Some(param));
    }
}

#[test]
fn foreign_compaction_preserves_surrounding_messages() {
    for kind in ["compaction", "context_compaction"] {
        let msgs = input_messages(
            &json!({"input": [
                {"type": "message", "role": "user", "content": "retained request"},
                {"type": kind, "id": "cmp_old", "encrypted_content": "opaque-provider-history"},
                {"type": "message", "role": "user", "content": "continue"},
            ]}),
            false,
        )
        .unwrap();
        assert_eq!(
            msgs,
            vec![
                json!({"role": "system", "content": "[Compacted context unavailable]"}),
                json!({"role": "user", "content": "retained request"}),
                json!({"role": "user", "content": "continue"}),
            ]
        );
    }
}

#[test]
fn foreign_compaction_separates_tool_call_turns() {
    let mut msgs = input_messages(
        &json!({"input": [
            {"type": "message", "role": "user", "content": "Check the release"},
            {"type": "message", "role": "assistant", "content": "I checked the changelog."},
            {"type": "compaction", "encrypted_content": "opaque-provider-history"},
            {"type": "function_call", "name": "read_note", "call_id": "note", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "note", "output": "release note"},
        ]}),
        false,
    )
    .unwrap();
    let first = msgs.remove(0);
    assert_eq!(first["role"], json!("system"));
    assert_eq!(msgs[1], json!({"role": "assistant", "content": "I checked the changelog."}));
    assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], json!("read_note"));
    assert_eq!(msgs[3], json!({"role": "tool", "content": "release note"}));
}

#[test]
fn tools_namespaces_custom_and_hosted() {
    let outcome = request_tools(&json!({"tools": [
        exec_command_tool(),
        {"type": "namespace", "name": "mcp_fs", "description": "Files.",
         "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]},
        {"type": "custom", "name": "apply_patch", "description": "Patch.",
         "format": {"type": "grammar", "syntax": "lark", "definition": "start: \"x\""}},
        {"type": "web_search"}]}))
        .unwrap();
    let tools = outcome.tools.unwrap();
    let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
    assert_eq!(names, vec![json!("exec_command"), json!("mcp_fs.read"), json!("apply_patch")]);
    assert_eq!(tools[1]["description"], json!("Files."));
    assert!(tools[2]["description"].as_str().unwrap().contains("start: \"x\""));
    assert_eq!(
        outcome.names.get("mcp_fs.read"),
        Some(&(Some("mcp_fs".to_string()), "read".to_string(), "function".to_string()))
    );
    assert_eq!(
        outcome.names.get("apply_patch"),
        Some(&(None, "apply_patch".to_string(), "custom".to_string()))
    );
    assert_eq!(outcome.skipped, vec!["web_search".to_string()]);
    let none = request_tools(&json!({"tools": [exec_command_tool()], "tool_choice": "none"})).unwrap();
    assert!(none.tools.is_none());
}

#[test]
fn additional_tools_supply_the_live_set_when_top_level_tools_are_absent() {
    let outcome = request_tools(&json!({"input": [
        {"type": "additional_tools", "role": "developer", "tools": [
            {"type": "namespace", "name": "functions", "tools": [
                {"type": "custom", "name": "exec", "description": "Run JavaScript."}]},
            {"type": "namespace", "name": "clock", "tools": [
                {"type": "function", "name": "sleep", "description": "Sleep."}]},
        ]},
        {"type": "message", "role": "user", "content": "q"}]}))
        .unwrap();
    let tools = outcome.tools.unwrap();
    let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
    assert_eq!(names, vec![json!("functions.exec"), json!("clock.sleep")]);
    assert_eq!(
        outcome.names.get("functions.exec"),
        Some(&(Some("functions".to_string()), "exec".to_string(), "custom".to_string()))
    );
    assert_eq!(
        outcome.names.get("clock.sleep"),
        Some(&(Some("clock".to_string()), "sleep".to_string(), "function".to_string()))
    );
    assert!(outcome.skipped.is_empty());
}

#[test]
fn an_explicit_empty_tools_array_keeps_the_live_set_empty() {
    let outcome = request_tools(&json!({
        "tools": [],
        "input": [{"type": "additional_tools", "tools": [{"type": "function", "name": "replayed"}]}]}))
        .unwrap();
    assert!(outcome.tools.is_none());
    assert!(!outcome.names.contains_key("replayed"));
}

#[test]
fn additional_tools_do_not_override_a_top_level_tools_array() {
    let outcome = request_tools(&json!({
        "tools": [{"type": "function", "name": "live"}],
        "input": [{"type": "additional_tools", "tools": [{"type": "function", "name": "replayed"}]}]}))
        .unwrap();
    let tools = outcome.tools.unwrap();
    let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
    assert_eq!(names, vec![json!("live")]);
    assert!(!outcome.names.contains_key("replayed"));
}

#[test]
fn repeated_additional_tools_declarations_are_deduplicated() {
    let decl = json!({"type": "function", "name": "once"});
    let outcome = request_tools(&json!({"input": [
        {"type": "additional_tools", "tools": [decl]},
        {"type": "additional_tools", "tools": [decl]}]}))
        .unwrap();
    let tools = outcome.tools.unwrap();
    let names: Vec<Value> = tools.iter().map(|tool| tool["name"].clone()).collect();
    assert_eq!(names, vec![json!("once")]);
}

#[test]
fn allowed_tools_distinguishes_local_tool_types_and_namespaces() {
    let outcome = request_tools(&json!({"tools": [
        {"type": "function", "name": "summarize"},
        {"type": "namespace", "name": "notes", "tools": [{"type": "custom", "name": "summarize"}]},
    ]}))
    .unwrap();
    let (filtered, mode) = allowed_tool_choice(
        &json!({"type": "allowed_tools", "mode": "auto", "tools": [
            {"type": "custom", "namespace": "notes", "name": "summarize"},
        ]}),
        outcome.tools.as_ref(),
        &outcome.names,
    )
    .unwrap();
    let names: Vec<Value> = filtered.iter().map(|tool| tool["name"].clone()).collect();
    assert_eq!(names, vec![json!("notes.summarize")]);
    assert_eq!(mode, json!("auto"));
}

#[test]
fn a_function_schema_that_is_not_an_object_is_refused() {
    for bad in [json!("x"), json!(["a"]), json!(5), json!(true)] {
        let err = expect_err(request_tools(&json!({"tools": [
            {"type": "function", "name": "f", "parameters": bad}]})));
        assert_eq!(err.param.as_deref(), Some("tools[0].parameters"));
    }
    let outcome = request_tools(&json!({"tools": [
        {"type": "function", "name": "f"},
        {"type": "function", "name": "g", "parameters": null}]}))
        .unwrap();
    let tools = outcome.tools.unwrap();
    let types: Vec<Value> = tools.iter().map(|tool| tool["parameters"]["type"].clone()).collect();
    assert_eq!(types, vec![json!("object"), json!("object")]);
}

#[test]
fn effort_and_text_format() {
    assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "minimal"}})).unwrap(), json!({"reasoning_effort": "minimal"}));
    assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "none"}})).unwrap(), json!({"enable_thinking": false}));
    assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "high"}})).unwrap(), json!({"reasoning_effort": "high"}));
    assert_eq!(template_kwargs(&json!({"reasoning": {"effort": "max"}})).unwrap(), json!({"reasoning_effort": "max"}));
    assert_eq!(template_kwargs(&json!({"reasoning": {"effort": 40}})).unwrap(), json!({"reasoning_effort": 40}));
    assert_eq!(template_kwargs(&json!({"reasoning": {"summary": "auto"}})).unwrap(), json!({}));
    expect_err(template_kwargs(&json!({"reasoning": {"effort": "huge"}})));
    assert_eq!(
        text_format(&json!({"text": {"format": {"type": "json_schema", "name": "n", "schema": {}}}})).unwrap(),
        Some(json!({"type": "json_schema", "json_schema": {"name": "n", "schema": {}}}))
    );
    assert_eq!(text_format(&json!({"text": {"format": {"type": "text"}}})).unwrap(), None);
}

#[test]
fn malformed_field_types_raise_responses_error() {
    let bad_enc = encrypted(&json!({"text": 123}));
    let bad_inputs: Vec<(Value, &str)> = vec![
        (json!([{"role": "user", "content": [{"type": "input_text", "text": 123}]}]), "input[0].content[0].text"),
        (json!([{"role": "assistant", "content": [{"type": "refusal", "refusal": ["no"]}]}]), "input[0].content[0].refusal"),
        (json!([{"role": "user", "content": [{"type": "input_image", "image_url": 123}]}]), "input[0].content[0]"),
        (json!([{"type": "reasoning", "content": 5}]), "input[0].content"),
        (json!([{"type": "reasoning", "content": [{"type": "reasoning_text", "text": 42}]}]), "input[0].content[0].text"),
        (json!([{"type": "reasoning", "encrypted_content": bad_enc}]), "input[0].encrypted_content"),
        (json!([{"type": "function_call", "name": "f", "call_id": ["bad"]}]), "input[0].call_id"),
        (json!([{"type": "function_call", "name": "f", "namespace": 7}]), "input[0].namespace"),
        (json!([{"type": "function_call_output", "call_id": {"x": 1}, "output": "ok"}]), "input[0].call_id"),
    ];
    for (items, param) in bad_inputs {
        let err = expect_err(input_messages(&json!({"input": items}), false));
        assert_eq!(err.param.as_deref(), Some(param));
    }
    let bad_tools: Vec<(Value, &str)> = vec![
        (json!([{"type": "function", "name": "f", "description": 123}]), "tools[0].description"),
        (json!([{"type": "custom", "name": "c", "description": ["x"]}]), "tools[0].description"),
        (json!([{"type": "custom", "name": "c", "format": {"type": "grammar", "definition": 5}}]), "tools[0].format"),
        (json!([{"type": "namespace", "name": 7, "tools": []}]), "tools[0].name"),
        (json!([{"type": "namespace", "name": "", "tools": []}]), "tools[0].name"),
        (json!([{"type": "namespace", "name": "ns", "description": 9, "tools": []}]), "tools[0].description"),
        (json!([{"type": "namespace", "name": "ns", "tools": "bad"}]), "tools[0].tools"),
    ];
    for (tools, param) in bad_tools {
        let err = expect_err(request_tools(&json!({"tools": tools})));
        assert_eq!(err.param.as_deref(), Some(param));
    }
    // order_tool_results tolerates unhashable _call_id values defensively
    let mut msgs = vec![
        json!({"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "f", "arguments": {}}, "_call_id": ["a"]}]}),
        json!({"role": "tool", "content": "r", "_call_id": {"k": 1}}),
    ];
    order_tool_results(&mut msgs);
    assert_eq!(msgs[1]["content"], json!("r"));
}

// ------------------------------------------------------------------ streaming (output side)

#[test]
fn collect_tracks_the_latest_response() {
    let mut asm = Assembler::new(&json!({"input": "hi"}), "basalt", 4, HashMap::new(), false, None);
    let mut evts = asm.start();
    evts.extend(asm.feed(&Event::content("partial".to_string())));
    let res = collect(&evts);
    assert!(res.is_some());
    assert_eq!(res.unwrap()["status"], json!("in_progress"));
    assert!(collect(&[]).is_none());
}

#[test]
fn in_progress_and_failed_flush_buffered_deltas() {
    let req = json!({"input": "hi"});
    let mut asm = Assembler::new(&req, "basalt", 4, HashMap::new(), true, Some("resp_flush"));
    asm.start();
    asm.feed(&Event::reasoning("step ".to_string()));
    asm.feed(&Event::reasoning("1".to_string()));
    let mid_r = asm.in_progress()["response"]["output"].clone();
    assert_eq!(mid_r[0]["content"][0]["text"], json!("step 1"));
    assert_eq!(mid_r[0]["summary"], json!([]));
    asm.feed(&Event::reasoning(" + 2".to_string()));
    let mid_r2 = asm.in_progress()["response"]["output"].clone();
    assert_eq!(mid_r2[0]["content"][0]["text"], json!("step 1 + 2"));

    asm.feed(&Event::content("Hello".to_string()));
    asm.feed(&Event::content(" 世界".to_string()));
    let mid_c = asm.in_progress()["response"]["output"].clone();
    assert_eq!(mid_c[1]["content"][0]["text"], json!("Hello 世界"));
    asm.feed(&Event::content("!".to_string()));

    let call = ToolCall {
        name: "read".to_string(),
        arguments: json!({"path": "a.txt"}).as_object().unwrap().clone(),
        id: "c1".to_string(),
    };
    asm.feed(&Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
    asm.feed(&Event::with_call(EventKind::ToolArgs, "{\"path\":".to_string(), Some(call.clone())));
    let mid_t = asm.in_progress()["response"]["output"].clone();
    assert_eq!(mid_t[2]["arguments"], json!("{\"path\":"));
    asm.feed(&Event::with_call(EventKind::ToolArgs, "\"a.txt\"}".to_string(), Some(call.clone())));
    asm.feed(&Event::with_call(EventKind::ToolCall, String::new(), Some(call.clone())));

    let done_evs = asm.finish(&json!({"finish": "stop", "completion_tokens": 10}));
    let final_response = &done_evs[done_evs.len() - 1]["response"];
    assert_eq!(final_response["output"][0]["content"][0]["text"], json!("step 1 + 2"));
    assert!(final_response["output"][0]["encrypted_content"]
        .as_str()
        .unwrap()
        .starts_with(ENCRYPTED_PREFIX));
    assert_eq!(final_response["output"][1]["content"][0]["text"], json!("Hello 世界!"));
    assert_eq!(final_response["output"][2]["arguments"], json!("{\"path\":\"a.txt\"}"));

    let mut asm_fail = Assembler::new(&req, "basalt", 4, HashMap::new(), false, Some("resp_fail"));
    asm_fail.start();
    asm_fail.feed(&Event::content("partial ".to_string()));
    asm_fail.feed(&Event::content("text".to_string()));
    let failed_ev = asm_fail.failed("engine error", "server_error");
    assert_eq!(failed_ev["response"]["status"], json!("failed"));
    assert_eq!(failed_ev["response"]["output"][0]["status"], json!("incomplete"));
    assert_eq!(failed_ev["response"]["output"][0]["content"][0]["text"], json!("partial text"));
}

#[test]
fn summary_channel_carries_the_thinking_and_its_logprobs_alone() {
    let mut asm = Assembler::new(
        &json!({"input": "hi", "reasoning": {"summary": "auto"}, "_logprobs": 0}),
        "basalt",
        4,
        HashMap::new(),
        true,
        Some("resp_sum"),
    );
    let mut evs = asm.start();
    for tok in ["step ", "1"] {
        asm.logprob("reasoning", lp(tok), None);
        evs.extend(asm.feed(&Event::reasoning(tok.to_string())));
    }
    let mid = asm.in_progress()["response"]["output"][0].clone();
    assert_eq!(mid["summary"], json!([{"type": "summary_text", "text": "step 1"}]));
    assert!(mid.get("content").is_none());
    asm.logprob("reasoning", lp("</think>"), None);
    evs.extend(asm.feed(&Event::content("ok".to_string())));
    evs.extend(asm.finish(&json!({"finish": "stop", "completion_tokens": 4})));
    assert!(!evs.iter().any(|e| e["type"].as_str().unwrap_or("").starts_with("response.reasoning_text")));
    let deltas: Vec<Value> = evs
        .iter()
        .filter(|e| e["type"] == json!("response.reasoning_summary_text.delta"))
        .cloned()
        .collect();
    let delta_texts: Vec<Value> = deltas.iter().map(|e| e["delta"].clone()).collect();
    assert_eq!(delta_texts, vec![json!("step "), json!("1"), json!("")]);
    let lp_tokens: Vec<Vec<Value>> = deltas
        .iter()
        .map(|e| {
            e["logprobs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["token"].clone())
                .collect()
        })
        .collect();
    assert_eq!(lp_tokens, vec![vec![json!("step ")], vec![json!("1")], vec![json!("</think>")]]);
    let rs = evs[evs.len() - 1]["response"]["output"][0].clone();
    assert_eq!(rs["summary"], json!([{"type": "summary_text", "text": "step 1"}]));
    assert!(rs.get("content").is_none());
    assert_eq!(rs["logprobs"].as_array().unwrap().len(), 3);
    let msgs = input_messages(
        &json!({"input": [
            {"role": "user", "content": "hi"},
            rs,
            {"role": "assistant", "content": "ok"}]}),
        false,
    )
    .unwrap();
    assert_eq!(msgs[1]["reasoning_content"], json!("step 1"));
}

#[test]
fn long_streams_and_multi_call_logprobs() {
    let mut asm = Assembler::new(&json!({"input": "hi", "_logprobs": 0}), "basalt", 8, HashMap::new(), false, Some("resp_long"));
    let mut evs = asm.start();
    let n_r = 2000;
    let n_c = 2000;
    for i in 0..n_r {
        let tok = format!("r{}", i % 10);
        asm.logprob("reasoning", lp(&tok), None);
        evs.extend(asm.feed(&Event::reasoning(tok)));
    }
    for i in 0..n_c {
        let tok = format!("c{}", i % 10);
        asm.logprob("content", lp(&tok), None);
        evs.extend(asm.feed(&Event::content(tok)));
    }
    let n_calls = 12;
    for ci in 0..n_calls {
        let call = ToolCall {
            name: format!("fn_{ci}"),
            arguments: Map::new(),
            id: format!("call_{ci}"),
        };
        evs.extend(asm.feed(&Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone()))));
        let mut pieces: Vec<String> = vec!["{\"k\":\"".to_string()];
        for _ in 0..20 {
            pieces.push(format!("v{ci}"));
        }
        pieces.push("\"}".to_string());
        for piece in &pieces {
            asm.logprob("tool", lp(piece), Some(ci));
            evs.extend(asm.feed(&Event::with_call(EventKind::ToolArgs, piece.clone(), Some(call.clone()))));
        }
        asm.logprob("tool", lp("end"), Some(ci));
        evs.extend(asm.feed(&Event::with_call(EventKind::ToolCall, String::new(), Some(call.clone()))));
    }
    evs.extend(asm.finish(&json!({"finish": "stop", "completion_tokens": n_r + n_c + n_calls * 23})));
    let seqs: Vec<i64> = evs.iter().map(|e| e["sequence_number"].as_i64().unwrap()).collect();
    assert_eq!(seqs, (0..seqs.len() as i64).collect::<Vec<i64>>());
    let n_reasoning_deltas = evs
        .iter()
        .filter(|e| e["type"] == json!("response.reasoning_text.delta"))
        .count();
    assert_eq!(n_reasoning_deltas, n_r);
    assert!(!evs.iter().any(|e| e["type"].as_str().unwrap_or("").starts_with("response.reasoning_summary")));
    let out = evs[evs.len() - 1]["response"]["output"].as_array().unwrap().clone();
    assert_eq!(out.len(), 2 + n_calls);
    let expected_r: String = (0..n_r).map(|i| format!("r{}", i % 10)).collect();
    assert_eq!(out[0]["content"][0]["text"], json!(expected_r));
    assert_eq!(out[0]["summary"], json!([]));
    assert_eq!(out[0]["logprobs"].as_array().unwrap().len(), n_r);
    let expected_c: String = (0..n_c).map(|i| format!("c{}", i % 10)).collect();
    assert_eq!(out[1]["content"][0]["text"], json!(expected_c));
    assert_eq!(out[1]["content"][0]["logprobs"].as_array().unwrap().len(), n_c);
    for ci in 0..n_calls {
        let item = &out[2 + ci];
        let expected_args = format!("{{\"k\":\"{}\"}}", format!("v{ci}").repeat(20));
        assert_eq!(item["arguments"], json!(expected_args));
        assert_eq!(item["logprobs"].as_array().unwrap().len(), 23);
        assert_eq!(item["logprobs"].as_array().unwrap().last().unwrap()["token"], json!("end"));
    }
}

// ------------------------------------------------------------------ request validation

#[test]
fn errors_use_the_responses_format() {
    let cases: Vec<(Value, &str)> = vec![
        (json!({"model": "basalt"}), "input"),
        (json!({"model": "basalt", "input": "x", "previous_response_id": "r"}), "previous_response_id"),
        (json!({"model": "basalt", "input": "x", "reasoning": {"effort": "huge"}}), "reasoning.effort"),
        (
            json!({"model": "basalt", "input": [{"role": "user", "content": [{"type": "input_text", "text": 5}]}]}),
            "input[0].content[0].text",
        ),
        (json!({"model": "basalt", "input": [{"type": "function_call", "name": "f", "call_id": ["x"]}]}), "input[0].call_id"),
        (
            json!({"model": "basalt", "input": "x", "tools": [{"type": "namespace", "name": "ns", "tools": 3}]}),
            "tools[0].tools",
        ),
    ];
    for (body, param) in cases {
        let err = expect_err(validate_request(&body));
        // the error body carries exactly message/type/param/code
        let error = err.body()["error"].as_object().unwrap().clone();
        let mut keys: Vec<&str> = error.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, vec!["code", "message", "param", "type"]);
        assert_eq!(err.body()["error"]["type"], json!("invalid_request_error"));
        assert_eq!(err.body()["error"]["param"], json!(param));
    }
}

#[test]
fn error_body_uses_the_responses_format() {
    assert_eq!(
        ResponseError::new("boom", Some("a.param"), Some("some_code")).body(),
        json!({"error": {"message": "boom", "type": "invalid_request_error", "param": "a.param", "code": "some_code"}})
    );
    assert_eq!(
        ResponseError::new("boom", None, None).body(),
        json!({"error": {"message": "boom", "type": "invalid_request_error", "param": null, "code": null}})
    );
}

#[test]
fn check_request_refuses_unsupported_and_bad_fields() {
    for (key, value) in [
        ("previous_response_id", json!("r")),
        ("conversation", json!("c")),
        ("background", json!(true)),
        ("prompt", json!("p")),
    ] {
        let mut body = json!({});
        body.as_object_mut().unwrap().insert(key.to_string(), value);
        let err = expect_err(check_request(&body));
        assert_eq!(err.param.as_deref(), Some(key));
        assert_eq!(err.code.as_deref(), Some("unsupported_parameter"));
    }
    for bad in [json!(0), json!(-1), json!(true), json!(1.5), json!("5")] {
        let err = expect_err(check_request(&json!({"max_output_tokens": bad})));
        assert_eq!(err.param.as_deref(), Some("max_output_tokens"));
    }
    assert!(check_request(&json!({"max_output_tokens": 5})).is_ok());
    let err = expect_err(check_request(&json!({"reasoning": "x"})));
    assert_eq!(err.param.as_deref(), Some("reasoning"));
    let err = expect_err(check_request(&json!({"reasoning": {"summary": "verbose"}})));
    assert_eq!(err.param.as_deref(), Some("reasoning.summary"));
    for good in ["auto", "concise", "detailed", "none"] {
        assert!(check_request(&json!({"reasoning": {"summary": good}})).is_ok());
    }
    assert!(check_request(&json!({"model": "basalt", "input": "hi"})).is_ok());
}

#[test]
fn foreign_compaction_requires_a_readable_conversation() {
    for kind in ["compaction", "context_compaction"] {
        for instructions in [None, Some("Continue the previous task.")] {
            let mut body = json!({"input": [{"type": kind, "encrypted_content": "opaque-provider-history"}]});
            if let Some(ins) = instructions {
                body.as_object_mut().unwrap().insert("instructions".to_string(), json!(ins));
            }
            let err = expect_err(input_messages(&body, false));
            assert_eq!(err.param.as_deref(), Some("input"));
            assert!(err.message.contains("resend readable history or send a new message"));
            assert!(err.message.contains("compaction history"));
        }
    }
}

// ------------------------------------------------------------------------------------------------ route tests

/// The handler-level mirrors: the prepare phase's validations, the hosted-tools warning's
/// bookkeeping, and the error mappings the `/v1/responses` route answers with. The Python
/// equivalents are the HTTP-level tests in `serve/tests/test_responses.py` (its `Server`
/// class), whose requests these drive through the same code the route runs.
#[cfg(test)]
mod route_tests {
use super::*;

fn state() -> Arc<AppState> {
    Arc::new(AppState {
        models: vec![crate::ModelInfo {
            name: "m".into(),
        }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: vec![],
        router: crate::router::Router::new(Vec::new(), crate::router::RouterConfig::default())
            .expect("an empty router builds"),
        grammar: crate::GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        logs: Arc::new(crate::logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// The response as its status and parsed body.
async fn split(response: Response) -> (StatusCode, Value) {
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

/// A minimal unit for the prepare-phase tests: the validation half reads the model's forced
/// opening and format kwargs off it, both of which default to empty, so the defaults carry it.
struct TestUnit;

impl RouterUnit for TestUnit {
    fn model(&self) -> String {
        "m".to_string()
    }
    fn gpu_indices(&self) -> Option<Vec<i64>> {
        None
    }
    fn gpu_index(&self) -> Option<i64> {
        None
    }
    fn vision_card(&self) -> Option<i64> {
        None
    }
    fn reading(&self) -> usize {
        0
    }
    fn expected_slots(&self) -> Option<usize> {
        None
    }
    fn batch(&self) -> usize {
        0
    }
    fn load(&self) -> Result<(), ServerFailure> {
        Ok(())
    }
    fn stop(&self) {}
}

fn test_unit() -> Arc<dyn RouterUnit> {
    Arc::new(TestUnit)
}

#[test]
fn the_hosted_tools_warning_is_once_per_name_and_bounded() {
    let mut noted = HostedNoted::default();
    // A fresh name logs once; a repeat stays quiet.
    assert_eq!(
        noted.note(&["web_search".to_string()]),
        vec!["web_search".to_string()]
    );
    assert!(noted.note(&["web_search".to_string()]).is_empty());
    // Unknown names log cleaned, and the tracker stops logging at its bound. One slot is
    // already taken by the hosted name, so HOSTED_TOOLS_NOTED_MAX - 1 more log.
    let unknown: Vec<String> = (0..(HOSTED_TOOLS_NOTED_MAX + 5))
        .map(|i| format!("weird/tool {i}"))
        .collect();
    let logged = noted.note(&unknown);
    assert_eq!(logged.len(), HOSTED_TOOLS_NOTED_MAX - 1);
    // Past the bound, even never-noted names log nothing.
    let more: Vec<String> = (HOSTED_TOOLS_NOTED_MAX..HOSTED_TOOLS_NOTED_MAX + 3)
        .map(|i| format!("other {i}"))
        .collect();
    assert!(noted.note(&more).is_empty());
}

#[test]
fn compaction_items_are_what_the_warning_names() {
    assert!(carries_compaction(Some(&json!([
        {"type": "compaction"},
        {"type": "message"}
    ]))));
    assert!(carries_compaction(Some(&json!([{"type": "context_compaction"}]))));
    assert!(!carries_compaction(Some(&json!([{"type": "message"}]))));
    assert!(!carries_compaction(None));
    // A part that is not an object reads as carrying nothing, where Python's `item.get`
    // would raise — the documented deviation.
    assert!(!carries_compaction(Some(&json!("compaction"))));
}

#[tokio::test]
async fn a_prepare_failure_names_input_and_context() {
    let (status, body) = split(prepare_error("too long for the context".into())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "input");
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    let (status, body) = split(prepare_error("something else went wrong".into())).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "input");
    assert!(body["error"]["code"].is_null());
}

#[test]
fn the_prepare_phase_resolves_the_request() {
    let state = state();
    let unit = test_unit();
    // An explicit cap rides as the request's own.
    let req = json!({"model": "m", "input": "hello", "max_output_tokens": 7});
    let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
    assert_eq!(prepared.requested, 7);
    assert!(!prepared.stream);
    // Without a cap the request leaves it to the server: the rest of the context.
    let req = json!({"model": "m", "input": "hello"});
    let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
    assert_eq!(prepared.requested, 0);
    // The valid stops ride the sampling, where the run's StopMatcher cuts the answer.
    let req = json!({"model": "m", "input": "hello", "stop": ["END"]});
    let prepared = prepare_responses(&state, &unit, &req).expect("prepare");
    assert_eq!(prepared.sampling.get("stop"), Some(&json!(["END"])));
}

#[tokio::test]
async fn a_bad_tool_choice_is_a_400_naming_tool_choice() {
    let state = state();
    let unit = test_unit();
    let req = json!({"model": "m", "input": "hi",
                     "tools": [{"type": "function", "name": "lookup", "parameters": {}}],
                     "tool_choice": {"type": "function", "name": "missing"}});
    let response = match prepare_responses(&state, &unit, &req) {
        Ok(_) => panic!("an unknown tool_choice should be refused"),
        Err(response) => response,
    };
    let (status, body) = split(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"]["param"], "tool_choice");
}
}

#[test]
fn unreadable_agent_history_requires_a_readable_conversation() {
    let history = json!({"type": "agent_message",
                         "content": [{"type": "encrypted_content", "encrypted_content": "foreign"}]});
    let err = expect_err(input_messages(&json!({"input": [history]}), false));
    assert_eq!(err.param.as_deref(), Some("input"));
    assert!(err.message.contains("resend readable history or send a new message"));
    assert!(err.message.contains("inter-agent history"));
}
