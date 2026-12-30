use super::*;

/// Mirror `ToolHistory.test_turn_boundary_is_not_rescanned_for_each_result`.
///
/// Documented deviation: Python spies on `find_last_user_index` via `unittest.mock.patch(..., wraps=…)`;
/// the Rust port exposes the same count through the thread-local seam [`reset_find_call_count`] /
/// [`find_call_count`] that `find_last_user_index` increments itself.
#[test]
fn test_turn_boundary_is_not_rescanned_for_each_result() {
    let mut history: Vec<Value> = vec![json!({"role": "user", "content": "start"})];
    for i in 0..32 {
        history.push(json!({"role": "assistant", "content": i.to_string(), "reasoning_content": "plan"}));
        history.push(json!({"role": "tool", "content": "result"}));
    }
    for (mode, drop) in [("thinking", true), ("thinking", false), ("chat", true)] {
        reset_find_call_count();
        let prompt = encode_messages(&history, mode, &[], drop, None).expect("encode_messages");
        let calls = find_call_count();
        if mode == "thinking" && drop {
            assert!(calls <= 3, "{mode}/{drop}: find_last_user_index ran {calls} times, want <= 3");
        } else {
            assert_eq!(calls, 0, "{mode}/{drop}: find_last_user_index must not run");
        }
        let want_plans = if mode == "thinking" { 32 } else { 0 };
        assert_eq!(prompt.matches("plan").count(), want_plans, "{mode}/{drop}");
        assert_eq!(prompt.matches("result</tool_result>").count(), 32, "{mode}/{drop}");
    }
}

/// Mirror `ToolHistory.test_render_uses_filtered_context_and_mid_system_boundary`.
#[test]
fn test_render_uses_filtered_context_and_mid_system_boundary() {
    let context = vec![json!({"role": "user", "content": "first"})];
    let messages = vec![
        json!({"role": "assistant", "content": "old", "reasoning_content": "omit"}),
        json!({"role": "system", "content": "next"}),
        json!({"role": "assistant", "content": "new", "reasoning_content": "retain"}),
        json!({"role": "tool", "content": "result"}),
    ];
    let mut combined = context.clone();
    combined.extend_from_slice(&messages);
    let full = merge_tool_messages(&combined);
    let mut expected = String::new();
    for i in 1..full.len() as i64 {
        // Python `render_message(i, full, "thinking")`: drop_thinking=True, effort=None, last_user_idx=None.
        expected.push_str(&render_message(i, &full, "thinking", true, None, None).expect("render_message"));
    }
    assert!(expected.contains("retain"));
    assert!(!expected.contains("omit"));
    assert_eq!(
        encode_messages(&messages, "thinking", &context, true, None).expect("encode_messages"),
        expected
    );
}

/// Mirror `ToolHistory.test_repeated_encoding_keeps_caller_blocks_and_media_independent`.
#[test]
fn test_repeated_encoding_keeps_caller_blocks_and_media_independent() {
    let image = json!({"type": "image", "source": {"type": "base64", "data": "abc"}});
    let messages = vec![
        json!({"role": "user", "content": [{"type": "text", "text": "start"}]}),
        json!({"role": "tool", "content": [image]}),
    ];
    let original = messages.clone();
    let mut mm = encode_messages_multimodal(&messages, "chat", &[], false, None).expect("encode_messages");
    let prompt = mm.prompt.clone();
    mm.images[0]["source"]["data"] = json!("changed");
    assert_eq!(messages, original, "returned media must not alias the caller's blocks");
    assert_eq!(encode_messages(&messages, "chat", &[], true, None).expect("encode_messages"), prompt);
    let tool_msg = messages[1].clone();
    let (_msgs, mut images) = process_image_messages(&[tool_msg]).expect("process_image_messages");
    images[0]["source"]["data"] = json!("changed");
    assert_eq!(messages, original, "process_image_messages must not touch the caller's blocks");
}

/// Encoder-level round-trip: what [`encode_messages`] writes, [`parse_message_from_completion_text`]
/// reads back. The full Python mirror (`test_matches_the_encoders_own_parser`) additionally feeds the
/// completion through `DeepseekParser`; that half lives in the `deepseek41` dialect tests. This pins the
/// encoder's own parse side — DSML tool calls with empty and multi-parameter arguments included.
#[test]
fn test_completion_round_trips_through_the_parsers_own_reader() {
    let assistant = json!({"role": "assistant", "content": "Looking.", "reasoning_content": "hmm",
        "tool_calls": [
            {"function": {"name": "f", "arguments": {"a": "x\ny", "b": [1, {"c": null}], "d": 2.5}}},
            {"function": {"name": "g", "arguments": {}}}
        ]});
    let messages = vec![json!({"role": "user", "content": "q"}), assistant];
    let text = encode_messages(&messages, "thinking", &[], false, None).expect("encode_messages");
    let marker = format!("{ASSISTANT_SP}{THINKING_START}");
    let start = text.find(&marker).expect("assistant think marker") + marker.len();
    let parsed = parse_message_from_completion_text(&text[start..], "thinking");
    assert_eq!(parsed["reasoning_content"], json!("hmm"));
    assert_eq!(parsed["content"], json!("Looking."));
    let calls = parsed["tool_calls"].as_array().expect("tool_calls array");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], json!("f"));
    assert_eq!(calls[1]["function"]["name"], json!("g"));
    let f_args: Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().expect("f arguments")).unwrap();
    assert_eq!(f_args["a"], json!("x\ny"));
    assert_eq!(f_args["b"], json!([1, {"c": null}]));
    assert_eq!(f_args["d"], json!(2.5));
    let g_args: Value =
        serde_json::from_str(calls[1]["function"]["arguments"].as_str().expect("g arguments")).unwrap();
    assert_eq!(g_args, json!({}));
}

/// [`parse_tool_calls`] reads a DSML calls block directly (the index points just past the block opener,
/// exactly as `parse_message_from_completion_text` calls it). Pins the empty-`tool_call_end_token` fix:
/// the `>` that closes an invoke is left for the next read, so the `">\n"` separator checks pass.
#[test]
fn test_parse_tool_calls_reads_dsml_invokes() {
    let text = format!(
        ">\n<{d}{inv} name=\"get_weather\">\n<{d}{par} name=\"city\" string=\"true\">NYC</{d}{par}>\n</{d}{inv}>\n</{d}{calls}>",
        d = DSML_TOKEN,
        inv = TOOL_CALL_TAG_NAME,
        par = TOOL_PARAMETER_TAG_NAME,
        calls = TOOL_CALLS_BLOCK_NAME,
    );
    let (next, stop, calls) = parse_tool_calls(0, &text).expect("parse_tool_calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["name"], json!("get_weather"));
    let args: Value = serde_json::from_str(calls[0]["arguments"].as_str().expect("arguments")).unwrap();
    assert_eq!(args, json!({"city": "NYC"}));
    assert_eq!(stop, format!("</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>"));
    assert_eq!(next, text.len());
}
