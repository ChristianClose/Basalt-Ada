#[allow(unused_imports)]
use super::*;

// ============================================================
// Main encoding
// ============================================================

/// Python's `_drop_thinking_messages`: drop `reasoning_content` and non-essential messages before the last
/// user message.
pub(super) fn drop_thinking_messages(messages: &[Value]) -> Vec<Value> {
    let last_user_idx = find_last_user_index(messages);
    let mut result = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        let role = field_str(msg, "role");
        let keep = matches!(role, "user" | "system" | "tool" | "latest_reminder" | "direct_search_results")
            || idx as i64 >= last_user_idx;
        if keep {
            result.push(msg.clone());
        } else if role == "assistant" {
            let mut m = msg.clone();
            if let Some(map) = m.as_object_mut() {
                map.shift_remove("reasoning_content");
            }
            result.push(m);
        }
    }
    result
}

/// Python's `_encode_messages_text`: encode preprocessed (text-only) messages.
pub(super) fn encode_messages_text(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    add_default_bos_token: bool,
    reasoning_effort: Option<&Value>,
) -> Result<String, String> {
    let mut full: Vec<Value> = context.to_vec();
    full.extend_from_slice(messages);
    let mut prompt = if add_default_bos_token && context.is_empty() {
        BOS_TOKEN.to_string()
    } else {
        String::new()
    };
    let mut effective_drop_thinking = drop_thinking;
    if full.iter().any(|m| m.get("tools").map(py_truthy).unwrap_or(false)) {
        effective_drop_thinking = false;
    }
    let num_to_render: usize;
    let context_len: i64;
    let last_user_idx: i64;
    if thinking_mode == "thinking" && effective_drop_thinking {
        full = drop_thinking_messages(&full);
        let rendered = full.len() as i64 - drop_thinking_messages(context).len() as i64;
        num_to_render = rendered.max(0) as usize;
        context_len = full.len() as i64 - rendered;
        last_user_idx = find_last_user_index(&full);
    } else {
        num_to_render = messages.len();
        context_len = context.len() as i64;
        last_user_idx = -1;
    }
    for idx in 0..num_to_render {
        prompt.push_str(&render_message(
            idx as i64 + context_len,
            &full,
            thinking_mode,
            effective_drop_thinking,
            reasoning_effort,
            Some(last_user_idx),
        )?);
    }
    Ok(prompt)
}

/// The result of [`encode_messages`] with `return_multi_modal_data`.
pub struct MultiModalEncode {
    pub prompt: String,
    pub images: Vec<Value>,
}

/// Python's `encode_messages`: encode text or multimodal messages. `context` is an empty slice for none.
pub(super) fn encode_inner(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    add_default_bos_token: bool,
    reasoning_effort: Option<&Value>,
    return_multi_modal_data: bool,
) -> Result<MultiModalEncode, String> {
    // Validate before merging can discard message-level textual fields.
    for msg in context.iter().chain(messages.iter()) {
        validate_no_image_sp_tokens(msg)?;
    }
    // Collect images only after tool results are in their final prompt order.
    let merged_context = merge_tool_messages(context);
    let mut merged_messages = merge_tool_messages(messages);
    let combined = sort_tool_results_by_call_order(
        merged_context.iter().cloned().chain(merged_messages.iter().cloned()).collect(),
    );
    merged_messages = combined[merged_context.len()..].to_vec();
    let (processed_context, _) = process_owned_images(merged_context)?;
    let (processed_messages, images) = process_owned_images(merged_messages)?;
    let prompt = encode_messages_text(
        &processed_messages,
        thinking_mode,
        &processed_context,
        drop_thinking,
        add_default_bos_token,
        reasoning_effort,
    )?;
    Ok(MultiModalEncode {
        prompt,
        images: if return_multi_modal_data { images } else { Vec::new() },
    })
}

/// Python's `encode_messages` (text-only): the prompt string.
pub fn encode_messages(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
) -> Result<String, String> {
    encode_inner(messages, thinking_mode, context, drop_thinking, true, reasoning_effort, false)
        .map(|encoded| encoded.prompt)
}

/// Python's `encode_messages(..., return_multi_modal_data=True)`: the prompt and the image records.
pub fn encode_messages_multimodal(
    messages: &[Value],
    thinking_mode: &str,
    context: &[Value],
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
) -> Result<MultiModalEncode, String> {
    encode_inner(messages, thinking_mode, context, drop_thinking, true, reasoning_effort, true)
}

// ============================================================
// Parsing (decoding model output)
// ============================================================

/// Python's `parse_tool_calls`: parse DSML tool calls from text starting at `index`. Returns
/// `(new_index, last_stop_token, tool_calls)`.
///
/// The repeated `stop_token` assignments mirror the Python streaming parser (every read reassigns it, and the
/// loop conditions test it); a few intermediate values are overwritten before being read, hence the allow.
#[allow(unused_assignments)]
pub fn parse_tool_calls(index: usize, text: &str) -> Result<(usize, String, Vec<Value>), String> {
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut stop_token = String::new();
    let tool_calls_end_token = format!("</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>");
    let tool_call_start_token = format!("<{DSML_TOKEN}{TOOL_CALL_TAG_NAME}");
    // Python's `tool_call_end_token` carries no trailing `>`: the `>` that closes an invoke is left for the
    // next read, which is exactly what makes the separator check (a `>` followed by a newline) pass on the
    // following iteration.
    let tool_call_end_token = format!("</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}");
    let tool_parameter_start_token = format!("<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}");
    let tool_parameter_end_token = format!("/{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}");

    let mut index = index;
    while index < text.len() {
        let (next, between, stopped) = read_until_stop(
            index,
            text,
            &[tool_call_start_token.as_str(), tool_calls_end_token.as_str()],
        );
        index = next;
        stop_token = stopped;
        if between != ">\n" {
            return Err(format!("Tool call format error: expected '>\\n' but got '{between}'"));
        }
        if stop_token == tool_calls_end_token {
            break;
        }
        if stop_token.is_empty() {
            return Err("Missing special token in tool calls".to_string());
        }
        let (next, tool_name_content, stopped) = read_until_stop(
            index,
            text,
            &[tool_parameter_start_token.as_str(), tool_call_end_token.as_str()],
        );
        index = next;
        stop_token = stopped;
        let tool_name = {
            static NAME_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
                // `^\s*name="(.*?)">\n$` with DOTALL. Python's `$` also matches immediately before a single
                // trailing newline (an invoke with empty arguments renders `">\n\n"`); the regex crate's `$` is
                // an absolute end, so allow one optional extra newline and anchor to `\z`.
                regex::Regex::new(r#"(?s)^\s*name="(.*?)">\n\n?\z"#).unwrap()
            });
            let found: Vec<&str> = NAME_RE
                .captures(tool_name_content.as_str())
                .map(|c| vec![c.get(1).map(|m| m.as_str()).unwrap_or("")])
                .unwrap_or_default();
            if found.len() != 1 {
                return Err(format!("Tool name format error: '{tool_name_content}'"));
            }
            found[0].to_string()
        };
        let mut tool_args: Vec<(String, String, String)> = Vec::new();
        while stop_token == tool_parameter_start_token {
            let (next, param_content, stopped) =
                read_until_stop(index, text, &[tool_parameter_end_token.as_str()]);
            index = next;
            stop_token = stopped;
            let (param_name, string, param_value) = {
                static PARAM_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
                    // `^ name="(.*?)" string="(true|false)">(.*?)<$` with DOTALL.
                    regex::Regex::new(r#"(?s)^ name="(.*?)" string="(true|false)">(.*?)<$"#).unwrap()
                });
                let caps = PARAM_RE.captures(param_content.as_str());
                let caps = match caps {
                    Some(c) => c,
                    None => return Err(format!("Parameter format error: '{param_content}'")),
                };
                (
                    caps.get(1).map(|m| m.as_str()).unwrap_or("").to_string(),
                    caps.get(2).map(|m| m.as_str()).unwrap_or("").to_string(),
                    caps.get(3).map(|m| m.as_str()).unwrap_or("").to_string(),
                )
            };
            if tool_args.iter().any(|(n, _, _)| *n == param_name) {
                return Err(format!("Duplicate parameter name: '{param_name}'"));
            }
            tool_args.push((param_name, param_value, string));
            let (next, content, stopped) = read_until_stop(
                index,
                text,
                &[tool_parameter_start_token.as_str(), tool_call_end_token.as_str()],
            );
            index = next;
            stop_token = stopped;
            if content != ">\n" {
                return Err(format!("Parameter format error: expected '>\\n' but got '{content}'"));
            }
        }
        tool_calls.push(decode_dsml_to_arguments(&tool_name, &tool_args)?);
    }
    Ok((index, stop_token, tool_calls))
}

/// Python's `parse_message_from_completion_text`: a model completion into a structured assistant message.
///
/// The `summary_content`/`stop_token` initializations and the intermediate `stop_token` assignments mirror the
/// Python streaming parser; a few are overwritten before being read, hence the allow.
#[allow(unused_assignments)]
pub fn parse_message_from_completion_text(text: &str, thinking_mode: &str) -> Value {
    let mut summary_content = String::new();
    let mut reasoning_content = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut index = 0usize;
    let mut stop_token = String::new();
    let tool_calls_start_token = format!("\n\n<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}");

    let is_thinking = thinking_mode == "thinking";
    let mut is_tool_calling = false;

    if is_thinking {
        let (next, delta, stopped) =
            read_until_stop(index, text, &[THINKING_END, tool_calls_start_token.as_str()]);
        index = next;
        reasoning_content = delta;
        stop_token = stopped;
        assert_eq!(stop_token, THINKING_END, "Invalid thinking format: missing </think>");
    }

    let (next, delta, stopped) =
        read_until_stop(index, text, &[EOS_TOKEN, tool_calls_start_token.as_str()]);
    index = next;
    summary_content = delta;
    stop_token = stopped;
    if stop_token == tool_calls_start_token {
        is_tool_calling = true;
    } else {
        assert_eq!(stop_token, EOS_TOKEN, "Invalid format: missing EOS token");
    }

    if is_tool_calling {
        let (next, stopped, calls) = parse_tool_calls(index, text).unwrap_or_else(|e| panic!("{e}"));
        index = next;
        stop_token = stopped;
        tool_calls = calls;

        let (next, tool_ends, stopped) = read_until_stop(index, text, &[EOS_TOKEN]);
        index = next;
        stop_token = stopped;
        assert!(tool_ends.is_empty(), "Unexpected content after tool calls");
    }

    assert_eq!(text.len(), index, "Unexpected content at end");
    assert!(
        stop_token == EOS_TOKEN || stop_token.is_empty(),
        "Unexpected content at end"
    );

    for sp_token in [BOS_TOKEN, EOS_TOKEN, THINKING_START, THINKING_END, DSML_TOKEN] {
        assert!(
            !summary_content.contains(sp_token) && !reasoning_content.contains(sp_token),
            "Unexpected special token '{sp_token}' in content"
        );
    }

    json!({
        "role": "assistant",
        "content": summary_content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls_to_openai_format(&tool_calls),
    })
}


// ============================================================
// Tests (mirror serve/tests/test_deepseek41_encoding.py)
// ============================================================
