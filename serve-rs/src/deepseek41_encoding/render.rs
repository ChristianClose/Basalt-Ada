#[allow(unused_imports)]
use super::*;

// ============================================================
// Reasoning effort rendering
// ============================================================

/// Python's `render_reasoning_effort`: the V4.1 numeric reasoning effort prefix (thinking mode, index 0 only).
pub fn render_reasoning_effort(index: i64, thinking_mode: &str, effort: Option<&Value>) -> Result<String, String> {
    let effort = match effort {
        None => Value::String(DEFAULT_REASONING_EFFORT.to_string()),
        Some(v) => v.clone(),
    };
    let is_int = effort.as_i64().is_some() && !effort.is_boolean();
    let int_in_range = is_int && {
        let n = effort.as_i64().unwrap();
        (1..=100).contains(&n)
    };
    let is_word = matches!(&effort, Value::String(s) if REASONING_EFFORT_MAPPINGS.iter().any(|(w, _)| w == s));
    if !(int_in_range || is_word) {
        let shown = value_text(&effort);
        let words: Vec<&str> = REASONING_EFFORT_MAPPINGS.iter().map(|(w, _)| *w).collect();
        return Err(format!(
            "Invalid reasoning effort for deepseek_v41: {shown}, should be int within [1,100] or {words:?}"
        ));
    }
    let budget = match &effort {
        Value::String(s) => REASONING_EFFORT_MAPPINGS
            .iter()
            .find(|(w, _)| w == s)
            .map(|(_, b)| *b)
            .unwrap_or(75),
        other => other.as_i64().unwrap_or(75),
    };
    if index == 0 && thinking_mode == "thinking" {
        Ok(format!(
            "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ))
    } else {
        Ok(String::new())
    }
}

// ============================================================
// Tools rendering
// ============================================================

/// Python's `TOOLS_TEMPLATE` (the `{placeholder}` fields are substituted by [`render_tools`]).
pub const TOOLS_TEMPLATE: &str = "## Tools\n\nYou have access to a set of tools to help answer the user's \
question. You can invoke tools by writing a \"<{dsml_token}{tc_block_name}>\" block like the following:\n\n\
<{dsml_token}{tc_block_name}>\n\
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME\">\n\
<{dsml_token}{tool_parameter_tag_name} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE\
</{dsml_token}{tool_parameter_tag_name}>\n\
...\n\
</{dsml_token}{tool_call_tag_name}>\n\
<{dsml_token}{tool_call_tag_name} name=\"$TOOL_NAME2\">\n\
...\n\
</{dsml_token}{tool_call_tag_name}>\n\
</{dsml_token}{tc_block_name}>\n\n\
String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, \
arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside \
{thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after {thinking_end_token} with tool calls or final response.\n\n\
### Available Tool Schemas\n\n\
{tool_schemas}\n\n\
You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

/// Python's `render_tools`: the tool schemas in the V4.1 system prompt format.
pub fn render_tools(tools: &[Value]) -> Result<String, String> {
    let tools_json: Vec<String> = tools.iter().map(to_json).collect();
    Ok(TOOLS_TEMPLATE
        .replace("{tool_schemas}", &tools_json.join("\n"))
        .replace("{dsml_token}", DSML_TOKEN)
        .replace("{tc_block_name}", TOOL_CALLS_BLOCK_NAME)
        .replace("{tool_call_tag_name}", TOOL_CALL_TAG_NAME)
        .replace("{tool_parameter_tag_name}", TOOL_PARAMETER_TAG_NAME)
        .replace("{thinking_start_token}", THINKING_START)
        .replace("{thinking_end_token}", THINKING_END))
}

/// Python's `encode_arguments_to_dsml`: a tool call's arguments in the V4.1 DSML parameter format.
pub fn encode_arguments_to_dsml(tool_call: &Value) -> Result<String, String> {
    let mut arguments = tool_call.get("arguments").cloned().unwrap_or(Value::Null);
    if !arguments.is_object() {
        // Tolerate JSON strings, including double-encoded ones.
        for _ in 0..2 {
            match arguments.as_str() {
                Some(s) => match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => arguments = parsed,
                    Err(_) => break,
                },
                None => break,
            }
        }
        if !arguments.is_object() {
            arguments = json!({"arguments": tool_call.get("arguments").cloned().unwrap_or(Value::Null)});
        }
    }
    let mut parts = Vec::new();
    if let Some(map) = arguments.as_object() {
        for (key, value) in map {
            let (is_str, rendered) = if value.is_string() {
                ("true", value.as_str().unwrap_or("").to_string())
            } else {
                ("false", to_json(value))
            };
            parts.push(format!(
                "<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name=\"{key}\" string=\"{is_str}\">{rendered}\
                 </{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>"
            ));
        }
    }
    Ok(parts.join("\n"))
}

// ============================================================
// Message rendering
// ============================================================

thread_local! {
    /// Counts [`find_last_user_index`] calls, so the turn-boundary test can pin that the scan is not redone per
    /// message (Python patches the function to count; a thread-local counter is the Rust seam — a documented
    /// deviation).
    pub(super) static FIND_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Reset the [`find_last_user_index`] call counter (test seam).
pub fn reset_find_call_count() {
    FIND_CALLS.with(|c| c.set(0));
}

/// The [`find_last_user_index`] call count since the last reset (test seam).
pub fn find_call_count() -> u64 {
    FIND_CALLS.with(|c| c.get())
}

/// Python's `find_last_user_index`: the index of the last user message. A mid-conversation system message
/// counts as a user message; a user message holding only tool results does not start a new turn.
pub fn find_last_user_index(messages: &[Value]) -> i64 {
    FIND_CALLS.with(|c| c.set(c.get() + 1));
    let mut last = -1i64;
    for idx in (0..messages.len()).rev() {
        let role = field_str(&messages[idx], "role");
        if role == "user" || (role == "system" && idx as i64 > 0) {
            if let Some(blocks) = msg_blocks(&messages[idx]) {
                if !blocks.is_empty() {
                    let has_texty = blocks.iter().any(|b| {
                        matches!(field_str(b, "type"), "text" | "image" | "image_url")
                    });
                    if !has_texty {
                        continue;
                    }
                }
            }
            last = idx as i64;
            break;
        }
    }
    last
}

pub(super) fn msg_blocks(msg: &Value) -> Option<&Vec<Value>> {
    msg.get("content_blocks").and_then(Value::as_array)
}

/// Python's `render_message`: one message at `index` in its V4.1 encoded form.
#[allow(clippy::too_many_arguments)]
pub fn render_message(
    index: i64,
    messages: &[Value],
    thinking_mode: &str,
    drop_thinking: bool,
    reasoning_effort: Option<&Value>,
    last_user_idx: Option<i64>,
) -> Result<String, String> {
    if index < 0 || index as usize >= messages.len() {
        return Err(format!("Message index out of range: {index}"));
    }
    if thinking_mode != "chat" && thinking_mode != "thinking" {
        return Err(format!("Invalid thinking_mode `{thinking_mode}`"));
    }
    let msg = &messages[index as usize];
    let last_user_idx = last_user_idx.unwrap_or_else(|| find_last_user_index(messages));
    let role = field_str(msg, "role");
    let content = msg.get("content").cloned().unwrap_or(Value::Null);
    let tools = msg.get("tools").cloned();
    let response_format = msg.get("response_format").cloned();
    let tool_calls = msg.get("tool_calls").cloned();
    let reasoning_content = msg.get("reasoning_content").cloned().unwrap_or(Value::Null);
    let wo_eos = msg.get("wo_eos").and_then(Value::as_bool).unwrap_or(false);

    let tools_conv: Option<Vec<Value>> = match &tools {
        Some(t) if py_truthy(t) => Some(tools_from_openai_format(t.as_array().map(Vec::as_slice).unwrap_or_default())?),
        _ => None,
    };
    let tool_calls_conv: Option<Vec<Value>> = match &tool_calls {
        Some(t) if py_truthy(t) => {
            Some(tool_calls_from_openai_format(t.as_array().map(Vec::as_slice).unwrap_or_default())?)
        }
        _ => None,
    };

    let reasoning_effort_prompt = render_reasoning_effort(index, thinking_mode, reasoning_effort)?;
    let mut prompt = if index == 0 && (!reasoning_effort_prompt.is_empty() || role == "system") {
        SYSTEM_SP.to_string()
    } else {
        String::new()
    };
    prompt.push_str(&reasoning_effort_prompt);

    match role {
        "system" => {
            if index > 0 {
                prompt.push_str(SYSTEM_SP);
            }
            prompt.push_str(&content_or_empty(&content));
            if let Some(tools) = &tools_conv {
                if !tools.is_empty() {
                    prompt.push_str("\n\n");
                    prompt.push_str(&render_tools(tools)?);
                }
            }
            if let Some(rf) = &response_format {
                if py_truthy(rf) {
                    prompt.push_str("\n\n");
                    prompt.push_str(&format!(
                        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:{}",
                        to_json(rf)
                    ));
                }
            }
        }
        "user" => {
            prompt.push_str(USER_SP);
            match msg_blocks(msg).filter(|b| !b.is_empty()) {
                Some(blocks) => {
                    let mut parts: Vec<String> = Vec::new();
                    for block in blocks {
                        match field_str(block, "type") {
                            "text" => parts.push(block.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                            "tool_result" => {
                                let tool_content = block.get("content").cloned().unwrap_or(Value::Null);
                                let rendered = if let Some(list) = tool_content.as_array() {
                                    let mut text_parts = Vec::new();
                                    for b in list {
                                        if field_str(b, "type") == "text" {
                                            text_parts
                                                .push(b.get("text").and_then(Value::as_str).unwrap_or("").to_string());
                                        } else {
                                            text_parts.push(format!("[Unsupported {}]", field_str(b, "type")));
                                        }
                                    }
                                    text_parts.join("\n\n")
                                } else {
                                    content_or_empty(&tool_content)
                                };
                                parts.push(format!("<tool_result>{rendered}</tool_result>"));
                            }
                            other => parts.push(format!("[Unsupported {other}]")),
                        }
                    }
                    prompt.push_str(&parts.join("\n\n"));
                }
                None => prompt.push_str(&content_or_empty(&content)),
            }
        }
        "latest_reminder" => {
            prompt.push_str(LATEST_REMINDER_SP);
            prompt.push_str(&value_text(&content));
        }
        "tool" => {
            return Err(
                "deepseek_v41 merges tool messages into user; please preprocess with merge_tool_messages()"
                    .to_string(),
            );
        }
        "assistant" => {
            let mut thinking_part = String::new();
            let mut tc_content = String::new();
            if let Some(tcs) = &tool_calls_conv {
                if !tcs.is_empty() {
                    let mut tc_list = Vec::new();
                    for tc in tcs {
                        let name = tool_name_for_encoding(tc)?;
                        let args = encode_arguments_to_dsml(tc)?;
                        tc_list.push(format!(
                            "<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name=\"{name}\">\n{args}\n\
                             </{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>"
                        ));
                    }
                    tc_content.push_str("\n\n");
                    tc_content.push_str(&format!(
                        "<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n{}\n</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>",
                        tc_list.join("\n")
                    ));
                }
            }
            let summary_content = content_or_empty(&content);
            let rc = content_or_empty(&reasoning_content);
            let prev_has_task = index - 1 >= 0
                && messages[(index - 1) as usize]
                    .get("task")
                    .map(|t| !t.is_null())
                    .unwrap_or(false);
            if thinking_mode == "thinking" && !prev_has_task {
                if !drop_thinking || index > last_user_idx {
                    thinking_part = format!("{rc}{THINKING_END}");
                }
            }
            if wo_eos {
                prompt.push_str(&format!("{thinking_part}{summary_content}{tc_content}"));
            } else {
                prompt.push_str(&format!("{thinking_part}{summary_content}{tc_content}{EOS_TOKEN}"));
            }
        }
        other => return Err(format!("Unknown role: {other}")),
    }

    // Append transition tokens based on what follows.
    if ((index + 1) as usize) < messages.len() {
        let next_role = field_str(&messages[(index + 1) as usize], "role");
        if next_role != "assistant" && next_role != "latest_reminder" {
            return Ok(prompt);
        }
    }
    let task = msg.get("task").cloned().unwrap_or(Value::Null);
    if !task.is_null() {
        let task_str = task.as_str().unwrap_or("");
        if !VALID_TASKS.contains(&task_str) {
            return Err(format!("Invalid task: '{task_str}'. Valid tasks are: {VALID_TASKS:?}"));
        }
        let task_sp = ds_task_sp_token(task_str);
        if task_str != "action" {
            prompt.push_str(task_sp);
        } else {
            prompt.push_str(ASSISTANT_SP);
            prompt.push_str(if thinking_mode != "thinking" { THINKING_END } else { THINKING_START });
            prompt.push_str(task_sp);
        }
    } else if role == "user" || (role == "system" && index > 0) {
        prompt.push_str(ASSISTANT_SP);
        if !drop_thinking && thinking_mode == "thinking" {
            prompt.push_str(THINKING_START);
        } else if drop_thinking && thinking_mode == "thinking" && index >= last_user_idx {
            prompt.push_str(THINKING_START);
        } else {
            prompt.push_str(THINKING_END);
        }
    }
    Ok(prompt)
}
