#[allow(unused_imports)]
use super::*;

/// `instructions` + `input` -> the chat template's messages. `late_system`: as in
/// `frontend.openai_to_messages`. Mirrors `input_messages` in `api/responses.py`.
pub fn input_messages(req: &Value, late_system: bool) -> Result<Vec<Value>, ResponseError> {
    let mut messages: Vec<Value> = Vec::new();
    let instructions = req.get("instructions");
    let include_instructions = match instructions {
        None | Some(Value::Null) => false,
        Some(value) => value.as_str() != Some(""),
    };
    if include_instructions {
        let instructions = instructions.unwrap_or(&Value::Null);
        let content = if let Some(text) = instructions.as_str() {
            json!(text)
        } else {
            content_of(Some(instructions), "instructions")?
        };
        messages.push(json!({"role": "system", "content": content}));
    }
    let items = match req.get("input") {
        None | Some(Value::Null) => {
            return Err(ResponseError::new(
                "input is required: a string or an array of input items",
                Some("input"),
                Some("missing_required_parameter"),
            ))
        }
        Some(value) => value,
    };
    let items: Vec<Value> = match items {
        Value::String(text) => vec![json!({"type": "message", "role": "user", "content": text})],
        Value::Array(list) => list.clone(),
        _ => {
            return Err(ResponseError::new(
                "input must be a string or an array of input items",
                Some("input"),
                None,
            ))
        }
    };

    let mut thinking: Vec<String> = Vec::new();
    let mut open_turn: Option<usize> = None;
    let mut skipped_compaction = false;
    let mut skipped_agent_history = false;

    for (i, item) in items.iter().enumerate() {
        let param = format!("input[{i}]");
        let Some(obj) = item.as_object() else {
            return Err(ResponseError::new("expected an input item object", Some(&param), None));
        };
        let raw_type = obj.get("type").filter(|value| is_truthy(value));
        let kind: Option<&str> = match raw_type {
            Some(value) => value.as_str(),
            None => {
                if obj.contains_key("role") {
                    Some("message")
                } else {
                    None
                }
            }
        };
        match kind {
            Some("message") => {
                let role = obj.get("role").and_then(Value::as_str);
                let role = match role {
                    Some(role @ ("user" | "assistant" | "system" | "developer")) => role,
                    _ => {
                        return Err(ResponseError::new(
                            format!("unknown message role {}", py_repr(obj.get("role").unwrap_or(&Value::Null))),
                            Some(&format!("{param}.role")),
                            None,
                        ))
                    }
                };
                let content = content_of(obj.get("content"), &format!("{param}.content"))?;
                if role == "assistant" {
                    open_turn = Some(push_turn(&mut messages, &mut thinking, content));
                } else {
                    open_turn = None;
                    thinking.clear();
                    let role = if role == "developer" { "system" } else { role };
                    messages.push(json!({"role": role, "content": content}));
                }
            }
            Some("reasoning") => {
                let text = reasoning_text(item, &param)?;
                if !text.is_empty() {
                    if let Some(index) = open_turn {
                        let message = &messages[index];
                        let has_calls = message
                            .get("tool_calls")
                            .map_or(false, |calls| is_truthy(calls));
                        let has_content = message.get("content").map_or(false, is_truthy);
                        if has_calls || has_content {
                            open_turn = None;
                        }
                    }
                    thinking.push(text);
                }
            }
            Some("function_call") | Some("custom_tool_call") => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty());
                let Some(name) = name else {
                    return Err(ResponseError::new(
                        "a function_call needs a name",
                        Some(&format!("{param}.name")),
                        None,
                    ));
                };
                let namespace = obj.get("namespace");
                if let Some(namespace) = namespace {
                    if !namespace.is_null() && !namespace.is_string() {
                        return Err(ResponseError::new(
                            "namespace must be a string",
                            Some(&format!("{param}.namespace")),
                            None,
                        ));
                    }
                }
                let mut name = name.to_string();
                if let Some(namespace) = namespace.and_then(Value::as_str).filter(|ns| !ns.is_empty()) {
                    name = format!("{namespace}.{name}");
                }
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let args = if kind == Some("function_call") {
                    arguments_of(obj.get("arguments"), &format!("{param}.arguments"))?
                } else {
                    let input = obj.get("input").and_then(Value::as_str).unwrap_or("");
                    json!({"input": input})
                };
                let target = match open_turn {
                    Some(index) if thinking.is_empty() => index,
                    _ => push_turn(&mut messages, &mut thinking, json!("")),
                };
                let call = json!({
                    "function": {"name": name, "arguments": args},
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                });
                push_tool_call(&mut messages, target, call);
            }
            Some("function_call_output") | Some("custom_tool_call_output") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let content = tool_output(item, &param)?;
                messages.push(json!({
                    "role": "tool",
                    "content": content,
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                }));
                open_turn = None;
                thinking.clear();
            }
            Some("tool_search_call") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let args = match obj.get("arguments") {
                    Some(arguments) if arguments.is_object() => arguments.clone(),
                    arguments => search_arguments(arguments),
                };
                let target = match open_turn {
                    Some(index) if thinking.is_empty() => index,
                    _ => push_turn(&mut messages, &mut thinking, json!("")),
                };
                let call = json!({
                    "function": {"name": "tool_search", "arguments": args},
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                });
                push_tool_call(&mut messages, target, call);
            }
            Some("tool_search_output") => {
                let call_id = obj.get("call_id");
                if let Some(call_id) = call_id {
                    if !call_id.is_null() && !call_id.is_string() {
                        return Err(ResponseError::new(
                            "call_id must be a string",
                            Some(&format!("{param}.call_id")),
                            None,
                        ));
                    }
                }
                let content = match obj.get("tools") {
                    Some(Value::Array(list)) if !list.is_empty() => py_json_dump(&Value::Array(list.clone())),
                    Some(Value::String(text)) => text.clone(),
                    _ => "No matching deferred tools were found.".to_string(),
                };
                messages.push(json!({
                    "role": "tool",
                    "content": content,
                    "_call_id": call_id.cloned().unwrap_or(Value::Null),
                }));
                open_turn = None;
                thinking.clear();
            }
            Some("item_reference") => {
                return Err(ResponseError::new(
                    "item references need stored responses, and this server keeps none: send the items themselves",
                    Some(&param),
                    Some("unsupported_parameter"),
                ));
            }
            Some("additional_tools") => continue,
            Some("agent_message") => {
                let content = agent_history(item, &param)?;
                open_turn = None;
                thinking.clear();
                if !content.is_empty() {
                    messages.push(json!({"role": "assistant", "content": content}));
                } else {
                    skipped_agent_history = true;
                }
            }
            Some(kind) if COMPACTION_ITEMS.contains(&kind) => {
                skipped_compaction = true;
                open_turn = None;
                thinking.clear();
            }
            _ => {
                return Err(ResponseError::new(
                    format!(
                        "input items of type {} are not supported",
                        py_repr(obj.get("type").unwrap_or(&Value::Null))
                    ),
                    Some(&format!("{param}.type")),
                    Some("unsupported_parameter"),
                ));
            }
        }
    }

    if (skipped_compaction || skipped_agent_history)
        && !messages.iter().any(|message| {
            let role_is_system = message.get("role").and_then(Value::as_str) == Some("system");
            let has_content = message.get("content").map_or(false, is_truthy);
            let has_calls = message.get("tool_calls").map_or(false, is_truthy);
            !role_is_system && (has_content || has_calls)
        })
    {
        let omitted = if skipped_compaction {
            "compaction history"
        } else {
            "inter-agent history"
        };
        return Err(ResponseError::new(
            format!(
                "no conversation remains after skipping unreadable {omitted}; resend readable history or send a new \
                 message"
            ),
            Some("input"),
            Some("unsupported_parameter"),
        ));
    }

    order_tool_results(&mut messages);

    let mut lead = 0;
    while lead < messages.len()
        && messages[lead].get("role").and_then(Value::as_str) == Some("system")
        && messages[lead].get("content").is_some_and(Value::is_string)
    {
        lead += 1;
    }
    if skipped_compaction {
        messages.insert(
            lead,
            json!({"role": "system", "content": "[Compacted context unavailable]"}),
        );
        lead += 1;
    }
    if lead > 1 {
        let joined = messages[..lead]
            .iter()
            .map(|message| message.get("content").and_then(Value::as_str).unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n\n");
        messages.splice(0..lead, [json!({"role": "system", "content": joined})]);
    }
    Ok(place_late_system_values(messages, late_system))
}

/// Opens an assistant message (carrying the held thinking) and returns its index. Mirrors the nested
/// `turn` in `input_messages`.
pub(super) fn push_turn(messages: &mut Vec<Value>, thinking: &mut Vec<String>, content: Value) -> usize {
    let index = messages.len();
    let mut turn = json!({"role": "assistant", "content": content});
    if !thinking.is_empty() {
        turn["reasoning_content"] = json!(thinking.concat());
        thinking.clear();
    }
    messages.push(turn);
    index
}

/// Appends a tool call to the message at `index`, opening its `tool_calls` list. Mirrors
/// `target.setdefault("tool_calls", []).append(...)` in `input_messages`.
pub(super) fn push_tool_call(messages: &mut [Value], index: usize, call: Value) {
    let message = &mut messages[index];
    let opened = message
        .get_mut("tool_calls")
        .map_or(false, |calls| calls.is_array());
    if opened {
        message["tool_calls"].as_array_mut().unwrap().push(call);
    } else {
        message["tool_calls"] = json!([call]);
    }
}

/// System messages after the first keep their role where the template takes a system turn anywhere
/// (`keep`); else they become user messages in place. Mirrors `place_late_system` in
/// `serve/frontend.py`.
pub(super) fn place_late_system_values(messages: Vec<Value>, keep: bool) -> Vec<Value> {
    messages
        .into_iter()
        .enumerate()
        .map(|(index, mut message)| {
            let late_system = message.get("role").and_then(Value::as_str) == Some("system") && index > 0;
            let keeps = keep && message.get("content").is_some_and(Value::is_string);
            if late_system && !keeps {
                message["role"] = json!("user");
            }
            message
        })
        .collect()
}

/// Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the
/// private ids. Mirrors `_order_tool_results` in `api/responses.py`.
pub(super) fn order_tool_results(messages: &mut [Value]) {
    let mut index = 0;
    while index < messages.len() {
        if messages[index].get("role").and_then(Value::as_str) != Some("tool") {
            index += 1;
            continue;
        }
        let start = index;
        let mut end = index;
        while end < messages.len() && messages[end].get("role").and_then(Value::as_str) == Some("tool") {
            end += 1;
        }
        let order: Vec<Option<String>> = if index > 0 {
            messages[index - 1]
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|calls| {
                    calls
                        .iter()
                        .map(|call| {
                            call.get("_call_id")
                                .and_then(Value::as_str)
                                .map(str::to_string)
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut rank: HashMap<String, usize> = HashMap::new();
        for (position, call_id) in order.iter().enumerate() {
            if let Some(call_id) = call_id {
                if !call_id.is_empty() {
                    rank.insert(call_id.clone(), position);
                }
            }
        }
        let fallback = order.len();
        let rank_ref = &rank;
        messages[start..end].sort_by_key(|message| {
            message
                .get("_call_id")
                .and_then(Value::as_str)
                .and_then(|call_id| rank_ref.get(call_id).copied())
                .unwrap_or(fallback)
        });
        index = end;
    }
    for message in messages.iter_mut() {
        if let Some(obj) = message.as_object_mut() {
            obj.shift_remove("_call_id");
        }
        if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for call in calls.iter_mut() {
                if let Some(obj) = call.as_object_mut() {
                    obj.shift_remove("_call_id");
                }
            }
        }
    }
}
