#[allow(unused_imports)]
use super::*;

// ------------------------------------------------------------------------- the converters

/// Python's `openai_to_messages`: OpenAI Chat Completions → (template messages, template tools, template kwargs).
/// `late_system`: the template takes a system turn after the first message (place_late_system).
pub fn openai_to_messages(req: &Value, late_system: bool) -> Result<(Vec<Value>, Option<Value>, Value), String> {
    let null = Value::Null;
    let mut messages: Vec<Value> = Vec::new();
    for m in object_list(req.get("messages"), "messages")? {
        let role = match m.get("role") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err("each message must have a string role".to_string()),
        };
        let role = if role == "developer" { "system".to_string() } else { role };
        let content = parts_of(m.get("content").unwrap_or(&null))?;
        let mut out = Map::new();
        out.insert("role".to_string(), Value::String(role.clone()));
        out.insert("content".to_string(), content);
        if role == "tool" {
            out.insert("_call_id".to_string(), m.get("tool_call_id").cloned().unwrap_or(Value::Null));
        }
        if let Some(rc) = m.get("reasoning_content").filter(|v| !v.is_null()) {
            match rc {
                Value::String(s) if !s.is_empty() => {
                    out.insert("reasoning_content".to_string(), Value::String(s.clone()));
                }
                Value::String(_) => {}
                _ => return Err("reasoning_content must be a string".to_string()),
            }
        }
        if let Some(tcs) = m.get("tool_calls").filter(|v| is_truthy(v)) {
            let mut calls: Vec<Value> = Vec::new();
            for c in object_list(Some(tcs), "tool_calls")? {
                let fn_val = c.get("function").unwrap_or(&c);
                if !fn_val.is_object() {
                    return Err("tool_calls must be a list of objects (each with a \"function\" object)".to_string());
                }
                let args = match fn_val.get("arguments") {
                    Some(Value::String(text)) => {
                        // The template needs a mapping; a call the model left unparsable goes to the template as
                        // written, beside the client's error result, so the model sees what it sent.
                        if text.trim().is_empty() {
                            json!({})
                        } else {
                            match serde_json::from_str::<Value>(text.trim()) {
                                Ok(parsed) => parsed,
                                Err(_) => json!({"arguments": text}),
                            }
                        }
                    }
                    other => other.cloned().unwrap_or(Value::Null),
                };
                let mut call = json!({"function": {"name": fn_val.get("name").cloned().unwrap_or(Value::Null),
                                                   "arguments": args}});
                if let Some(obj) = call.as_object_mut() {
                    obj.insert("_call_id".to_string(), c.get("id").cloned().unwrap_or(Value::Null));
                }
                calls.push(checked_tool_call(&call, "each tool call")?);
            }
            out.insert("tool_calls".to_string(), Value::Array(calls));
        }
        messages.push(Value::Object(out));
    }
    order_chat_tool_results(&mut messages);
    let functions: Vec<Value> = tool_list(req.get("tools"), Some("function"))?
        .into_iter()
        .map(|t| {
            if t.get("type").and_then(Value::as_str) == Some("function") {
                t.get("function").cloned().unwrap_or(t)
            } else {
                t
            }
        })
        .collect();
    let ordered = stable_tool_order(functions, tool_name);
    let tools = if ordered.is_empty() {
        None
    } else {
        Some(Value::Array(ordered))
    };
    let thinking = ThinkingRequest {
        reasoning_budget: req.get("reasoning_budget"),
        reasoning_effort: req.get("reasoning_effort"),
        reasoning: req.get("reasoning"),
        enable_thinking: req.get("enable_thinking"),
        chat_template_kwargs: req.get("chat_template_kwargs"),
    };
    let kwargs = thinking_kwargs_to_value(&thinking_kwargs(&thinking)?);
    Ok((place_late_system(messages, late_system), tools, kwargs))
}

/// Python's `anthropic_to_messages`: Anthropic Messages → (template messages, tools, kwargs). `think_unasked`: a
/// request that asks nothing about thinking gets the template default; False renders it without thinking.
/// `late_system`: as in openai_to_messages.
pub fn anthropic_to_messages(
    req: &Value,
    think_unasked: bool,
    late_system: bool,
) -> Result<(Vec<Value>, AnthropicTools, Value), String> {
    let null = Value::Null;
    let mut eager: Vec<Value> = Vec::new();
    let mut deferred: Vec<Value> = Vec::new();
    for t in tool_list(req.get("tools"), None)? {
        let target = if t.get("defer_loading") == Some(&Value::Bool(true)) {
            &mut deferred
        } else {
            &mut eager
        };
        let description = match t.get("description") {
            Some(d) if is_truthy(d) => d.clone(),
            _ => Value::String(String::new()),
        };
        let parameters = match t.get("input_schema") {
            Some(s) if is_truthy(s) => s.clone(),
            _ => json!({}),
        };
        let mut normalized = Map::new();
        normalized.insert("name".to_string(), t.get("name").cloned().unwrap_or(Value::Null));
        normalized.insert("description".to_string(), description);
        normalized.insert("parameters".to_string(), parameters);
        target.push(Value::Object(normalized));
    }
    let eager = stable_tool_order(eager, tool_name);
    let (tools_value, deferred_opt) = if !deferred.is_empty() {
        let all: Vec<Value> = eager.iter().chain(deferred.iter()).cloned().collect();
        (Some(Value::Array(all)), Some(DeferredTools::new(&deferred)))
    } else {
        (if eager.is_empty() { None } else { Some(Value::Array(eager)) }, None)
    };
    let mut deferred_tools = deferred_opt;
    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = req.get("system").filter(|s| is_truthy(s)) {
        let system = parts_of(system)?;
        let content = if system.is_string() {
            Value::String(pin_billing_stamp(system.as_str().unwrap()))
        } else {
            system
        };
        messages.push(json!({"role": "system", "content": content}));
    }
    for m in object_list(req.get("messages"), "messages")? {
        let role = match m.get("role") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err("each message must have a string role".to_string()),
        };
        let content = m.get("content").unwrap_or(&null);
        if let Some(s) = content.as_str() {
            messages.push(json!({"role": role, "content": s}));
            continue;
        }
        let content = if content.is_null() {
            Value::Array(Vec::new())
        } else if content.is_object() {
            Value::Array(vec![content.clone()])
        } else if content.is_array() {
            content.clone()
        } else {
            return Err("message content must be a string, list, or object".to_string());
        };
        let mut parts: Vec<Value> = Vec::new();
        let mut reasoning: Vec<String> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        for block in content.as_array().unwrap() {
            if !block.is_object() {
                return Err("message content blocks must be objects".to_string());
            }
            let kind = block.get("type");
            let kind_str = kind.and_then(Value::as_str);
            let type_is_text = match kind {
                None | Some(Value::Null) => true,
                Some(v) => matches!(v.as_str(), Some("text") | Some("input_text")),
            };
            if type_is_text
                || kind_str.is_some_and(|k| IMAGE_PARTS.contains(&k) || VIDEO_PARTS.contains(&k))
                || kind_str == Some("document")
            {
                parts.push(block.clone());
            } else if kind_str == Some("thinking") {
                let thought = match block.get("thinking") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => {
                        return Err("thinking block must have a string thinking field".to_string())
                    }
                };
                reasoning.push(thought);
            } else if kind_str == Some("tool_use") {
                let arguments = match block.get("input") {
                    Some(i) if is_truthy(i) => i.clone(),
                    _ => json!({}),
                };
                let mut call = json!({"function": {"name": block.get("name").cloned().unwrap_or(Value::Null),
                                                   "arguments": arguments}});
                if let Some(obj) = call.as_object_mut() {
                    obj.insert("_call_id".to_string(), block.get("id").cloned().unwrap_or(Value::Null));
                }
                calls.push(call);
            } else if kind_str == Some("tool_result") {
                let content = tool_result_for(block.get("content").unwrap_or(&null), deferred_tools.as_mut())?;
                messages.push(json!({"role": "tool", "content": content,
                                     "_call_id": block.get("tool_use_id").cloned().unwrap_or(Value::Null)}));
            }
        }
        if !parts.is_empty() || !calls.is_empty() || !reasoning.is_empty() {
            let mut out = Map::new();
            out.insert("role".to_string(), Value::String(role));
            out.insert("content".to_string(), parts_of(&Value::Array(parts))?);
            if !reasoning.is_empty() {
                out.insert("reasoning_content".to_string(), Value::String(reasoning.join("")));
            }
            if !calls.is_empty() {
                let checked: Result<Vec<Value>, String> =
                    calls.iter().map(|c| checked_tool_call(c, "tool_use block")).collect();
                out.insert("tool_calls".to_string(), Value::Array(checked?));
            }
            messages.push(Value::Object(out));
        }
    }
    let mut kwargs = Map::new();
    let thinking = req.get("thinking");
    let thinking_is_dict = thinking.is_some_and(|v| v.is_object());
    let effort = req
        .get("output_config")
        .filter(|v| v.is_object())
        .and_then(|oc| oc.get("effort"));
    let thinking_disabled = thinking_is_dict
        && thinking.unwrap().get("type").and_then(Value::as_str) == Some("disabled");
    let budget = thinking
        .filter(|_| thinking_is_dict)
        .and_then(|t| t.get("budget_tokens"))
        .filter(|b| is_truthy(b));
    let has_budget_field = req
        .get("reasoning_budget_tokens")
        .is_some_and(is_truthy)
        || req.get("thinking_budget_tokens").is_some_and(is_truthy);
    if thinking_disabled {
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    } else if let Some(effort) = effort.filter(|e| is_truthy(e)) {
        apply_choice_to_map(effort_kwargs(effort)?, &mut kwargs);
    } else if let Some(budget) = budget {
        if let Some(n) = int_value(&budget) {
            kwargs.insert("reasoning_effort".to_string(), Value::String(budget_effort(n).to_string()));
        }
    } else if thinking.is_none() && !has_budget_field && !think_unasked {
        kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    order_chat_tool_results(&mut messages);
    Ok((
        place_late_system(messages, late_system),
        AnthropicTools {
            list: tools_value,
            deferred: deferred_tools,
        },
        Value::Object(kwargs),
    ))
}

/// The tool-result content handler: the deferred resolver's `result` when any tool is deferred, else `parts_of`
/// (Python's `tool_result = tools.result if deferred else _parts_of`).
pub(super) fn tool_result_for(content: &Value, deferred: Option<&mut DeferredTools>) -> Result<Value, String> {
    match deferred {
        Some(dt) => dt.result(content),
        None => parts_of(content),
    }
}


// =========================================================================== converter tests
//
// Mirror the pure Python contract tests: test_tool_order.py, test_billing_stamp.py,
// test_late_system.py, test_chat_tool_results.py, test_frontend_validation.py,
// test_reasoning_enabled.py and test_deferred_tools.py. The template-rendering and HTTP halves of
// those files need the Jinja ChatTemplate + the service, so they are mirrored here at the converter
// boundary only.
