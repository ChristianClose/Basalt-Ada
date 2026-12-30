#[allow(unused_imports)]
use super::*;

/// Keep explicit text in a replayed agent message without interpreting encrypted bytes. Mirrors
/// `_agent_history` in `api/responses.py`.
pub(super) fn agent_history(item: &Value, param: &str) -> Result<String, ResponseError> {
    let content = item.get("content");
    let Some(parts) = content.and_then(Value::as_array) else {
        return Err(ResponseError::new(
            "agent message content must be an array",
            Some(&format!("{param}.content")),
            None,
        ));
    };
    let mut texts: Vec<String> = Vec::new();
    let mut readable = false;
    for (j, part) in parts.iter().enumerate() {
        let path = format!("{param}.content[{j}]");
        let Some(obj) = part.as_object() else {
            return Err(ResponseError::new("expected a content part object", Some(&path), None));
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if kind == "encrypted_content" {
            texts.push("[Encrypted part unavailable]".to_string());
        } else if kind == "input_text" {
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ResponseError::new("text must be a string", Some(&format!("{path}.text")), None)
                })?;
            if !text.trim().is_empty() {
                readable = true;
                texts.push(text.to_string());
            }
        } else {
            return Err(ResponseError::new(
                format!(
                    "agent message content parts of type {} are not supported",
                    py_repr(obj.get("type").unwrap_or(&Value::Null))
                ),
                Some(&format!("{path}.type")),
                Some("unsupported_parameter"),
            ));
        }
    }
    if readable {
        Ok(format!("[Inter-agent message]\n{}", texts.join("\n")))
    } else {
        Ok(String::new())
    }
}

/// The thinking of a reasoning item: reasoning_text content, else our own encrypted_content, else a
/// summary part. Mirrors `_reasoning_text` in `api/responses.py`.
pub(super) fn reasoning_text(item: &Value, param: &str) -> Result<String, ResponseError> {
    let content = item.get("content");
    if let Some(content) = content {
        if !content.is_null() && !content.is_array() {
            return Err(ResponseError::new(
                "reasoning content must be an array",
                Some(&format!("{param}.content")),
                None,
            ));
        }
    }
    let mut texts: Vec<String> = Vec::new();
    if let Some(parts) = content.and_then(Value::as_array) {
        for (j, part) in parts.iter().enumerate() {
            if let Some(obj) = part.as_object() {
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "reasoning_text" || kind == "text" {
                    let text = match obj.get("text") {
                        None | Some(Value::Null) => String::new(),
                        Some(Value::String(text)) => text.clone(),
                        Some(_) => {
                            return Err(ResponseError::new(
                                "reasoning text must be a string",
                                Some(&format!("{param}.content[{j}].text")),
                                None,
                            ))
                        }
                    };
                    texts.push(text);
                }
            }
        }
    }
    if !texts.is_empty() {
        return Ok(texts.concat());
    }
    if let Some(Value::String(enc)) = item.get("encrypted_content") {
        if let Some(payload) = enc.strip_prefix(ENCRYPTED_PREFIX) {
            let damaged = ResponseError::new(
                "this reasoning item's encrypted_content is damaged",
                Some(&format!("{param}.encrypted_content")),
                Some("invalid_encrypted_content"),
            );
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(payload.as_bytes())
                .map_err(|_| damaged.clone())?;
            let text = std::str::from_utf8(&decoded).map_err(|_| damaged.clone())?;
            let parsed: Value = serde_json::from_str(text).map_err(|_| damaged.clone())?;
            let text = parsed
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| damaged.clone())?;
            return Ok(text.to_string());
        }
    }
    if let Some(parts) = item.get("summary").and_then(Value::as_array) {
        let sums: Vec<String> = parts
            .iter()
            .filter_map(|part| {
                let obj = part.as_object()?;
                if obj.get("type").and_then(Value::as_str) == Some("summary_text") {
                    obj.get("text").and_then(Value::as_str).map(str::to_string)
                } else {
                    None
                }
            })
            .collect();
        if !sums.is_empty() {
            return Ok(sums.concat());
        }
    }
    Ok(String::new())
}

/// A function_call's arguments as the mapping the template renders; non-object arguments are kept as
/// text. Mirrors `_arguments` in `api/responses.py`.
pub(super) fn arguments_of(raw: Option<&Value>, param: &str) -> Result<Value, ResponseError> {
    let raw = match raw {
        None | Some(Value::Null) => return Ok(json!({})),
        Some(value) => value,
    };
    if let Some(obj) = raw.as_object() {
        return Ok(Value::Object(obj.clone()));
    }
    if let Some(text) = raw.as_str() {
        if text.trim().is_empty() {
            return Ok(json!({}));
        }
        return match serde_json::from_str::<Value>(text) {
            Err(_) => {
                let mut map = Map::new();
                map.insert("arguments".to_string(), json!(text));
                Ok(Value::Object(map))
            }
            Ok(Value::Object(obj)) => Ok(Value::Object(obj)),
            Ok(value) => {
                let mut map = Map::new();
                map.insert("arguments".to_string(), value);
                Ok(Value::Object(map))
            }
        };
    }
    Err(ResponseError::new(
        "function_call arguments must be a JSON string",
        Some(param),
        None,
    ))
}

/// A tool_search call's arguments as the JSON object the client's router deserializes. Mirrors
/// `_search_arguments` in `api/responses.py`.
pub(super) fn search_arguments(raw: Option<&Value>) -> Value {
    let raw = raw.unwrap_or(&Value::Null);
    if let Some(obj) = raw.as_object() {
        return Value::Object(obj.clone());
    }
    if let Some(text) = raw.as_str() {
        return match serde_json::from_str::<Value>(text) {
            Ok(Value::Object(obj)) => Value::Object(obj),
            _ => json!({"query": text}),
        };
    }
    if raw.is_null() {
        return json!({});
    }
    let text = match raw {
        Value::Bool(flag) => (if *flag { "True" } else { "False" }).to_string(),
        Value::Number(number) => number.to_string(),
        _ => py_json_dump(raw),
    };
    json!({"query": text})
}

/// A tool result's output as the template's form. Mirrors `_tool_output` in `api/responses.py`.
pub(super) fn tool_output(item: &Value, param: &str) -> Result<Value, ResponseError> {
    let out = item.get("output");
    if let Some(Value::Object(obj)) = out {
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if IMAGE_PARTS.contains(&kind) || kind == "input_file" {
            return content_of(Some(&json!([obj.clone()])), &format!("{param}.output"));
        }
        return Ok(json!(py_json_dump(&Value::Object(obj.clone()))));
    }
    match out {
        Some(Value::String(text)) => Ok(json!(text)),
        _ => content_of(out, &format!("{param}.output")),
    }
}

/// What a flat tool name resolves to: `(namespace, name, kind)` — the declaration the name came from.
pub type ToolDecl = (Option<String>, String, String);

pub(super) fn tool_search_decl() -> ToolDecl {
    (None, "tool_search".to_string(), "tool_search".to_string())
}
