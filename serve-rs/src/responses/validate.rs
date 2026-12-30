#[allow(unused_imports)]
use super::*;

/// Resolve a Responses allowlist against the tools this server can offer. Mirrors
/// `allowed_tool_choice` in `api/responses.py`. Returns `(filtered tools, the resolved mode)`.
pub fn allowed_tool_choice(
    choice: &Value,
    tools: Option<&Vec<Value>>,
    names: &HashMap<String, ToolDecl>,
) -> Result<(Vec<Value>, Value), ResponseError> {
    let Some(choice_obj) = choice.as_object() else {
        return Ok((tools.cloned().unwrap_or_default(), choice.clone()));
    };
    if choice_obj.get("type").and_then(Value::as_str) != Some("allowed_tools") {
        return Ok((tools.cloned().unwrap_or_default(), choice.clone()));
    }
    let mode = choice_obj.get("mode");
    let mode_str = mode.and_then(Value::as_str).unwrap_or("");
    if mode_str != "auto" && mode_str != "required" {
        return Err(ResponseError::new(
            "allowed_tools mode must be auto or required",
            Some("tool_choice.mode"),
            None,
        ));
    }
    let entries = choice_obj.get("tools").and_then(Value::as_array);
    let Some(entries) = entries.filter(|entries| !entries.is_empty()) else {
        return Err(ResponseError::new(
            "allowed_tools needs a non-empty list of tools",
            Some("tool_choice.tools"),
            None,
        ));
    };
    let mut selected: Vec<String> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let param = format!("tool_choice.tools[{i}]");
        let Some(entry_obj) = entry.as_object() else {
            return Err(ResponseError::new("expected a tool object", Some(&param), None));
        };
        let kind = entry_obj.get("type");
        let name = entry_obj.get("name");
        let namespace = entry_obj.get("namespace");
        let kind_ok = kind
            .and_then(Value::as_str)
            .is_some_and(|kind| kind == "function" || kind == "custom");
        let name_str = name.and_then(Value::as_str).filter(|name| !name.is_empty());
        if !kind_ok || name_str.is_none() {
            return Err(ResponseError::new(
                "expected a named function or custom tool",
                Some(&param),
                None,
            ));
        }
        if let Some(namespace) = namespace {
            if !namespace.is_null() && (!namespace.is_string() || namespace.as_str() == Some("")) {
                return Err(ResponseError::new(
                    "namespace must be a non-empty string",
                    Some(&format!("{param}.namespace")),
                    None,
                ));
            }
        }
        let ns = namespace.and_then(Value::as_str).filter(|ns| !ns.is_empty());
        let name_str = name_str.unwrap().to_string();
        let flat = match ns {
            Some(ns) => format!("{ns}.{name_str}"),
            None => name_str.clone(),
        };
        let expected: ToolDecl = (
            ns.map(str::to_string),
            name_str.clone(),
            kind.and_then(Value::as_str).unwrap_or("").to_string(),
        );
        if names.get(&flat) != Some(&expected) {
            return Err(ResponseError::new(
                "the allowed tool must match a tool declared in this request",
                Some(&param),
                None,
            ));
        }
        selected.push(flat);
    }
    let filtered: Vec<Value> = tools
        .map(|tools| {
            tools
                .iter()
                .filter(|tool| {
                    tool.get("name")
                        .and_then(Value::as_str)
                        .map_or(false, |name| selected.contains(&name.to_string()))
                })
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    if filtered.len() != selected.len() {
        return Err(ResponseError::new(
            "allowed tool names must be unambiguous",
            Some("tool_choice.tools"),
            None,
        ));
    }
    Ok((filtered, mode.cloned().unwrap_or(Value::Null)))
}

/// `text.format` -> the chat path's response_format (None: plain text). Mirrors `text_format` in
/// `api/responses.py`.
pub fn text_format(req: &Value) -> Result<Option<Value>, ResponseError> {
    let text = match req.get("text") {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let text_obj = text
        .as_object()
        .ok_or_else(|| ResponseError::new("text must be an object", Some("text"), None))?;
    let fmt = match text_obj.get("format") {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let fmt_obj = fmt
        .as_object()
        .ok_or_else(|| ResponseError::new("text.format must be an object", Some("text.format"), None))?;
    let kind = fmt_obj.get("type");
    if kind.map_or(true, Value::is_null) || kind.and_then(Value::as_str) == Some("text") {
        return Ok(None);
    }
    if kind.and_then(Value::as_str) == Some("json_object") {
        return Ok(Some(json!({"type": "json_object"})));
    }
    if kind.and_then(Value::as_str) == Some("json_schema") {
        let mut spec = Map::new();
        for key in ["name", "schema", "strict", "description"] {
            if let Some(value) = fmt_obj.get(key) {
                spec.insert(key.to_string(), value.clone());
            }
        }
        return Ok(Some(json!({"type": "json_schema", "json_schema": Value::Object(spec)})));
    }
    Err(ResponseError::new(
        "text.format.type must be text, json_object or json_schema",
        Some("text.format.type"),
        None,
    ))
}

/// What this stateless server cannot do, refused before anything runs. Mirrors `check_request` in
/// `api/responses.py`.
pub fn check_request(req: &Value) -> Result<(), ResponseError> {
    if is_truthy(req.get("previous_response_id").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "this server keeps no responses (stateless): send the whole conversation in input instead of \
             previous_response_id",
            Some("previous_response_id"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("conversation").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "this server keeps no conversations (stateless): send the whole conversation in input",
            Some("conversation"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("background").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "background responses are not supported: use stream or wait for the answer",
            Some("background"),
            Some("unsupported_parameter"),
        ));
    }
    if is_truthy(req.get("prompt").unwrap_or(&Value::Null)) {
        return Err(ResponseError::new(
            "stored prompt templates are not supported: send instructions and input",
            Some("prompt"),
            Some("unsupported_parameter"),
        ));
    }
    if let Some(n) = req.get("max_output_tokens").filter(|value| !value.is_null()) {
        let whole = n.as_i64();
        if n.is_boolean() || !n.is_number() || n.is_f64() || whole.is_none() || whole < Some(1) {
            return Err(ResponseError::new(
                "max_output_tokens must be a positive whole number",
                Some("max_output_tokens"),
                None,
            ));
        }
    }
    if let Some(reasoning) = req.get("reasoning") {
        if !reasoning.is_null() && !reasoning.is_object() {
            return Err(ResponseError::new("reasoning must be an object", Some("reasoning"), None));
        }
    }
    if let Some(summary) = req.get("reasoning").and_then(|reasoning| reasoning.get("summary")) {
        if !summary.is_null() {
            let ok = summary
                .as_str()
                .map_or(false, |summary| SUMMARY_LEVELS.contains(&summary) || summary == "none");
            if !ok {
                return Err(ResponseError::new(
                    "reasoning.summary must be one of auto, concise, detailed or none",
                    Some("reasoning.summary"),
                    None,
                ));
            }
        }
    }
    Ok(())
}

/// The alternatives a response's output text carries (`top_logprobs`, 0..=`MAX_TOP`) when `include`
/// names message.output_text.logprobs, else None; a bad top_logprobs is refused. Mirrors
/// `requested_logprobs` in `api/responses.py`.
pub fn requested_logprobs(req: &Value) -> Result<Option<i64>, ResponseError> {
    if let Some(top) = req.get("top_logprobs").filter(|value| !value.is_null()) {
        let whole = top.as_i64();
        if top.is_boolean() || !top.is_number() || top.is_f64() || whole.is_none() || !(0..=MAX_TOP).contains(&whole.unwrap()) {
            return Err(ResponseError::new(
                format!("top_logprobs must be a whole number from 0 to {MAX_TOP}"),
                Some("top_logprobs"),
                None,
            ));
        }
    }
    let named = req
        .get("include")
        .and_then(Value::as_array)
        .map(|include| {
            include
                .iter()
                .any(|value| value.as_str() == Some("message.output_text.logprobs"))
        })
        .unwrap_or(false);
    if named {
        let top = req.get("top_logprobs").and_then(Value::as_i64);
        Ok(Some(top.unwrap_or(0)))
    } else {
        Ok(None)
    }
}

/// The reasoning effort as the template kwargs. Mirrors `template_kwargs` in `api/responses.py`.
pub fn template_kwargs(req: &Value) -> Result<Value, ResponseError> {
    let effort = req.get("reasoning").and_then(|reasoning| reasoning.get("effort"));
    let choice = effort_kwargs(effort.unwrap_or(&Value::Null))
        .map_err(|message| ResponseError::new(message, Some("reasoning.effort"), None))?;
    Ok(match choice {
        EffortChoice::None => json!({}),
        EffortChoice::Off => json!({"enable_thinking": false}),
        EffortChoice::Tier(tier) => json!({"reasoning_effort": tier}),
        EffortChoice::Number(number) => json!({"reasoning_effort": number}),
    })
}
