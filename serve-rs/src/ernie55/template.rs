#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- the protocol's tokens

pub const PAD: &str = "<|ERNIE_PAD|>";
pub const BEGIN: &str = "<|ERNIE_BEGIN|>";
pub const MASK: &str = "<|ERNIE_MASK|>";
pub const START: &str = "<|ernie:im_start|>";
pub const END: &str = "<|ernie:im_end|>";
pub const SYS_START: &str = "<ernie:system_setting>";
pub const SYS_END: &str = "</ernie:system_setting>";
pub const GLOBAL_START: &str = "<ernie:global_setting>";
pub const GLOBAL_END: &str = "</ernie:global_setting>";
pub const TOOL_LIST_START: &str = "<ernie:tool_list>";
pub const TOOL_LIST_END: &str = "</ernie:tool_list>";
pub const OUTPUT: &str = "<ernie:tool_output>";
pub const OUTPUT_END: &str = "</ernie:tool_output>";
pub const CALL: &str = "<ernie:tool_call>";
pub const CALL_END: &str = "</ernie:tool_call>";
pub const THINK: &str = "<ernie:think>";
pub const THINK_END: &str = "</ernie:think>";

/// Python's `OWN_TOKENS`, in the order their marks are dealt from [`MARK0`].
pub const OWN_TOKENS: [&str; 17] = [
    PAD,
    BEGIN,
    MASK,
    START,
    END,
    SYS_START,
    SYS_END,
    GLOBAL_START,
    GLOBAL_END,
    TOOL_LIST_START,
    TOOL_LIST_END,
    OUTPUT,
    OUTPUT_END,
    CALL,
    CALL_END,
    THINK,
    THINK_END,
];

/// Python's `MARK0`: the private-use marks standing for ERNIE tokens while rendering.
pub(super) const MARK0: u32 = 0xF2500;

pub const INVOKE_START: &str = "<invoke";
pub const INVOKE_END: &str = "</invoke>";
pub const PARAM_START: &str = "<parameter";
pub const PARAM_END: &str = "</parameter>";

/// Python's `INVOKE_HEAD`: an invoke's opening, capturing the tool name in group 1.
pub(super) static INVOKE_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<invoke[ \t]+name="([^">\r\n]*)">"#).expect("the invoke head pattern compiles"));

/// Python's `PARAM_HEAD`: a parameter's opening, capturing its name in group 1.
pub(super) static PARAM_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"^<parameter[ \t]+name="([^">\r\n]*)">"#).expect("the parameter head pattern compiles"));

/// Python's `REASONING_EFFORTS`: the effort levels the renderer accepts.
pub(super) const REASONING_EFFORTS: [&str; 3] = ["low", "medium", "high"];

// ---------------------------------------------------------------- helpers

/// Python's `_json(value, sort_keys)`: `json.dumps(value, ensure_ascii=False, sort_keys=sort_keys)`.
pub(super) fn json_dumps(value: &Value, sort_keys: bool) -> String {
    py_json_dumps(value, sort_keys)
}

/// A string's `json.dumps(s, ensure_ascii=False)[1:-1]`: its JSON-escaped content without the quotes.
pub(super) fn escaped_inner(s: &str) -> String {
    let dumped = py_json_dump(&Value::String(s.to_string()));
    dumped[1..dumped.len() - 1].to_string()
}

/// Python's `str(value)`: a string verbatim, anything else in its Python spelling, absent as `""`.
pub(super) fn py_str(value: Option<&Value>) -> String {
    match value {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => py_repr(other),
    }
}

/// Python's `value in (False, 0, "false")` — the off-switch of a boolean template option.
pub(super) fn is_disabled(value: &Value) -> bool {
    match value {
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s == "false",
        _ => false,
    }
}

/// Python's `_content_text(content)`: a string content as it is; a list of `{type: text, text: …}`
/// parts joined; anything else (including a missing content) the empty string.
pub(super) fn content_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => {
            let mut parts: Vec<String> = Vec::new();
            for item in items {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(|v| v.as_str()) == Some("text") {
                        parts.push(py_str(obj.get("text")));
                    }
                }
            }
            parts.concat()
        }
        _ => String::new(),
    }
}

/// Python's `_head_prefix(s, start)`: true when `s` may still grow into `<start name="...">`.
pub(super) fn head_prefix(s: &str, start: &str) -> bool {
    if start.starts_with(s) {
        return true;
    }
    if !s.starts_with(start) || s.contains('>') || s.contains('\n') || s.contains('\r') {
        return false;
    }
    // `s` is longer than `start` here (`start.starts_with(s)` above caught the equal case), so `rest`
    // is non-empty.
    let rest = &s[start.len()..];
    match rest.chars().next() {
        Some(c) if c == ' ' || c == '\t' => {}
        _ => return false,
    }
    let attr = rest.trim_start_matches([' ', '\t']);
    if attr.is_empty() || "name=\"".starts_with(attr) {
        return true;
    }
    if !attr.starts_with("name=\"") {
        return false;
    }
    let tail = &attr["name=\"".len()..];
    match tail.find('"') {
        // The name is either not closed yet or closed exactly at the end: still a possible head.
        None => true,
        Some(q) => q + 1 == tail.len(),
    }
}

// ---------------------------------------------------------------- the renderer

/// Python's `Ernie55Template`: renders conversations in ERNIE 5.5's chat protocol without Jinja,
/// matching `encoding_ernie.py`.
#[derive(Default)]
pub struct Ernie55Template;

impl Ernie55Template {
    /// Python's `Ernie55Template.render`. The named options the Python signature takes as parameters
    /// (`enable_thinking`, `reasoning_effort`, `preserve_thinking`, `parallel_tool_calls`, `sort_keys`)
    /// are read from `kwargs`; unknown keys are ignored, like Python's `**_`.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let messages = messages
            .as_array()
            .filter(|messages| !messages.is_empty())
            .ok_or_else(|| TemplateRequestError {
                message: "messages must be a non-empty list of message dictionaries".to_string(),
            })?;

        let enable_thinking = kwargs.get("enable_thinking").cloned().unwrap_or(Value::Bool(true));
        let thinking_off = is_disabled(&enable_thinking);
        let reasoning_effort = kwargs.get("reasoning_effort").cloned().unwrap_or(Value::Null);
        let preserve_thinking =
            kwargs.get("preserve_thinking").cloned().unwrap_or(Value::Bool(true));
        let parallel_tool_calls =
            kwargs.get("parallel_tool_calls").cloned().unwrap_or(Value::Bool(true));
        let sort_keys = match kwargs.get("sort_keys") {
            Some(v) => is_truthy(v),
            None => true,
        };

        // Python's per-tool wrap: a bare function object (no "function" and no "type" key) gets the
        // envelope; anything else passes through untouched.
        let mut wrapped_tools: Vec<Value> = Vec::new();
        if let Some(tools) = tools.and_then(|t| t.as_array()) {
            for t in tools {
                let bare = t
                    .as_object()
                    .map(|o| !o.contains_key("function") && !o.contains_key("type"))
                    .unwrap_or(false);
                if bare {
                    wrapped_tools.push(serde_json::json!({"type": "function", "function": t}));
                } else {
                    wrapped_tools.push(t.clone());
                }
            }
        }

        // System header block
        let mut parts: Vec<String> =
            vec![MASK.to_string(), START.to_string(), "system\n".to_string()];
        if messages[0].get("role").and_then(|v| v.as_str()) == Some("system") {
            let sys_text = content_text(messages[0].get("content"));
            parts.extend([
                SYS_START.to_string(),
                "\n".to_string(),
                sys_text,
                "\n".to_string(),
                SYS_END.to_string(),
                "\n".to_string(),
            ]);
        }

        parts.push(GLOBAL_START.to_string());
        if !thinking_off {
            let effort = if reasoning_effort.is_null() {
                Value::String("high".to_string())
            } else {
                reasoning_effort.clone()
            };
            match &effort {
                Value::String(text) if REASONING_EFFORTS.contains(&text.as_str()) => {
                    parts.push(format!("\nreasoning_effort={text}"));
                }
                other => {
                    return Err(TemplateRequestError {
                        message: format!(
                            "reasoning_effort must be one of ('low', 'medium', 'high'), got {}",
                            py_repr(other)
                        ),
                    });
                }
            }
        }
        if !wrapped_tools.is_empty() && !is_disabled(&parallel_tool_calls) {
            parts.push("\nparallel_tool_calls=True".to_string());
        }
        parts.push("\n".to_string());
        parts.push(GLOBAL_END.to_string());

        if !wrapped_tools.is_empty() {
            let rendered: Vec<String> = wrapped_tools
                .iter()
                .map(|t| json_dumps(t, sort_keys))
                .collect();
            parts.push("\n".to_string());
            parts.push(TOOL_LIST_START.to_string());
            parts.push("\n[".to_string());
            parts.push(rendered.join(", "));
            parts.push("]\n".to_string());
            parts.push(TOOL_LIST_END.to_string());
        }
        parts.push(END.to_string());
        parts.push("\n".to_string());

        // Index of the last user message so preserve_thinking=False drops earlier turns' thoughts
        let mut last_user: i64 = -1;
        for (i, m) in messages.iter().enumerate() {
            if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                last_user = i as i64;
            }
        }

        // Conversation turns
        let mut body: Vec<String> = Vec::new();
        let n = messages.len();
        for (i, msg) in messages.iter().enumerate() {
            let role = msg.get("role");
            let role_name = match role.and_then(|v| v.as_str()) {
                Some(r @ ("system" | "user" | "assistant" | "tool")) => r,
                _ => {
                    return Err(TemplateRequestError {
                        message: format!("unsupported role {}", py_str(role)),
                    });
                }
            };
            let mut text = content_text(msg.get("content"));
            if role_name == "user" || (role_name == "system" && i > 0) {
                body.push(START.to_string());
                body.push(role_name.to_string());
                body.push("\n".to_string());
                body.push(text);
                body.push(END.to_string());
                body.push("\n".to_string());
            } else if role_name == "assistant" {
                // The reasoning text: `thoughts`, else `reasoning_content`, else split out of the
                // content text at the think tags.
                let mut reasoning: Option<String> = None;
                for key in ["thoughts", "reasoning_content"] {
                    if let Some(Value::String(s)) = msg.get(key) {
                        reasoning = Some(s.clone());
                        break;
                    }
                }
                if reasoning.is_none() {
                    if let Some(first) = text.find(THINK_END) {
                        let start = text[..first].rfind(THINK);
                        reasoning = Some(match start {
                            Some(at) => text[at + THINK.len()..first].to_string(),
                            None => text[..first].to_string(),
                        });
                        let after =
                            text.rfind(THINK_END).expect("the first close is a close") + THINK_END.len();
                        text = text[after..].to_string();
                    } else {
                        reasoning = Some(String::new());
                    }
                }
                let reasoning = reasoning.unwrap_or_default();
                let keep_thought =
                    !thinking_off && (is_truthy(&preserve_thinking) || i as i64 > last_user);
                body.push(START.to_string());
                body.push("assistant\n".to_string());
                body.push(THINK.to_string());
                if keep_thought && !reasoning.trim().is_empty() {
                    body.push(reasoning);
                }
                body.push(THINK_END.to_string());
                body.push(text);

                let calls = msg.get("tool_calls").and_then(|v| v.as_array());
                if let Some(calls) = calls.filter(|calls| !calls.is_empty()) {
                    body.push(format!("{CALL}\n"));
                    for call in calls {
                        // Python's `fn = call.get("function") or call`: the function envelope when
                        // present and truthy, else the call itself.
                        let fn_obj = match call.get("function") {
                            Some(f) if is_truthy(f) => f,
                            _ => call,
                        };
                        // Python's `str(fn["name"])` raises KeyError on a missing name; here it reads
                        // as the empty string.
                        body.push(format!("<invoke name=\"{}\">", py_str(fn_obj.get("name"))));
                        // Python's arguments resolution: absent → {}, a string → JSON-parsed (blank →
                        // {}), and whatever remains must be an object.
                        let arguments = match fn_obj.get("arguments") {
                            None | Some(Value::Null) => Value::Object(Map::new()),
                            Some(Value::String(s)) => {
                                if s.trim().is_empty() {
                                    Value::Object(Map::new())
                                } else {
                                    serde_json::from_str::<Value>(s).map_err(|e| {
                                        TemplateRequestError {
                                            message: format!(
                                                "tool call arguments must be a JSON object or JSON object string: {e}"
                                            ),
                                        }
                                    })?
                                }
                            }
                            Some(other) => other.clone(),
                        };
                        let arguments = arguments.as_object().ok_or_else(|| TemplateRequestError {
                            message: "tool call arguments must be a JSON object or JSON object string"
                                .to_string(),
                        })?;
                        let mut keys: Vec<&String> = arguments.keys().collect();
                        if sort_keys {
                            keys.sort();
                        }
                        for k in keys {
                            let val = &arguments[k];
                            let val_text = match val {
                                Value::String(s) => s.clone(),
                                other => json_dumps(other, sort_keys),
                            };
                            body.push(format!("<parameter name=\"{k}\">"));
                            body.push(val_text);
                            body.push(PARAM_END.to_string());
                        }
                        body.push(format!("{INVOKE_END}\n"));
                    }
                    body.push(CALL_END.to_string());
                }
                body.push(END.to_string());
                body.push("\n".to_string());
            } else if role_name == "tool" {
                // Consecutive tool messages share one tool turn block.
                if i == 0 || messages[i - 1].get("role").and_then(|v| v.as_str()) != Some("tool") {
                    body.push(format!("{START}tool"));
                }
                body.push("\n".to_string());
                body.push(OUTPUT.to_string());
                body.push(text);
                body.push(OUTPUT_END.to_string());
                if i == n - 1 || messages[i + 1].get("role").and_then(|v| v.as_str()) != Some("tool") {
                    body.push(format!("{END}\n"));
                }
            }
            // A system message at index 0 contributes nothing here: the header block carries it.
        }

        let body_str = body.concat();
        let body_str = body_str.trim_matches('\n');
        if !body_str.is_empty() {
            parts.push(body_str.to_string());
        }

        if add_generation_prompt {
            let prefix = if thinking_off {
                format!("{THINK}{THINK_END}")
            } else {
                THINK.to_string()
            };
            parts.push("\n".to_string());
            parts.push(START.to_string());
            parts.push("assistant\n".to_string());
            parts.push(prefix);
        }

        Ok(parts.concat())
    }
}
