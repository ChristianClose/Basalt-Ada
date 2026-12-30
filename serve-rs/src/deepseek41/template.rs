#[allow(unused_imports)]
use super::*;

/// `enc.eos_token` — the end-of-sentence stop.
pub(super) const EOS: &str = enc::EOS_TOKEN;
/// `enc.thinking_end_token`.
pub(super) const THINK_END: &str = enc::THINKING_END;
/// `f"<{enc.dsml_token}{enc.tool_calls_block_name}>"` — `<｜DSML｜ calls>`.
pub(super) const CALLS_START: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
/// `f"</{enc.dsml_token}{enc.tool_calls_block_name}>"` — `</｜DSML｜ calls>`.
pub(super) const CALLS_END: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
/// `f"<{enc.dsml_token}{enc.tool_call_tag_name}"` — `<｜DSML｜ invoke`.
pub(super) const INVOKE_START: &str = "<\u{ff5c}DSML\u{ff5c} invoke";
/// `f"</{enc.dsml_token}{enc.tool_call_tag_name}>"` — `</｜DSML｜ invoke>`.
pub(super) const INVOKE_END: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
/// `f"<{enc.dsml_token}{enc.tool_parameter_tag_name}"` — `<｜DSML｜ parameter`.
pub(super) const PARAM_START: &str = "<\u{ff5c}DSML\u{ff5c} parameter";
/// `f"</{enc.dsml_token}{enc.tool_parameter_tag_name}>"` — `</｜DSML｜ parameter>`.
pub(super) const PARAM_END: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";
/// Between the answer and the call block.
pub(super) const CALLS_GAP: &str = "\n\n";
/// `CALLS_GAP + CALLS_START`.
pub(super) const CALLS_GAP_START: &str = "\n\n<\u{ff5c}DSML\u{ff5c} calls>";
/// `INVOKE_START + ' name="'`.
pub(super) const INVOKE_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
/// `PARAM_START + ' name="'`.
pub(super) const PARAM_PREFIX: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
/// `"\U000F2000"` — stands in for the DSML marker while a message is rendered.
pub(super) const DSML_MARK: &str = "\u{f2000}";
/// `_REASONING_HOLD`.
pub(super) const REASONING_HOLD: [&str; 3] = [THINK_END, CALLS_GAP_START, CALLS_START];
/// `_CONTENT_HOLD`.
pub(super) const CONTENT_HOLD: [&str; 2] = [CALLS_GAP_START, CALLS_START];
/// `_VALUE_HOLD`.
pub(super) const VALUE_HOLD: [&str; 1] = [PARAM_END];

/// `INVOKE_HEAD = re.compile(r'^' + re.escape(INVOKE_START) + r' name="([^"]*)">')`.
pub(super) static INVOKE_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("^{} name=\"([^\"]*)\">", regex::escape(INVOKE_START))).expect("INVOKE_HEAD")
});
/// `PARAM_HEAD = re.compile(r'^' + re.escape(PARAM_START) + r' name="([^"]*)" string="(true|false)">')`.
pub(super) static PARAM_HEAD: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("^{} name=\"([^\"]*)\" string=\"(true|false)\">", regex::escape(PARAM_START)))
        .expect("PARAM_HEAD")
});

/// Python's `_value`: a string parameter's text as it is, else JSON-decoded (the raw text on a parse failure).
pub(super) fn value(text: &str, is_string: bool) -> Value {
    if is_string {
        Value::String(text.to_string())
    } else {
        serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_string()))
    }
}

/// Python's `_encode_str(x)[1:-1]`: `encode_basestring` without the surrounding quotes.
pub(super) fn encode_inner(s: &str) -> String {
    let quoted = enc::encode_basestring(s);
    quoted[1..quoted.len() - 1].to_string()
}

/// Python's `EFFORTS.get(reasoning_effort, reasoning_effort)`: the frontend's words map onto the encoder's scale
/// and anything else passes through. A null and an absent effort are both the encoder's `None`.
pub(super) fn mapped_effort(reasoning_effort: Option<&Value>) -> Option<Value> {
    match reasoning_effort {
        None => None,
        Some(v) if v.is_null() => None,
        Some(Value::String(s)) if s.as_str() == "low" => Some(Value::String("low".into())),
        Some(Value::String(s)) if s.as_str() == "medium" => None,
        Some(Value::String(s)) if s.as_str() == "high" => Some(Value::String("high".into())),
        Some(Value::String(s)) if s.as_str() == "max" => Some(Value::String("max".into())),
        Some(other) => Some(other.clone()),
    }
}

// ─── the template (serve/models/deepseek41.py:42-64) ───────────────────────────────────────────────────────

/// Python's `DeepseekTemplate`: renders messages with DeepSeek's encoder, taking the same keyword arguments as
/// the Jinja template. There is no Jinja source (`uses_template_source` is false).
#[derive(Default)]
pub struct DeepseekTemplate;

impl DeepseekTemplate {
    pub fn new() -> Self {
        Self
    }

    /// Python's `DeepseekTemplate.render`. The named keyword arguments (`add_generation_prompt`,
    /// `enable_thinking`, `reasoning_effort`, `drop_thinking`) are read from `kwargs` with the Python defaults;
    /// every other key is ignored (Python's `**_`).
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, String> {
        let messages = messages
            .as_array()
            .ok_or_else(|| "messages must be a list".to_string())?;
        let mut msgs: Vec<Value> = messages.to_vec();
        if let Some(tools) = tools.and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
            let wrapped: Vec<Value> = tools
                .iter()
                .map(|t| json!({"type": "function", "function": t}))
                .collect();
            let first_is_system =
                msgs.first().and_then(|m| m.get("role")).and_then(Value::as_str) == Some("system");
            if first_is_system {
                if let Some(obj) = msgs[0].as_object_mut() {
                    obj.insert("tools".to_string(), Value::Array(wrapped));
                }
            } else {
                msgs.insert(0, json!({"role": "system", "content": "", "tools": wrapped}));
            }
        }
        // `mode = "thinking" if enable_thinking is not False else "chat"`: only the exact boolean false turns it off.
        let mode = if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) {
            "chat"
        } else {
            "thinking"
        };
        let effort = mapped_effort(kwargs.get("reasoning_effort"));
        let drop_thinking = kwargs.get("drop_thinking").and_then(Value::as_bool).unwrap_or(true);
        let add_generation_prompt =
            kwargs.get("add_generation_prompt").and_then(Value::as_bool).unwrap_or(true);
        let mut text = enc::encode_messages(&msgs, mode, &[], drop_thinking, effort.as_ref())?;
        if !add_generation_prompt {
            if let Some(last) = msgs.last() {
                let role = last.get("role").and_then(Value::as_str);
                if role == Some("user") || role == Some("tool") || role == Some("system") {
                    let head = enc::ASSISTANT_SP;
                    if let Some(cut) = text.rfind(head) {
                        let tail = &text[cut + head.len()..];
                        if tail == enc::THINKING_START || tail == THINK_END {
                            text = text[..cut].to_string();
                        }
                    }
                }
            }
        }
        Ok(text)
    }
}

// ─── the streaming parser (serve/models/deepseek41.py:76-360) ──────────────────────────────────────────────
