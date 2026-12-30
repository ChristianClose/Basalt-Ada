#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------- JSON (Python-compatible)

/// Renders a JSON value the way `json.dumps(value, ensure_ascii=False)` does: `, ` between
/// items and `: ` between key and value, non-ASCII passed through. Used for tool schemas and
/// for stringifying non-string argument values.
pub fn py_json_dump(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_json_dump).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, val)| {
                    format!("{}: {}", serde_json::to_string(k).unwrap(), py_json_dump(val))
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

/// A value as text: a string verbatim, anything else as its JSON. Matches `_as_text`.
pub(super) fn as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_json_dump(other),
    }
}

/// Python truthiness, as the request-side checks in `serve/frontend.py` use it: null, false, 0,
/// "" and the empty containers are false, everything else is true.
pub fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else {
                n.as_f64().map(|f| f != 0.0).unwrap_or(true)
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(obj) => !obj.is_empty(),
    }
}

/// A request field as a list of objects: absent or null is empty, a double-encoded JSON string is
/// decoded, and anything else is an error naming the field. Mirrors `_object_list` in
/// `serve/frontend.py`.
pub fn object_list(value: Option<&Value>, name: &str) -> Result<Vec<Value>, String> {
    let value = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(v) => v,
    };
    let decoded = match value {
        Value::String(text) => serde_json::from_str::<Value>(text).map_err(|_| {
            format!("{name} must be a list of objects (a string was sent that is not JSON)")
        })?,
        other => other.clone(),
    };
    match decoded.as_array() {
        Some(items) if items.iter().all(Value::is_object) => Ok(items.clone()),
        _ => Err(format!("{name} must be a list of objects")),
    }
}

// --------------------------------------------- request-side thinking controls

/// A JSON value as Python's `repr()` prints it, for the request-side error texts that name a value
/// with `{value!r}`: strings in single quotes (switching to double quotes when the string holds a
/// single quote), whole numbers bare, and `True`/`False`/`None`.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => py_number_repr(n),
        Value::String(s) => py_string_repr(s),
        other => py_json_dump(other),
    }
}

pub(super) fn py_number_repr(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    match n.as_f64() {
        // Python's float repr always shows a fraction or an exponent; whole numbers gain a `.0`.
        Some(f) if f.is_finite() && f.fract() == 0.0 => format!("{f:.1}"),
        Some(f) => format!("{f}"),
        None => n.to_string(),
    }
}

pub(super) fn py_string_repr(s: &str) -> String {
    // Python picks the quote: single quotes, unless the string holds a single quote and no double
    // quote, in which case it uses double quotes.
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// What one source of a thinking control resolves to: thinking off, a named client tier, a whole
/// number 1-100 (a DeepSeek notion), or nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum EffortChoice {
    None,
    Off,
    Tier(&'static str),
    Number(i64),
}

/// A thinking token budget's level caps: up to `BUDGET_LOW_TOKENS` is low, up to
/// `BUDGET_MEDIUM_TOKENS` is medium, above that is high. Mirrors `budget_effort` in
/// `serve/frontend.py`.
pub(super) const BUDGET_LOW_TOKENS: i64 = 2048;
pub(super) const BUDGET_MEDIUM_TOKENS: i64 = 8192;
/// The whole-number range a client may name as an effort level.
pub(super) const EFFORT_NUMBER_MIN: i64 = 1;
pub(super) const EFFORT_NUMBER_MAX: i64 = 100;

/// A thinking token budget as a level: up to 2048 low, up to 8192 medium, else high. Mirrors
/// `budget_effort` in `serve/frontend.py`.
pub(crate) fn budget_effort(tokens: i64) -> &'static str {
    if tokens <= BUDGET_LOW_TOKENS {
        "low"
    } else if tokens <= BUDGET_MEDIUM_TOKENS {
        "medium"
    } else {
        "high"
    }
}

/// A client's `reasoning_effort` as a control; an unknown value is a 400. Mirrors `effort_kwargs`
/// in `serve/frontend.py`.
pub fn effort_kwargs(value: &Value) -> Result<EffortChoice, String> {
    if value.is_null() || value.as_str() == Some("") {
        return Ok(EffortChoice::None);
    }
    // Only the boolean False turns thinking off — not 0.
    if value.as_bool() == Some(false) {
        return Ok(EffortChoice::Off);
    }
    let key = as_text(value).trim().to_lowercase();
    // A whole number 1-100 names a level number; the dialect takes a number or refuses it.
    if !key.is_empty() && key.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(number) = key.parse::<i64>() {
            if (EFFORT_NUMBER_MIN..=EFFORT_NUMBER_MAX).contains(&number) {
                return Ok(EffortChoice::Number(number));
            }
        }
    }
    match key.as_str() {
        "none" | "off" | "disabled" | "false" | "no_think" => Ok(EffortChoice::Off),
        "minimal" => Ok(EffortChoice::Tier("minimal")),
        "low" => Ok(EffortChoice::Tier("low")),
        "medium" => Ok(EffortChoice::Tier("medium")),
        "high" => Ok(EffortChoice::Tier("high")),
        "xhigh" | "max" | "maximum" => Ok(EffortChoice::Tier("max")),
        _ => Err(format!(
            "unknown reasoning effort {}: use none, low, medium, high or max",
            py_repr(value)
        )),
    }
}

/// llama.cpp's `reasoning_budget` as a control: 0 is thinking off, -1 (any negative) is unbounded
/// (the model's highest level), and N > 0 is a token budget. Mirrors `llama_budget` in
/// `serve/frontend.py`.
pub(super) fn llama_budget(value: &Value) -> Result<EffortChoice, String> {
    if value.is_null() {
        return Ok(EffortChoice::None);
    }
    let whole = match value {
        Value::Bool(_) => None, // a boolean is not a whole number
        Value::Number(n) => n.as_f64().and_then(|f| {
            if f.is_finite() && f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                Some(f as i64)
            } else {
                None
            }
        }),
        _ => None,
    };
    match whole {
        Some(0) => Ok(EffortChoice::Off),
        Some(n) if n < 0 => Ok(EffortChoice::Tier("max")),
        Some(n) => Ok(EffortChoice::Tier(budget_effort(n))),
        None => Err(format!(
            "reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {}",
            py_repr(value)
        )),
    }
}

/// Applies one source's control to the kwargs being assembled: off sets `enable_thinking: false`, a
/// level sets `reasoning_effort`, and a later source overwrites the key it set — the dict merge of
/// `openai_to_messages`.
pub(super) fn apply_effort(choice: EffortChoice, off: &mut bool, level: &mut Option<Value>) {
    match choice {
        EffortChoice::None => {}
        EffortChoice::Off => *off = true,
        EffortChoice::Tier(tier) => *level = Some(Value::String(tier.to_string())),
        EffortChoice::Number(number) => *level = Some(serde_json::json!(number)),
    }
}

/// The request fields `openai_to_messages` reads to resolve the thinking controls.
pub struct ThinkingRequest<'a> {
    pub reasoning_budget: Option<&'a Value>,
    pub reasoning_effort: Option<&'a Value>,
    pub reasoning: Option<&'a Value>,
    pub enable_thinking: Option<&'a Value>,
    pub chat_template_kwargs: Option<&'a Value>,
}

/// The template kwargs `openai_to_messages` resolves the request's thinking controls to.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThinkingKwargs {
    /// `enable_thinking: false` — some source turned thinking off. Never `Some(true)`: these
    /// checks only ever set it false.
    pub enable_thinking: Option<bool>,
    /// `reasoning_effort` — the client tier a control named ("minimal", "low", "medium", "high" or
    /// "max"), or a whole number 1-100. Absent when thinking is off.
    pub reasoning_effort: Option<Value>,
    /// `preserve_reasoning` — keep earlier turns' thinking in the prompt.
    pub preserve_reasoning: Option<bool>,
}

/// Resolves the request's thinking controls to template kwargs, strongest first: off from any field
/// (enable_thinking false, an effort of none, reasoning_budget 0, a "reasoning" with
/// {"enabled": false}), then chat_template_kwargs.reasoning_effort, the top-level "reasoning_effort"
/// or the Responses-style "reasoning": {"effort": ...}, and last the level a reasoning_budget
/// implies. Mirrors the kwargs chain of `openai_to_messages` in `serve/frontend.py`.
pub fn thinking_kwargs(req: &ThinkingRequest) -> Result<ThinkingKwargs, String> {
    let mut off = false;
    let mut level: Option<Value> = None;

    // `reasoning` is used only when it is an object; otherwise it is empty.
    let reasoning = req.reasoning.filter(|v| v.is_object()).cloned().unwrap_or_default();
    // `chat_template_kwargs`: absent or null is empty; a non-object is a 400.
    let template_kw = match req.chat_template_kwargs {
        None | Some(Value::Null) => Value::Object(Default::default()),
        Some(v) if v.is_object() => v.clone(),
        Some(_) => return Err("chat_template_kwargs must be an object".to_string()),
    };

    // kwargs = {**llama_budget(reasoning_budget), **effort_kwargs(reasoning_effort or reasoning.effort)}
    if let Some(budget) = req.reasoning_budget {
        apply_effort(llama_budget(budget)?, &mut off, &mut level);
    }
    let named: Option<&Value> = match req.reasoning_effort {
        Some(v) if is_truthy(v) => Some(v),
        _ => reasoning.get("effort"),
    };
    if let Some(named) = named {
        apply_effort(effort_kwargs(named)?, &mut off, &mut level);
    }

    // The generic off switches: only the boolean False counts.
    if reasoning.get("enabled") == Some(&Value::Bool(false)) {
        off = true;
    }
    if req.enable_thinking == Some(&Value::Bool(false)) {
        off = true;
    }
    // chat_template_kwargs.reasoning_effort overwrites the named level.
    if let Some(v) = template_kw.get("reasoning_effort") {
        apply_effort(effort_kwargs(v)?, &mut off, &mut level);
    }
    // chat_template_kwargs.thinking is Qwen4's own name for enable_thinking and wins over it.
    let tk_enable = template_kw.get("enable_thinking");
    let tk_thinking = template_kw.get("thinking");
    if tk_enable.is_some() && tk_thinking.is_none() && !is_truthy(tk_enable.unwrap()) {
        off = true;
    } else if tk_thinking.is_some() && !is_truthy(tk_thinking.unwrap()) {
        off = true;
    }

    // Thinking off from any field discards the named level.
    if off {
        level = None;
    }
    let mut kwargs = ThinkingKwargs {
        enable_thinking: if off { Some(false) } else { None },
        reasoning_effort: level,
        preserve_reasoning: None,
    };

    // chat_template_kwargs.preserve_reasoning.
    match template_kw.get("preserve_reasoning") {
        None | Some(Value::Null) => {}
        Some(Value::Bool(keep)) => kwargs.preserve_reasoning = Some(*keep),
        Some(other) => {
            return Err(format!(
                "preserve_reasoning: expected true or false, not {}",
                py_repr(other)
            ))
        }
    }
    Ok(kwargs)
}

/// The kwargs as the Qwen4 encoder takes them: the client tier through the dialect's `effort_level`
/// (max and xhigh are xhigh, medium runs as high) and `minimal_off` (Qwen4 has no `minimal` level,
/// so minimal is thinking off), and a request naming nothing gets the encoder's default. Mirrors
/// `Qwen4.effort_level` + `Service.minimal_off` + the encoder's `THINKING_MAPPING` default.
pub fn thinking_effort(kwargs: &ThinkingKwargs) -> Result<ReasoningEffort, String> {
    if kwargs.enable_thinking == Some(false) {
        return Ok(ReasoningEffort::Off);
    }
    match &kwargs.reasoning_effort {
        None => Ok(ReasoningEffort::High),
        Some(Value::String(tier)) => match tier.as_str() {
            "max" | "xhigh" => Ok(ReasoningEffort::XHigh),
            "high" | "medium" => Ok(ReasoningEffort::High),
            "low" => Ok(ReasoningEffort::Low),
            // minimal_off: Qwen4 has no minimal level, so minimal is thinking off.
            "minimal" => Ok(ReasoningEffort::Off),
            other => Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(&Value::String(other.to_string()))
            )),
        },
        // A whole number is a DeepSeek notion; the Qwen4 encoder refuses it.
        Some(number) => Err(format!(
            "unknown reasoning effort {}: use none, low, medium, high or max",
            py_repr(number)
        )),
    }
}
