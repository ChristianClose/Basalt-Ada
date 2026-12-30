//! The Qwen4 chat-protocol encoder — a port of `serve/models/qwen4_encoding.py` and the
//! `Qwen4Template.render_spans` bridge in `serve/models/qwen4.py`.
//!
//! Input is OpenAI-compatible messages (plus optional tools); the output is the prompt the
//! engine tokenizes, together with the `plain` byte spans (data regions whose control-token
//! text must be read as text) and `cut` offsets (segment boundaries, where the engine's
//! tokenizer starts afresh). Qwen4 has no Jinja template: the prompt is built here, in pure
//! logic, so it is fully unit-testable without the engine or a GPU.
//!
//! Control tokens are emitted as `allow_special` segments; everything a client sent is a
//! data segment, so user text cannot inject a control token.

// Staged module: `Qwen4Parser`, the `Qwen4` dialect and the encoder's `from_label` / call `id` are
// ahead of their consumer — the service layer (p4-router-service), which picks a dialect via
// `dialect_for` and drives its parser — so the dead-code warnings they would raise are owned by that
// task.
#![allow(dead_code)]

use serde_json::Value;

// ---------------------------------------------------------------- control tokens

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

/// The prose that introduces the tool schemas in a system turn.
const TOOLS_PROSE_OPEN: &str = "# Tools\n\n\
     You may call one or more functions to assist with the user query.\n\n\
     You are provided with function signatures within <tools></tools> XML tags:\n\
     <tools>\n";
/// The prose that closes the tool schemas and shows the call format.
const TOOLS_PROSE_CLOSE: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
/// The example call shown inside the tools block.
const TOOLS_EXAMPLE_BODY: &str = "<function={function-name}>\n\
     <parameter={parameter-name}>\n\
     {parameter-value}\n\
     </parameter>\n\
     </function>\n";
/// The system message injected when a conversation carries tool schemas.
const DEFAULT_TOOL_SYSTEM: &str = "";

// ---------------------------------------------------------------- segments

/// One contiguous chunk of the rendered conversation. `allow_special` marks protocol
/// scaffolding (control tokens are recognised); data segments carry `false` so a client
/// cannot inject a control token.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
}

// ---------------------------------------------------------------- reasoning effort

/// The reasoning-effort levels the Qwen4 encoder understands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn label(self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }

    pub fn from_label(s: &str) -> Option<Self> {
        match s {
            "xhigh" => Some(ReasoningEffort::XHigh),
            "high" => Some(ReasoningEffort::High),
            "low" => Some(ReasoningEffort::Low),
            "off" => Some(ReasoningEffort::Off),
            _ => None,
        }
    }
}

/// Maps `(enable_thinking, reasoning_effort)` to the effective effort, or `None` for a
/// conflict. Mirrors `Qwen4ChatEncoder.THINKING_MAPPING`.
fn thinking_mapping(
    enable: Option<bool>,
    effort: Option<ReasoningEffort>,
) -> Option<ReasoningEffort> {
    use ReasoningEffort::*;
    match (enable, effort) {
        (None, None) => Some(High),
        (None, Some(Off)) => Some(Off),
        (None, Some(Low)) => Some(Low),
        (None, Some(High)) => Some(High),
        (None, Some(XHigh)) => Some(XHigh),
        (Some(false), None) => Some(Off),
        (Some(false), Some(Off)) => Some(Off),
        (Some(false), Some(_)) => None, // an effort other than "off" conflicts with thinking off
        (Some(true), None) => Some(High),
        (Some(true), Some(Off)) => None,
        (Some(true), Some(Low)) => Some(Low),
        (Some(true), Some(High)) => Some(High),
        (Some(true), Some(XHigh)) => Some(XHigh),
    }
}

/// Validates and resolves the thinking controls to one effective effort.
pub fn normalize_thinking_controls(
    enable: Option<bool>,
    effort: Option<ReasoningEffort>,
) -> Result<ReasoningEffort, String> {
    thinking_mapping(enable, effort).ok_or_else(|| {
        format!(
            "conflicting thinking settings: enable_thinking={enable:?} reasoning_effort={effort:?}"
        )
    })
}

// ---------------------------------------------------------------- messages

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug)]
pub enum ContentPart {
    Text(String),
    Image,
    Video,
    Audio,
}

#[derive(Clone, Debug)]
pub enum Content {
    Plain(String),
    Parts(Vec<ContentPart>),
    Empty,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Value,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub content: Content,
    pub reasoning_content: Option<Value>,
    pub tool_calls: Vec<ToolCall>,
}

impl Message {
    /// Parses one OpenAI-compatible message object: the request-side checks of
    /// `openai_to_messages` in `serve/frontend.py` (role, `reasoning_content`, tool-call
    /// validation and argument normalisation) plus the encoder's supported-role check.
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let role = match v.get("role").and_then(Value::as_str) {
            Some(role) if !role.is_empty() => role,
            _ => return Err("each message must have a string role".to_string()),
        };
        let role = match role {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => {
                return Err(format!(
                    "unsupported message role: '{other}', expected ('system', 'user', 'assistant', 'tool')"
                ))
            }
        };
        // `reasoning_content` must be a string; an empty one is as good as absent. The encoder also
        // accepts a `reasoning` alias, but the frontend drops that field before the encoder sees it.
        let reasoning = match v.get("reasoning_content") {
            None | Some(Value::Null) => None,
            Some(rc) => match rc.as_str() {
                Some(text) if !text.is_empty() => Some(rc.clone()),
                Some(_) => None,
                None => return Err("reasoning_content must be a string".to_string()),
            },
        };
        let content = parse_content(v.get("content"))?;
        let mut tool_calls = Vec::new();
        if let Some(calls) = v.get("tool_calls").filter(|calls| is_truthy(calls)) {
            for call in object_list(Some(calls), "tool_calls")? {
                tool_calls.push(parse_tool_call(&call)?);
            }
        }
        Ok(Message { role, content, reasoning_content: reasoning, tool_calls })
    }
}

fn parse_content(value: Option<&Value>) -> Result<Content, String> {
    // `_parts_of`: absent is empty and a string is itself; a bare object is a one-item list; a
    // number or a bool is none of those and is refused.
    match value {
        None | Some(Value::Null) => Ok(Content::Empty),
        Some(Value::String(text)) => Ok(Content::Plain(text.clone())),
        Some(Value::Object(obj)) => {
            // A bare object is a one-item list, then the list path.
            let one = vec![Value::Object(obj.clone())];
            content_of_parts(&one)
        }
        Some(Value::Array(items)) => content_of_parts(items),
        Some(_) => Err("content must be a string, list, or object".to_string()),
    }
}

/// The list form of content, as the Qwen4 encoder takes it: the encoder reads a list of text parts
/// part by part, so each text part becomes its own segment and each image, video or audio part its
/// media control tokens. A text part whose text is neither a string nor absent is refused; a part
/// that is not an object is skipped, as `_parts_of` skips it.
fn content_of_parts(parts: &[Value]) -> Result<Content, String> {
    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let obj = match part {
            Value::Object(obj) => obj,
            _ => continue,
        };
        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match kind {
            "image" | "image_url" | "input_image" => out.push(ContentPart::Image),
            "video" | "video_url" | "input_video" => out.push(ContentPart::Video),
            "audio" | "audio_url" => out.push(ContentPart::Audio),
            // text / input_text / a part with no type but a "text" field.
            "text" | "input_text" | "" => match obj.get("text") {
                None | Some(Value::Null) => out.push(ContentPart::Text(String::new())),
                Some(Value::String(text)) => out.push(ContentPart::Text(text.clone())),
                Some(_) => return Err("content text must be a string".to_string()),
            },
            // Unknown parts are stringified defensively as data.
            _ => out.push(ContentPart::Text(py_json_dump(part))),
        }
    }
    Ok(Content::Parts(out))
}

/// Qwen4's template takes a system turn only first (`Dialect.late_system` in `serve/models`): a
/// system or developer message after the first is sent as the user's in its place, so the prompt
/// before it is unchanged and the cache survives. Muse Glimmer and Mistral 5 set this true.
pub const LATE_SYSTEM: bool = false;

/// Places the system messages after the first, mirroring `place_late_system` in `serve/frontend.py`.
/// `keep` (the dialect's `late_system`): a template that takes a system turn anywhere keeps a later
/// system message that is plain text; one that holds a picture — or one that takes a system turn
/// only first, as Qwen4 does — sends it as the user's in its place.
pub fn place_late_system(messages: Vec<Message>, keep: bool) -> Vec<Message> {
    messages
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let late = m.role == Role::System && i > 0;
            let keeps_role = keep && matches!(m.content, Content::Plain(_));
            if late && !keeps_role {
                Message { role: Role::User, ..m }
            } else {
                m
            }
        })
        .collect()
}

/// Empties the thinking of the assistant turns before the last user turn, as the encoder's
/// `normalize_messages` does when `preserve_thinking` is false: a tool or system message does not
/// begin a new user task, and with no user turn at all the reasoning is all retained rather than
/// guessing a history boundary. Mirrors `Qwen4ChatEncoder.normalize_messages` in `serve`.
pub fn drop_history_reasoning(messages: &mut [Message]) {
    let last_user = messages.iter().rposition(|m| m.role == Role::User);
    if let Some(last_user) = last_user {
        for m in messages.iter_mut().take(last_user) {
            if m.role == Role::Assistant {
                m.reasoning_content = Some(Value::Array(Vec::new()));
            }
        }
    }
}

/// Parses one entry of an assistant message's `tool_calls`, mirroring the conversion loop of
/// `openai_to_messages` and `_checked_tool_call` in `serve/frontend.py`: a present "function" must
/// be an object, the name must be a non-empty string, and the arguments are normalised to an
/// object — a JSON string is decoded (an empty one is `{}`, one that does not parse stays as
/// written) and anything that is not an object is wrapped under `"arguments"`.
fn parse_tool_call(v: &Value) -> Result<ToolCall, String> {
    // `c.get("function", c)`: a present "function" that is not an object is the list-shape error,
    // not a silent fallback to the bare shape.
    let fn_obj = match v.get("function") {
        Some(f) if f.is_object() => f,
        Some(_) => {
            return Err("tool_calls must be a list of objects (each with a \"function\" object)".to_string())
        }
        None => v,
    };
    let name = match fn_obj.get("name").and_then(Value::as_str) {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => return Err("each tool call must have a string name".to_string()),
    };
    let mut arguments = fn_obj.get("arguments").cloned().unwrap_or(Value::Null);
    if let Value::String(text) = &arguments {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            arguments = serde_json::json!({});
        } else if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            arguments = parsed;
        }
    }
    let arguments = match arguments {
        Value::Null => serde_json::json!({}),
        Value::Object(_) => arguments,
        other => serde_json::json!({"arguments": other}),
    };
    let id = v.get("id").and_then(Value::as_str).map(str::to_string);
    Ok(ToolCall { id, name, arguments })
}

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
fn as_text(value: &Value) -> String {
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

fn py_number_repr(n: &serde_json::Number) -> String {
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

fn py_string_repr(s: &str) -> String {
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
const BUDGET_LOW_TOKENS: i64 = 2048;
const BUDGET_MEDIUM_TOKENS: i64 = 8192;
/// The whole-number range a client may name as an effort level.
const EFFORT_NUMBER_MIN: i64 = 1;
const EFFORT_NUMBER_MAX: i64 = 100;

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
fn llama_budget(value: &Value) -> Result<EffortChoice, String> {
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
fn apply_effort(choice: EffortChoice, off: &mut bool, level: &mut Option<Value>) {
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

// ---------------------------------------------------------------- the encoder

/// Builds the rendered conversation. Mirrors `Qwen4ChatEncoder.encode`.
pub fn encode(
    messages: &[Message],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<Vec<EncodeSegment>, String> {
    let effort = normalize_thinking_controls(enable_thinking, reasoning_effort)?;
    let tools_norm = normalize_tools(tools);

    let mut msgs: Vec<Message> = messages.to_vec();

    // The effort instruction leads the conversation as a system turn.
    let effort_instruction = format!("Reasoning effort is set to {}.", effort.label());
    msgs.insert(0, Message {
        role: Role::System,
        content: Content::Plain(effort_instruction),
        reasoning_content: None,
        tool_calls: Vec::new(),
    });

    // Decide where the tool schemas go, synthesising a leading system turn if needed.
    let mut tools_target: Option<usize> = None;
    if !tools_norm.is_empty() {
        let has_system = msgs.first().map_or(false, |m| m.role == Role::System);
        if !has_system {
            msgs.insert(0, Message {
                role: Role::System,
                content: Content::Plain(DEFAULT_TOOL_SYSTEM.to_string()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            });
        }
        tools_target = Some(0);
    }

    let mut segs: Vec<EncodeSegment> = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        match m.role {
            Role::System => render_system(
                &mut segs,
                m,
                if Some(i) == tools_target { Some(&tools_norm) } else { None },
            ),
            Role::User => render_user(&mut segs, m),
            Role::Assistant => render_assistant(&mut segs, m),
            Role::Tool => render_tool(&mut segs, m),
        }
    }

    if add_generation_prompt {
        push(&mut segs, &format!("{IM_START}assistant\n"), true);
        push(&mut segs, THINK_OPEN, true);
        if effort == ReasoningEffort::Off {
            push(&mut segs, THINK_CLOSE, true);
        }
    }
    Ok(segs)
}

fn push(segs: &mut Vec<EncodeSegment>, text: &str, allow_special: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(EncodeSegment { text: text.to_string(), allow_special });
}

fn normalize_tools(tools: Option<&[Value]>) -> Vec<Value> {
    match tools {
        None => Vec::new(),
        Some(list) => list
            .iter()
            .map(|t| {
                if t.get("type").and_then(Value::as_str) == Some("function") && t.get("function").is_some() {
                    t.clone()
                } else if let Some(function) = t.get("function") {
                    serde_json::json!({ "type": "function", "function": function })
                } else {
                    serde_json::json!({ "type": "function", "function": t })
                }
            })
            .collect(),
    }
}

fn render_system(segs: &mut Vec<EncodeSegment>, m: &Message, tools: Option<&[Value]>) {
    push(segs, &format!("{IM_START}system\n"), true);
    let mut content_segs: Vec<EncodeSegment> = Vec::new();
    render_content(&mut content_segs, &m.content);
    let has_text = content_segs.iter().any(|s| !s.text.is_empty());
    segs.extend(content_segs);
    if let Some(tools) = tools {
        if !tools.is_empty() {
            // Zero-text cache anchors must not introduce a separator.
            if has_text {
                push(segs, "\n\n", true);
            }
            render_tools_block(segs, tools);
        }
    }
    push(segs, &format!("{IM_END}\n"), true);
}

fn render_user(segs: &mut Vec<EncodeSegment>, m: &Message) {
    push(segs, &format!("{IM_START}user\n"), true);
    render_content(segs, &m.content);
    push(segs, &format!("{IM_END}\n"), true);
}

fn render_tool(segs: &mut Vec<EncodeSegment>, m: &Message) {
    push(segs, &format!("{IM_START}tool\n"), true);
    render_content(segs, &m.content);
    push(segs, &format!("\n{IM_END}\n"), true);
}

fn render_assistant(segs: &mut Vec<EncodeSegment>, m: &Message) {
    push(segs, &format!("{IM_START}assistant\n"), true);

    // The content block, trimmed at its outer data-segment boundaries for cache stability.
    let mut content_block: Vec<EncodeSegment> = Vec::new();
    render_content(&mut content_block, &m.content);
    for seg in content_block.iter_mut() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_start().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in content_block.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_end().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }

    // Every historical assistant turn carries exactly one tight think block.
    let reasoning_text = reasoning_to_text(m.reasoning_content.as_ref()).trim().to_string();
    push(segs, THINK_OPEN, true);
    push(segs, &reasoning_text, false);
    // The close token is always a control token; its `trainable` flag does not affect the prompt.
    push(segs, THINK_CLOSE, true);

    for seg in content_block {
        segs.push(seg);
    }
    for call in &m.tool_calls {
        segs.extend(tool_call_segments(call));
    }

    push(segs, IM_END, true);
    push(segs, "\n", true);
}

fn tool_call_segments(call: &ToolCall) -> Vec<EncodeSegment> {
    let pairs = normalize_arguments(&call.arguments);
    let mut body = String::from("<function=");
    body.push_str(&call.name);
    body.push_str(">\n");
    for (k, v) in &pairs {
        body.push_str("<parameter=");
        body.push_str(k);
        body.push_str(">\n");
        body.push_str(v);
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    vec![
        EncodeSegment { text: format!("{TOOL_CALL_OPEN}\n"), allow_special: true },
        EncodeSegment { text: body, allow_special: false },
        EncodeSegment { text: TOOL_CALL_CLOSE.to_string(), allow_special: true },
    ]
}

/// Normalizes tool arguments to an ordered list of (key, value) pairs. Accepts a JSON string,
/// an object, or a list of objects. Mirrors `_normalize_arguments`.
fn normalize_arguments(arguments: &Value) -> Vec<(String, String)> {
    let parsed = match arguments {
        Value::Null => return Vec::new(),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Vec::new();
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(v) => v,
                Err(_) => return vec![(String::new(), s.clone())],
            }
        }
        other => other.clone(),
    };
    match parsed {
        Value::Object(obj) => obj
            .iter()
            .map(|(k, v)| (k.clone(), as_text(v)))
            .collect(),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                if let Value::Object(obj) = item {
                    pairs.extend(obj.iter().map(|(k, v)| (k.clone(), as_text(v))));
                }
            }
            pairs
        }
        other => vec![(String::new(), as_text(&other))],
    }
}

/// Collapses `reasoning_content` to the inner text of the think block. Mirrors
/// `_reasoning_to_text`.
fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    match reasoning {
        None => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj) => {
                        let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                        if kind.is_empty() || kind == "text" {
                            out.push_str(obj.get("text").and_then(Value::as_str).unwrap_or(""));
                        } else {
                            out.push_str(&py_json_dump(part));
                        }
                    }
                    other => out.push_str(&py_json_dump(other)),
                }
            }
            out
        }
        Some(other) => py_json_dump(other),
    }
}

fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[Value]) {
    push(segs, TOOLS_PROSE_OPEN, true);
    for tool in tools {
        push(segs, &py_json_dump(tool), false);
        push(segs, "\n", true);
    }
    push(segs, TOOLS_PROSE_CLOSE, true);
    push(segs, &format!("{TOOL_CALL_OPEN}\n"), true);
    push(segs, TOOLS_EXAMPLE_BODY, false);
    push(segs, TOOL_CALL_CLOSE, true);
}

fn render_content(segs: &mut Vec<EncodeSegment>, content: &Content) {
    match content {
        Content::Empty => {}
        Content::Plain(text) => push(segs, text, false),
        Content::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text(t) => push(segs, t, false),
                    ContentPart::Image => {
                        push(segs, &format!("{VISION_START}{IMAGE_PAD}{VISION_END}"), true)
                    }
                    ContentPart::Video => {
                        push(segs, &format!("{VISION_START}{VIDEO_PAD}{VISION_END}"), true)
                    }
                    ContentPart::Audio => {
                        push(segs, &format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"), true)
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- the GENT bridge

/// The rendered prompt plus the `plain` byte spans (data regions) and `cut` offsets (segment
/// boundaries) the engine's GENT line carries. Mirrors `Qwen4Template.render_spans`, with
/// byte offsets computed directly (Rust strings are UTF-8).
pub fn render_spans(
    messages: &[Message],
    tools: Option<&[Value]>,
    add_generation_prompt: bool,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), String> {
    let segments = encode(messages, tools, add_generation_prompt, enable_thinking, reasoning_effort)?;
    let mut prompt = String::new();
    let mut plain: Vec<(usize, usize)> = Vec::new();
    let mut cuts: Vec<usize> = Vec::new();
    let mut at = 0usize;
    for seg in &segments {
        if seg.text.is_empty() {
            continue;
        }
        if !seg.allow_special {
            plain.push((at, at + seg.text.len()));
        }
        prompt.push_str(&seg.text);
        at += seg.text.len();
        cuts.push(at);
    }
    cuts.pop(); // the final boundary is not a cut
    Ok((prompt, plain, cuts))
}

// ─── The Qwen4 dialect (serve/models/qwen4.py) ───────────────────────────────────────────

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};

/// Python's `QWEN4_PROTOCOL`: the value of the pack's `CHAT_PROTOCOL_KEY` that says its chat is
/// written in Qwen4's protocol.
pub const QWEN4_PROTOCOL: &str = "qwen4";

/// Python's `Qwen4Template`: renders messages with Qwen4's own encoder (it has no Jinja template),
/// taking the keyword arguments of that Jinja template: `enable_thinking`, `reasoning_effort`
/// (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400.
pub struct Qwen4Template;

impl Qwen4Template {
    /// Python's `Qwen4Template.source`.
    pub const SOURCE: &'static str = "qwen4 encoder (serve/models/qwen4_encoding.py)";

    /// Python's `Qwen4Template.render`: the prompt alone (the first element of `render_spans`).
    pub fn render(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<String, TemplateRequestError> {
        self.render_spans(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )
        .map(|(prompt, _, _)| prompt)
    }

    /// Python's `Qwen4Template.render_spans`: `(prompt, plain, cuts)` — the encoder's segments
    /// joined, the character spans of its data segments (their control-token text is text) and the
    /// offsets between segments. Delegates to the [`render_spans`] bridge above.
    pub fn render_spans(
        &self,
        messages: &[Message],
        tools: Option<&[Value]>,
        add_generation_prompt: bool,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), TemplateRequestError> {
        render_spans(
            messages,
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
        )
        .map_err(|message| TemplateRequestError { message })
    }
}

/// Python's `Qwen4`: `Qwen4-35B-A3B` — the same tool calls as Qwen3.5, thinking written compactly,
/// the effort in the system turn (xhigh, high, low or off) and the tool results in their own role.
///
/// In Python this subclasses `Qwen`; here it COMPOSES a [`crate::qwen::Qwen`] and delegates the
/// behaviour it inherits to it, the counterpart of Python's `super()` calls.
pub struct Qwen4 {
    base: crate::qwen::Qwen,
}

impl Qwen4 {
    pub fn new() -> Self {
        Self {
            base: crate::qwen::Qwen::new(),
        }
    }

    /// Python's `Qwen4.template`: the model's own encoder has no Jinja source, so the supplied
    /// template is ignored.
    pub fn template(&self, _source: &str) -> Qwen4Template {
        Qwen4Template
    }

    /// Python's `Qwen4.parser`: the reference parser that reads the reply by control token.
    pub fn parser(&self, thinking: bool, tools: &[Value], stream_tools: bool) -> Qwen4Parser {
        Qwen4Parser::new(thinking, tools, stream_tools)
    }

    /// Python's `Qwen4.parser_for_prompt`: the parser starts where the prompt left off, so this is
    /// just [`Qwen4::parser`].
    pub fn parser_for_prompt(
        &self,
        prompt: &str,
        tokenizer: &crate::tokenizer::Tokenizer,
        thinking: bool,
        tools: &[Value],
        stream_tools: bool,
    ) -> Qwen4Parser {
        let _ = (prompt, tokenizer);
        self.parser(thinking, tools, stream_tools)
    }
}

impl Dialect for Qwen4 {
    /// Python's `Qwen4.parser`: the Qwen4 reply parser (an `OutputParser` subclass, so `is_base`).
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Qwen4Parser::new(thinking, tools.unwrap_or(&[]), stream_tools))
    }

    fn name(&self) -> &'static str {
        "qwen4"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn reasoning_close(&self) -> &'static str {
        "</think>"
    }

    fn reasoning_wrap_up(&self) -> &'static str {
        "\n\nI have thought about this long enough; time to give my answer.</think>"
    }

    fn effort_turn(&self) -> &'static str {
        ""
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &MARKED
    }

    fn video_max_tokens(&self) -> usize {
        // the video processor's own budget (video_preprocessor_config.json's longest_edge)
        12288
    }

    // ---- inherited from Qwen (Python's `super()`), delegated to the composed base ----

    fn stop_texts(&self) -> &'static [&'static str] {
        self.base.stop_texts()
    }

    fn video_pad(&self) -> &'static str {
        self.base.video_pad()
    }

    fn video_marker(&self) -> &'static str {
        self.base.video_marker()
    }

    fn grammar_bans_thinking(&self) -> bool {
        self.base.grammar_bans_thinking()
    }

    fn caps(&self) -> Caps {
        self.base.caps()
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        self.base.forced_opening(name)
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        self.base.literal_tags(controls)
    }

    // ---- Qwen4's own ----

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Qwen4's processor replaces only the marker's pad, so the template's own start and end
        // stay around the groups.
        format!(
            "<|vision_start|>{}<|vision_end|>",
            self.base.video_text(times, rows)
        )
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is
        // high, its default.
        if level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some() {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) => match text.as_str() {
                "max" | "xhigh" => Value::String("xhigh".to_string()),
                "high" | "medium" => Value::String("high".to_string()),
                "low" => Value::String("low".to_string()),
                other => Value::String(other.to_string()),
            },
            other => other.clone(),
        })
    }
}

/// Python's `is_qwen4_template`: a template that writes thinking off as `<think></think>` (Qwen3.5's
/// writes it with newlines) is Qwen4's. A template that cannot render this is not Qwen4's either.
pub fn is_qwen4_template(source: &str) -> bool {
    let Ok(template) = ChatTemplate::new(source) else {
        return false;
    };
    let messages = serde_json::json!([ { "role": "user", "content": "x" } ]);
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
    let Ok(prompt) = template.render(&messages, None, true, &kwargs) else {
        return false;
    };
    prompt.ends_with("<think></think>")
}

// ─── Qwen4Parser (serve/models/qwen4.py) ─────────────────────────────────────────────

use crate::output_parser::{OutputParser, Parser, ParserState};
use crate::tool_calls::{hold_back, Event};

/// The control tokens the Qwen4 reference parser splits a reply on, read by id as the
/// Detokenizer's marks (Python's `MARKED`).
const MARKED: [&str; 4] = ["<think>", "</think>", "<tool_call>", "</tool_call>"];

/// `MARK[tag]` — the mark of a marked control token.
fn mark_of(tag: &str) -> String {
    crate::dialect::literal_mark(tag)
        .map(|mark| mark.to_string())
        .unwrap_or_else(|| panic!("MARK: {tag} is not a literal tag"))
}

/// `TAG_OF[mark]` — the tag a control-token mark stands for.
fn tag_of_mark(mark: &str) -> String {
    mark.chars()
        .next()
        .and_then(crate::dialect::think_mark)
        .unwrap_or(mark)
        .to_string()
}

/// `(mark, JSON-escaped mark, tag)` for every marked control — Python's `_MARK_PAIRS`. Every mark is a
/// non-ASCII private-use code point whose JSON escape starts with `\u`, so a plain ASCII token
/// without `\u` needs no replacement scan.
static MARK_PAIRS: std::sync::LazyLock<Vec<(String, String, &'static str)>> =
    std::sync::LazyLock::new(|| {
        MARKED
            .iter()
            .map(|&tag| {
                let mark = mark_of(tag);
                let escaped = crate::output_parser::json_str_inner(&mark);
                (mark, escaped, tag)
            })
            .collect()
    });

/// Python's `_as_text` (serve/models/qwen4.py): `v` (a string, the JSON of one, or a call's
/// arguments) with each control mark back as its tag's text. Distinct from this module's
/// encoder-side [`as_text`] (a value as text), the port of qwen4_encoding.py's `_as_text`.
fn restore_marks(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(restore_marks_str(s)),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (restore_marks_str(k), restore_marks(x)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(restore_marks).collect()),
        other => other.clone(),
    }
}

/// The string half of [`restore_marks`]: the raw, JSON-escaped and both mark forms are each restored.
fn restore_marks_str(v: &str) -> String {
    let pairs = &MARK_PAIRS;
    let mut out = v.to_string();
    if v.is_ascii() {
        if !v.contains("\\u") {
            return out;
        }
        for (_, escaped, tag) in pairs.iter() {
            if out.contains(escaped.as_str()) {
                out = out.replace(escaped.as_str(), tag);
            }
        }
    } else if !v.contains("\\u") {
        for (mark, _, tag) in pairs.iter() {
            if out.contains(mark.as_str()) {
                out = out.replace(mark.as_str(), tag);
            }
        }
    } else {
        for (mark, escaped, tag) in pairs.iter() {
            if out.contains(mark.as_str()) {
                out = out.replace(mark.as_str(), tag);
            }
            if out.contains(escaped.as_str()) {
                out = out.replace(escaped.as_str(), tag);
            }
        }
    }
    out
}

/// Python's `_event_text`: the event as the client reads it — a control token the reply holds as
/// text (a `<tool_call>` inside the thinking, a call that does not parse) is its tag's text.
fn event_text(e: &mut Event) {
    if let Some(call) = &mut e.call {
        call.name = restore_marks_str(&call.name);
        let old = std::mem::take(&mut call.arguments);
        call.arguments = old
            .into_iter()
            .map(|(k, x)| (restore_marks_str(&k), restore_marks(&x)))
            .collect();
    }
    if !e.text.is_empty() {
        e.text = restore_marks_str(&e.text);
    }
}

/// The Qwen4 reply parser: a port of `serve/models/qwen4.py`'s `Qwen4Parser`. The reply as the
/// model's reference parser reads it, by control token: reasoning ends at the `</think>` token, the
/// answer and the text before a call are taken as written, and a call opens at the `<tool_call>`
/// token and ends at the next `</tool_call>` token. The same characters written as ordinary text are
/// text (a bare `<function=` too). Fed the Detokenizer's marks for those tokens.
///
/// Python expresses the subclass with `Qwen4Parser(frontend.OutputParser)`; Rust has no inheritance,
/// so the base's per-instance tag fields are set here and its one virtual method (`_hold`, the
/// orphan-close hold) is installed as a [`hold_hook`](OutputParser::hold_hook) the base consults.
pub struct Qwen4Parser {
    base: OutputParser,
    /// `self.buf` starts with a call of the thinking whose close has not arrived.
    holding: bool,
    /// The token cap ended the output: what would have followed a held call is unknown.
    capped: bool,
    /// An orphan closing sequence after prose, only when the final tag is an actual control token.
    orphan: String,
}

impl crate::output_parser::ReplyParserState for Qwen4Parser {
    fn state(&self) -> &'static str {
        match self.base.state {
            crate::output_parser::ParserState::Reasoning => "reasoning",
            crate::output_parser::ParserState::Content => "content",
            crate::output_parser::ParserState::Call => "call",
        }
    }
}

impl Qwen4Parser {
    /// A parser for a reply. `thinking`: the reply opens in the reasoning channel. `tools`: the
    /// offered tool schemas (each carrying its `name`). `stream_tools`: report a call's pieces as
    /// they are written.
    pub fn new(thinking: bool, tools: &[Value], stream_tools: bool) -> Self {
        let mut base = OutputParser::new(thinking, tools, stream_tools);
        // Python's class attributes: Qwen4 reads the tags as the Detokenizer's control marks.
        base.think_close = mark_of("</think>");
        base.call_open = mark_of("<tool_call>");
        base.call_close = mark_of("</tool_call>");
        base.trim_newlines = false;
        base.by_id = true;
        // Python's `_hold` is a virtual method Qwen4Parser overrides: an orphan closing sequence
        // after prose is held (its close has not arrived), and a partial opener or orphan is held
        // back so it is not mistaken for text.
        let orphan = format!("\n</parameter>\n</function>\n{}", base.call_close);
        let hook_orphan = orphan.clone();
        base.hold_hook = Some(Box::new(move |p: &OutputParser, text: &str, tags: &[&str]| -> usize {
            if !p.schemas.is_empty() && tags.len() == 1 && tags[0] == p.call_open.as_str() {
                let trimmed = text.trim_end_matches(|c| c == '\r' || c == '\n');
                if trimmed.ends_with(hook_orphan.as_str()) {
                    return hook_orphan.len() + text.len() - trimmed.len();
                }
                let mut extended: Vec<&str> = tags.to_vec();
                extended.push(hook_orphan.as_str());
                hold_back(text, extended.as_slice())
            } else {
                hold_back(text, tags)
            }
        }));
        Self {
            base,
            holding: false,
            capped: false,
            orphan,
        }
    }

    /// Feed the model's text delta; return the events it completes. `final_: true` on the last
    /// delta resolves every held tag.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        // No tools are offered: keep native call openers as plain text in the active channel.
        let replaced;
        let delta = if self.base.schemas.is_empty() && delta.contains(self.base.call_open.as_str()) {
            let tag = tag_of_mark(&self.base.call_open);
            replaced = delta.replace(self.base.call_open.as_str(), &tag);
            replaced.as_str()
        } else {
            delta
        };
        if self.holding && !final_ && !delta.contains(self.base.call_close.as_str()) {
            self.base.call_parts.push(delta.to_string());
            return Vec::new();
        }
        self.holding = false;
        let mut out = if self.base.state == ParserState::Reasoning {
            self.feed_thinking(delta, final_)
        } else {
            self.base.feed(delta, final_)
        };
        out.iter_mut().for_each(event_text);
        out
    }

    /// End of generation: flush what is held. An orphan closing sequence after prose is dropped;
    /// an announced-but-unwritten call is left as content. `capped`: the token cap ended the output.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.capped = capped;
        self.base.flush_call_parts();
        if !self.base.schemas.is_empty()
            && !self.base.tracker.in_code(true)
            && !self.base.think_open
        {
            let buf = self.base.buf.clone();
            let trimmed = buf.trim_end_matches(|c| c == '\r' || c == '\n');
            if self.base.state == ParserState::Content && trimmed == self.orphan.as_str() {
                self.base.buf = String::new();
            } else if self.base.state == ParserState::Call
                && buf.trim().is_empty()
                && self.base.scall.is_none()
            {
                self.base.state = ParserState::Content;
                self.base.buf = String::new();
            }
        }
        let mut out = self.base.finish(capped);
        out.iter_mut().for_each(event_text);
        out
    }

    /// The base parser's thinking, given a call only once what follows it says the thinking ends
    /// there (Python's `_feed_thinking`). A call token the model writes inside its thinking, at the
    /// start of a line and outside code, is a call too when the thinking ends on it; a call the
    /// thinking goes on after is one the model was considering — thinking text.
    fn feed_thinking(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        self.base.flush_call_parts();
        let mut text = std::mem::take(&mut self.base.buf);
        text.push_str(delta);
        self.base.buf = String::new();
        let mut out: Vec<Event> = Vec::new();
        loop {
            let at = text.find(self.base.call_open.as_str());
            let end = text.find(self.base.think_close.as_str());
            // Python: `if at < 0 or 0 <= end < at:` — no call opener, or the think close comes first.
            let feed_whole = match (at, end) {
                (None, _) => true,
                (Some(a), Some(e)) => e < a,
                (Some(_), None) => false,
            };
            if feed_whole {
                let mut more = self.base.feed(&text, final_);
                out.append(&mut more);
                return out;
            }
            let a = at.unwrap();
            // Python: `out += super().feed(text[:at])` — the thinking before the call opener.
            let mut more = self.base.feed(&text[..a], false);
            out.append(&mut more);
            text = text[a..].to_string();
            // A mention: the base parser reads the tag as text (a typed line or open code).
            if !self.base.tracker.line().trim().is_empty() || self.base.tracker.in_code(true) {
                let open = self.base.call_open.clone();
                let mut more = self.base.feed(&open, false);
                out.append(&mut more);
                text = text[open.len()..].to_string();
                continue;
            }
            // Scan the calls the thinking holds, until one is followed by something other than
            // whitespace, another call, or the think close.
            let mut stop = 0usize;
            let mut rest = text.clone();
            while rest.starts_with(self.base.call_open.as_str()) {
                let close = text[stop..]
                    .find(self.base.call_close.as_str())
                    .map(|p| stop + p);
                let c = match close {
                    None => {
                        if final_ {
                            // Cut inside a call: the base parser settles it.
                            let mut more = self.base.feed(&text, true);
                            out.append(&mut more);
                            return out;
                        }
                        self.base.buf = text.clone();
                        self.holding = true;
                        return out;
                    }
                    Some(c) => c,
                };
                stop = c + self.base.call_close.len();
                rest = text[stop..].trim_start().to_string();
            }
            if rest.is_empty() && !final_ {
                self.base.buf = text.clone();
                return out;
            }
            if rest.starts_with(self.base.think_close.as_str()) || (rest.is_empty() && !self.capped) {
                let mut more = self.base.feed(&text, final_);
                out.append(&mut more);
                return out;
            }
            // The thinking ends on this call: it is a real call, and the text before it is reasoning.
            let evt = self.base.reasoning(&text[..stop]);
            out.push(evt);
            text = text[stop..].to_string();
        }
    }
}

/// Python's `Qwen4Parser` subclasses `OutputParser` (`isinstance(parser, OutputParser)` is true),
/// so `is_base` is true. Its `ReplyParserState` already lives above (delegating to `base`).
impl Parser for Qwen4Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // The inherent `feed`'s `final_` flag: a live stream feed is never final. Inherent methods
        // shadow trait methods of the same name, so this is the inherent two-argument `feed`.
        self.feed(delta, false)
    }
    fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.finish(capped)
    }
    fn buf(&self) -> &str {
        &self.base.buf
    }
    fn is_base(&self) -> bool {
        // Python: `isinstance(Qwen4Parser(...), OutputParser)` — it is a subclass.
        true
    }
    fn ends_in_quote(&self) -> bool {
        // Qwen4Parser inherits OutputParser's tracker (Python's subclass), so the quote check
        // reads the base's tracker.
        crate::output_parser::ends_in_a_quote(&self.base.tracker)
    }
}

#[cfg(test)]
#[path = "../test/test_qwen4.rs"]
mod tests;
