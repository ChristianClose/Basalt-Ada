#[allow(unused_imports)]
use super::*;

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
pub(super) const TOOLS_PROSE_OPEN: &str = "# Tools\n\n\
     You may call one or more functions to assist with the user query.\n\n\
     You are provided with function signatures within <tools></tools> XML tags:\n\
     <tools>\n";
/// The prose that closes the tool schemas and shows the call format.
pub(super) const TOOLS_PROSE_CLOSE: &str =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
/// The example call shown inside the tools block.
pub(super) const TOOLS_EXAMPLE_BODY: &str = "<function={function-name}>\n\
     <parameter={parameter-name}>\n\
     {parameter-value}\n\
     </parameter>\n\
     </function>\n";
/// The system message injected when a conversation carries tool schemas.
pub(super) const DEFAULT_TOOL_SYSTEM: &str = "";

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
pub(super) fn thinking_mapping(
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

pub(super) fn parse_content(value: Option<&Value>) -> Result<Content, String> {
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
pub(super) fn content_of_parts(parts: &[Value]) -> Result<Content, String> {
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
pub(super) fn parse_tool_call(v: &Value) -> Result<ToolCall, String> {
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
