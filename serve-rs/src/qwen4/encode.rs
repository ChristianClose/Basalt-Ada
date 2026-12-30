#[allow(unused_imports)]
use super::*;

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

pub(super) fn push(segs: &mut Vec<EncodeSegment>, text: &str, allow_special: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(EncodeSegment { text: text.to_string(), allow_special });
}

pub(super) fn normalize_tools(tools: Option<&[Value]>) -> Vec<Value> {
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

pub(super) fn render_system(segs: &mut Vec<EncodeSegment>, m: &Message, tools: Option<&[Value]>) {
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

pub(super) fn render_user(segs: &mut Vec<EncodeSegment>, m: &Message) {
    push(segs, &format!("{IM_START}user\n"), true);
    render_content(segs, &m.content);
    push(segs, &format!("{IM_END}\n"), true);
}

pub(super) fn render_tool(segs: &mut Vec<EncodeSegment>, m: &Message) {
    push(segs, &format!("{IM_START}tool\n"), true);
    render_content(segs, &m.content);
    push(segs, &format!("\n{IM_END}\n"), true);
}

pub(super) fn render_assistant(segs: &mut Vec<EncodeSegment>, m: &Message) {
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

pub(super) fn tool_call_segments(call: &ToolCall) -> Vec<EncodeSegment> {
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
pub(super) fn normalize_arguments(arguments: &Value) -> Vec<(String, String)> {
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
pub(super) fn reasoning_to_text(reasoning: Option<&Value>) -> String {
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

pub(super) fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools: &[Value]) {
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

pub(super) fn render_content(segs: &mut Vec<EncodeSegment>, content: &Content) {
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
