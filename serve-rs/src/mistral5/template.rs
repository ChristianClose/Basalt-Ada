#[allow(unused_imports)]
use super::*;

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";
pub const INST: &str = "[INST]";
pub const INST_END: &str = "[/INST]";
pub const SYSTEM: &str = "[SYSTEM_PROMPT]";
pub const SYSTEM_END: &str = "[/SYSTEM_PROMPT]";
pub const TOOLS: &str = "[AVAILABLE_TOOLS]";
pub const TOOLS_END: &str = "[/AVAILABLE_TOOLS]";
pub const RESULTS: &str = "[TOOL_RESULTS]";
pub const RESULTS_END: &str = "[/TOOL_RESULTS]";
pub const SETTINGS: &str = "[MODEL_SETTINGS]";
pub const SETTINGS_END: &str = "[/MODEL_SETTINGS]";
pub const THINK: &str = "[THINK]";
pub const THINK_END: &str = "[/THINK]";
pub const CALL: &str = "[TOOL_CALLS]";
pub const ARGS: &str = "[ARGS]";

/// Python's `_CALL`/`_ARGS`: the Detokenizer marks only the control IDs, so a reply's tool-call
/// controls arrive as these private-use characters while every other control is literal text.
pub const CALL_MARK: char = '\u{F2700}';
pub const ARGS_MARK: char = '\u{F2701}';

pub const IMAGE: &str = "[IMG]";

/// The settings' `reasoning_effort` values; `high` is the release's default.
pub const EFFORTS: [&str; 3] = ["low", "high", "max"];

/// Between the texts of consecutive messages of one role.
pub const TURN_JOIN: &str = "\n\n";

/// The settings' schema for a json_object format.
pub(super) fn json_value_schema() -> Value {
    json!({"anyOf": [{"type": "object"}, {"type": "array"}]})
}

/// Python's `HOLD`: the tags the parser holds a possible partial marker back for. In marked mode
/// the CALL/ARGS entries never match (the reply carries the single-character marks, which have no
/// partial prefixes) — Python passes the same constant in both modes.
pub(super) const HOLD: [&str; 5] = [THINK, THINK_END, CALL, ARGS, EOS];

/// Python's `_CALL_HOLD`: the tags held back inside a call's arguments.
pub(super) const CALL_HOLD: [&str; 2] = [CALL, EOS];

/// Python's `_EMBEDDED_CALL`: a call header inside the arguments text. A missing quote can swallow
/// another call header and accidentally form valid JSON; the whole span is then left as text
/// rather than executing either fragment.
pub(super) static EMBEDDED_CALL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!("{}\\s*[\\w.-]+\\s*{}", CALL_MARK, ARGS_MARK))
        .expect("the embedded-call pattern compiles")
});

// ---------------------------------------------------------------- the message pieces

/// One piece of a message's content: text, one picture (Python's `None`), or an assistant reply's
/// kept thinking block (Python's `(rc,)` tuple).
#[derive(Debug, Clone, PartialEq)]
pub enum Piece {
    Text(String),
    Think(String),
    Image,
}

/// Python's `_text`: a message's content as its pieces — text strings and one `None` per picture.
/// Non-string part texts are defensive JSON renderings (Python appends the value as-is and only
/// strings survive the renderer's `len`/join).
pub(super) fn text_pieces(content: Option<&Value>) -> Vec<Piece> {
    let Some(content) = content else { return Vec::new() };
    if let Value::String(text) = content {
        return if text.is_empty() { Vec::new() } else { vec![Piece::Text(text.clone())] };
    }
    let Some(parts) = content.as_array() else { return Vec::new() };
    let mut out: Vec<Piece> = Vec::new();
    for part in parts {
        let part_type = part.get("type").and_then(Value::as_str);
        if part_type == Some("image") {
            out.push(Piece::Image);
        } else if let Some(text) = part.get("text").filter(|t| is_truthy(t)) {
            out.push(match text {
                Value::String(s) => Piece::Text(s.clone()),
                other => Piece::Text(py_json_dumps(other, false)),
            });
        }
    }
    // Python's `_joined(out, "")`: parts touch within a message.
    joined(&out, "")
}

/// Python's `_joined(pieces, separator)`: one piece per text run. Parts touch within a message,
/// messages have a blank line between them, and a picture or thinking block ends a run.
pub(super) fn joined(pieces: &[Piece], separator: &str) -> Vec<Piece> {
    if pieces.len() < 2 {
        return pieces.to_vec();
    }
    let mut out: Vec<Piece> = Vec::new();
    let mut pending: Vec<String> = Vec::new();
    for p in pieces {
        match p {
            Piece::Text(text) => pending.push(text.clone()),
            other => {
                if !pending.is_empty() {
                    out.push(Piece::Text(pending.join(separator)));
                    pending.clear();
                }
                out.push(other.clone());
            }
        }
    }
    if !pending.is_empty() {
        out.push(Piece::Text(pending.join(separator)));
    }
    out
}

/// Python's `_tool`: the tools block's envelope for one tool.
pub(super) fn tool_envelope(tool: &Value) -> Value {
    let get = |key: &str| {
        tool.get(key)
            .cloned()
            .unwrap_or_else(|| json!(""))
    };
    json!({
        "type": "function",
        "function": {
            "name": get("name"),
            "description": get("description"),
            "parameters": tool.get("parameters").cloned().unwrap_or_else(|| json!({})),
        },
    })
}

/// Python's `_arguments`: a string argument is JSON when it parses, the string itself otherwise.
pub(super) fn arguments_value(arguments: &Value) -> Value {
    if let Value::String(text) = arguments {
        serde_json::from_str(text).unwrap_or_else(|_| arguments.clone())
    } else {
        arguments.clone()
    }
}

// ---------------------------------------------------------------- the renderer

/// Python's `Mistral5Template`: renders messages as the v15 instruct tokenizer encodes them.
/// `reasoning_effort` is low, high or max; thinking off renders as low, the least the release
/// knows (it has no switch).
#[derive(Debug, Default)]
pub struct Mistral5Template;

impl Mistral5Template {
    /// Python's class attribute `source`.
    pub const SOURCE: &'static str = "mistral5 encoder (serve/models/mistral5.py)";

    /// Python's `Mistral5Template.render`: the prompt alone (the first element of
    /// [`render_spans`](Self::render_spans)).
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        Ok(self.render_spans(messages, tools, kwargs)?.0)
    }

    /// Python's `Mistral5Template.render_spans`: `(prompt, plain, cuts)` — the rendered prompt, the
    /// `(start, end)` character spans of the data (non-special) segments, and the character offsets
    /// between segments (every cut but the last).
    pub fn render_spans(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<(String, Vec<(usize, usize)>, Vec<usize>), TemplateRequestError> {
        let messages = messages
            .as_array()
            .ok_or_else(|| TemplateRequestError {
                message: "messages must be a list of message dictionaries".to_string(),
            })?;

        // Python's `effort = "low" if enable_thinking is False else (reasoning_effort or "high")`.
        let effort = match kwargs.get("enable_thinking") {
            Some(Value::Bool(false)) => Value::String("low".to_string()),
            _ => {
                let given = kwargs.get("reasoning_effort");
                match given {
                    Some(value) if is_truthy(value) => value.clone(),
                    _ => Value::String("high".to_string()),
                }
            }
        };
        let effort_str = match &effort {
            Value::String(text) if EFFORTS.contains(&text.as_str()) => text.clone(),
            other => {
                return Err(TemplateRequestError {
                    message: format!(
                        "reasoning_effort {}: use one of {}",
                        py_repr(other),
                        EFFORTS.join(", ")
                    ),
                })
            }
        };

        // `(text, special)`: special text is the template's own. Python seeds the BOS.
        let mut segs: Vec<(String, bool)> = vec![(BOS.to_string(), true)];
        let ctl = |segs: &mut Vec<(String, bool)>, text: &str| {
            segs.push((text.to_string(), true));
        };
        let data = |segs: &mut Vec<(String, bool)>, text: &str| {
            if !text.is_empty() {
                segs.push((text.to_string(), false));
            }
        };

        // The tools and settings lead a user turn: without one, the system messages after the
        // first become user messages in place (Python's `place_late_system(messages, False)`).
        let has_user = messages
            .iter()
            .any(|m| m.get("role").and_then(Value::as_str) == Some("user"));
        let messages: Vec<Value> = if has_user {
            messages.clone()
        } else {
            crate::frontend::place_late_system(messages.clone(), false)
        };

        let users: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter(|(_, m)| m.get("role").and_then(Value::as_str) == Some("user"))
            .map(|(i, _)| i)
            .collect();
        let last_user: isize = users.last().map(|i| *i as isize).unwrap_or(-1);

        // `preserve_thinking is not False`: only the exact False drops earlier turns' thinking.
        let preserve_off = matches!(kwargs.get("preserve_thinking"), Some(Value::Bool(false)));

        let mut head_done = false;
        let mut i = 0;
        while i < messages.len() {
            let m = &messages[i];
            let role = m.get("role");
            let role_str = role.and_then(Value::as_str);
            // Consecutive user/assistant messages are one run; system and tool messages never group.
            let mut end = i + 1;
            if matches!(role_str, Some("user") | Some("assistant")) {
                while end < messages.len()
                    && messages[end].get("role").and_then(Value::as_str) == role_str
                {
                    end += 1;
                }
            }
            let run = &messages[i..end];
            let first = i;
            i = end;

            match role_str {
                Some("system") => {
                    ctl(&mut segs, SYSTEM);
                    for p in text_pieces(m.get("content")) {
                        // Python's `data(p or "")`: a picture renders as nothing here.
                        if let Piece::Text(text) = p {
                            data(&mut segs, &text);
                        }
                    }
                    ctl(&mut segs, SYSTEM_END);
                }
                Some("user") => {
                    if !head_done {
                        if let Some(tools) = tools.and_then(|t| t.as_array()).filter(|t| !t.is_empty())
                        {
                            ctl(&mut segs, TOOLS);
                            let wrapped: Vec<Value> = tools.iter().map(tool_envelope).collect();
                            data(&mut segs, &py_json_dumps(&Value::Array(wrapped), false));
                            ctl(&mut segs, TOOLS_END);
                        }
                        ctl(&mut segs, SETTINGS);
                        // The settings' names in order, as the instruct tokenizer sorts them.
                        let mut settings = Map::new();
                        if let Some(schema) = kwargs.get("json_schema").filter(|v| !v.is_null()) {
                            settings.insert("json_schema".to_string(), schema.clone());
                        }
                        settings.insert("reasoning_effort".to_string(), Value::String(effort_str.clone()));
                        data(&mut segs, &py_json_dumps(&Value::Object(settings), false));
                        ctl(&mut segs, SETTINGS_END);
                        head_done = true;
                    }
                    let mut pieces: Vec<Piece> = Vec::new();
                    for u in run {
                        pieces.extend(text_pieces(u.get("content")));
                    }
                    let mut pieces = joined(&pieces, TURN_JOIN);
                    // Text and then its one picture: the picture leads, as the instruct tokenizer
                    // orders them.
                    if pieces.len() > 1
                        && pieces.last() == Some(&Piece::Image)
                        && pieces[..pieces.len() - 1].iter().all(|p| matches!(p, Piece::Text(_)))
                    {
                        let mut led = vec![Piece::Image];
                        led.extend(pieces[..pieces.len() - 1].iter().cloned());
                        pieces = led;
                    }
                    ctl(&mut segs, INST);
                    for p in &pieces {
                        match p {
                            Piece::Image => ctl(&mut segs, IMAGE),
                            Piece::Text(text) => data(&mut segs, text),
                            Piece::Think(text) => data(&mut segs, text),
                        }
                    }
                    ctl(&mut segs, INST_END);
                }
                Some("assistant") => {
                    // Text, and (thinking,) for a block kept in the prompt.
                    let mut pieces: Vec<Piece> = Vec::new();
                    for (n, a) in run.iter().enumerate() {
                        let index = first + n;
                        let rc = a.get("reasoning_content").filter(|rc| is_truthy(rc));
                        if rc.is_some() && (!preserve_off || index as isize > last_user) {
                            let text = match rc.unwrap() {
                                Value::String(text) => text.clone(),
                                other => py_json_dumps(other, false),
                            };
                            pieces.push(Piece::Think(text));
                        }
                        let parts = text_pieces(a.get("content"));
                        if parts.iter().any(|p| *p == Piece::Image) {
                            return Err(TemplateRequestError {
                                message: "an assistant message cannot hold an image".to_string(),
                            });
                        }
                        pieces.extend(parts);
                    }
                    let mut pieces = joined(&pieces, TURN_JOIN);
                    if let Some(Piece::Text(last)) = pieces.last_mut() {
                        let trimmed = last.trim_end_matches(' ').to_string();
                        *last = trimmed;
                    }
                    for p in &pieces {
                        match p {
                            Piece::Think(text) => {
                                ctl(&mut segs, THINK);
                                data(&mut segs, text);
                                ctl(&mut segs, THINK_END);
                            }
                            Piece::Text(text) => data(&mut segs, text),
                            Piece::Image => {}
                        }
                    }
                    for a in run {
                        let Some(calls) = a.get("tool_calls").and_then(Value::as_array) else {
                            continue;
                        };
                        for c in calls {
                            // Python's `c.get("function", c)`: the present value wins, even falsy.
                            let f = c.get("function").unwrap_or(c);
                            ctl(&mut segs, CALL);
                            data(
                                &mut segs,
                                f.get("name").and_then(Value::as_str).unwrap_or(""),
                            );
                            ctl(&mut segs, ARGS);
                            let arguments = arguments_value(f.get("arguments").unwrap_or(&json!({})));
                            data(&mut segs, &py_json_dumps(&arguments, false));
                        }
                    }
                    ctl(&mut segs, EOS);
                }
                Some("tool") => {
                    ctl(&mut segs, RESULTS);
                    for p in text_pieces(m.get("content")) {
                        match p {
                            // A picture in a result keeps its place.
                            Piece::Image => ctl(&mut segs, IMAGE),
                            Piece::Text(text) => data(&mut segs, &text),
                            Piece::Think(text) => data(&mut segs, &text),
                        }
                    }
                    ctl(&mut segs, RESULTS_END);
                }
                _ => {
                    let role = role.cloned().unwrap_or(Value::Null);
                    return Err(TemplateRequestError {
                        message: format!("unknown role {}", py_repr(&role)),
                    });
                }
            }
        }

        // Python's character offsets: `len(text)` counts characters, and the caller slices by them.
        let mut prompt = String::new();
        let mut plain: Vec<(usize, usize)> = Vec::new();
        let mut cuts: Vec<usize> = Vec::new();
        let mut at = 0usize;
        for (text, special) in &segs {
            if !special {
                plain.push((at, at + text.chars().count()));
            }
            prompt.push_str(text);
            at += text.chars().count();
            cuts.push(at);
        }
        cuts.pop();
        Ok((prompt, plain, cuts))
    }
}
