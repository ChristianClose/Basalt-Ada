//! The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them
//! (`mistral_common` has no Jinja template), `[THINK]` reasoning the model opens itself, and calls
//! written `[TOOL_CALLS]NAME[ARGS]{json}`.
//!
//! A conversation renders as
//!
//! ```text
//! <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
//! [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
//! [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]
//! ```
//!
//! the tools and the settings ahead of the first user turn. Consecutive user messages are one turn
//! and consecutive assistant messages one reply, their texts a blank line apart. A picture in a
//! user turn is one `[IMG]` the server expands to the engine's rows.
//!
//! Python→Rust correspondence (`serve/models/mistral5.py`):
//! - `Mistral5Template.render_spans` returns `(prompt, plain, cuts)`; the Rust [`render`] takes the
//!   same named options (`enable_thinking`, `reasoning_effort`, `preserve_thinking`,
//!   `json_schema`) from the `kwargs` map, unknown keys ignored like Python's `**_`. Python's
//!   `add_generation_prompt` parameter is accepted and never read, so it is ignored here too.
//! - Python's content pieces are `str` (text) or `None` (one picture); an assistant's kept thinking
//!   is a `(rc,)` tuple. They become [`Piece::Text`] / [`Piece::Image`] / [`Piece::Think`], and
//!   `_joined` is [`joined`].
//! - `_arguments`' `json.loads` with a fall-back to the string is [`arguments_value`]; the parser's
//!   `json.loads(raw, parse_float=_finite_number, parse_constant=_finite_number)` is
//!   [`parse_json_args`], rejecting non-finite floats the way `_finite_number` raises. Documented
//!   deviation: an integer literal past u64 that overflows f64 to infinity is rejected here, where
//!   Python's arbitrary-precision `int` accepts it (the same class of deviation `totals.rs`
//!   documents for serde_json).
//! - The Dialect trait's `&'static` accessors return the module constants directly.
//! - Python's `Mistral5` does not override `video_text`: the base raises `NotImplementedError`, so
//!   [`Dialect::video_text`] is `unimplemented!` here.
//! - Python's `Mistral5Template` holds no state; [`Mistral5Template`] is a unit struct.
//!
//! Staged like the other dialects: `template()`/`parser()` are inherent methods (the common
//! `Template`/`Parser` trait lands with the service layer, p4-router-service), and `dialect_for`
//! accepts `mistral5`.
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use crate::chat_template::{py_json_dumps, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::qwen4::{is_truthy, py_repr};
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};
use fancy_regex::Regex;
use serde_json::{json, Map, Value};
use std::sync::LazyLock;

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
fn json_value_schema() -> Value {
    json!({"anyOf": [{"type": "object"}, {"type": "array"}]})
}

/// Python's `HOLD`: the tags the parser holds a possible partial marker back for. In marked mode
/// the CALL/ARGS entries never match (the reply carries the single-character marks, which have no
/// partial prefixes) — Python passes the same constant in both modes.
const HOLD: [&str; 5] = [THINK, THINK_END, CALL, ARGS, EOS];

/// Python's `_CALL_HOLD`: the tags held back inside a call's arguments.
const CALL_HOLD: [&str; 2] = [CALL, EOS];

/// Python's `_EMBEDDED_CALL`: a call header inside the arguments text. A missing quote can swallow
/// another call header and accidentally form valid JSON; the whole span is then left as text
/// rather than executing either fragment.
static EMBEDDED_CALL: LazyLock<Regex> = LazyLock::new(|| {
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
fn text_pieces(content: Option<&Value>) -> Vec<Piece> {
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
fn joined(pieces: &[Piece], separator: &str) -> Vec<Piece> {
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
fn tool_envelope(tool: &Value) -> Value {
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
fn arguments_value(arguments: &Value) -> Value {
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

// ---------------------------------------------------------------- the parser

/// Python's `Mistral5Parser.state`: `"content"`, `"reasoning"` or `"call"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ParserState {
    #[default]
    Content,
    Reasoning,
    Call,
}

/// Python's `_finite_number` applied to every float and constant: a non-finite value fails the
/// whole parse, so the arguments fall back to the model's own text.
fn parse_json_args(raw: &str) -> Option<Value> {
    let value: Value = serde_json::from_str(raw).ok()?;
    if all_finite(&value) {
        Some(value)
    } else {
        None
    }
}

fn all_finite(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.as_f64().map(|f| f.is_finite()).unwrap_or(true),
        Value::Array(items) => items.iter().all(all_finite),
        Value::Object(map) => map.values().all(all_finite),
        _ => true,
    }
}

/// Python's `_unmark`: the reply's private-use control marks back as the literal tags the events
/// carry. In unmarked mode the marks never occur and this is the identity.
fn unmark(text: &str) -> String {
    text.replace(CALL_MARK, CALL).replace(ARGS_MARK, ARGS)
}

/// Python's `Mistral5Parser`: incremental parser of the model's text. The model opens its thinking
/// with `[THINK]` and closes it with `[/THINK]`; a call is `[TOOL_CALLS]NAME[ARGS]` then its
/// arguments as one JSON object, up to the next call or the reply's end. Text that may still grow
/// into a marker is held back.
pub struct Mistral5Parser {
    /// Python's `state`.
    pub state: ParserState,
    buf: String,
    /// Python's `_opener`: the marked character or the literal `[TOOL_CALLS]`.
    opener: String,
    /// Python's `_separator`: the marked character or the literal `[ARGS]`.
    separator: String,
    marked: bool,
    /// Stream the call's opening and argument text as their own events (Python's `stream_tools`).
    pub stream_tools: bool,
    call: Option<ToolCall>,
    name_done: bool,
    args_parts: Vec<String>,
    /// Inside a JSON string of the call's arguments (its text is data, never a marker).
    in_str: bool,
    esc: bool,
    /// Nothing of the answer written yet: leading newlines are format.
    lead: bool,
}

impl Mistral5Parser {
    /// Python's `Mistral5Parser.__init__`. `thinking` and `tools` are accepted and unused, as in
    /// Python; `marked` selects the Detokenizer's private-use marks over the literal tags.
    pub fn new(_thinking: bool, _tools: Option<&Value>, stream_tools: bool, marked: bool) -> Self {
        let (opener, separator) = if marked {
            (
                CALL_MARK.to_string(),
                ARGS_MARK.to_string(),
            )
        } else {
            (CALL.to_string(), ARGS.to_string())
        };
        Self {
            state: ParserState::default(),
            buf: String::new(),
            opener,
            separator,
            marked,
            stream_tools,
            call: None,
            name_done: false,
            args_parts: Vec::new(),
            in_str: false,
            esc: false,
            lead: true,
        }
    }

    /// Python's `_emit`: an event for `text`, the leading newlines of the first content dropped
    /// while nothing of the answer is written yet.
    fn emit(&mut self, out: &mut Vec<Event>, kind: EventKind, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut text = text.to_string();
        if kind == EventKind::Content && self.lead {
            let trimmed = text.trim_start_matches('\n');
            if trimmed.is_empty() {
                return;
            }
            text = trimmed.to_string();
            self.lead = false;
        }
        out.push(Event::with_call(kind, unmark(&text), None));
    }

    /// Python's `_end_call`: the call in flight ends here. `cut`: the token cap ended the output
    /// inside it, and a call that is not whole is dropped.
    fn end_call(&mut self, out: &mut Vec<Event>, cut: bool) {
        let Some(call) = self.call.clone() else {
            self.call = None;
            self.name_done = false;
            self.args_parts = Vec::new();
            self.in_str = false;
            self.esc = false;
            return;
        };
        let marked: String = self.args_parts.concat().trim().to_string();
        let raw = unmark(&marked);
        // A missing quote can swallow another call header and accidentally form valid JSON.
        // Leave the whole span as text rather than executing either fragment.
        let embedded = EMBEDDED_CALL.is_match(&marked).unwrap_or(false);
        let parsed = parse_json_args(&raw);
        if parsed.as_ref().is_some_and(|args| args.is_object()) && !embedded {
            let arguments = match parsed.unwrap() {
                Value::Object(map) => map,
                _ => Map::new(),
            };
            // A client cannot retract a streamed call if the arguments later turn out to be
            // plain text.
            if self.stream_tools {
                out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                out.push(Event::with_call(EventKind::ToolArgs, raw.clone(), Some(call.clone())));
            }
            let finished = ToolCall {
                name: call.name.clone(),
                arguments,
                id: call.id.clone(),
            };
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(finished)));
        } else if !cut {
            // arguments that do not parse, or a whole JSON object holding an embedded call header:
            // the text as the model wrote it
            let text = format!("{CALL}{}{ARGS}{raw}", call.name);
            self.emit(out, EventKind::Content, &text);
        }
        self.call = None;
        self.name_done = false;
        self.args_parts = Vec::new();
        self.in_str = false;
        self.esc = false;
    }

    /// Python's `_next_call`: where the next call starts in a call's arguments — the first opener
    /// outside a JSON string (`-1`: none). The same characters inside a string are the arguments'
    /// own text, as when a tool is given code that quotes them. Keeps the string state across
    /// calls of this method for the text it has passed.
    fn next_call(&mut self, buf: &str) -> isize {
        let mut in_str = self.in_str;
        let mut esc = self.esc;
        let opener = self.opener.clone();
        // The opener is never empty: it is one mark or one literal tag.
        let opener_first = opener.chars().next().expect("the opener is never empty");
        for (i, c) in buf.char_indices() {
            if in_str {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_str = false;
                }
            } else if c == '"' {
                in_str = true;
            } else if c == opener_first && buf[i..].starts_with(&opener) {
                self.in_str = false;
                self.esc = false;
                return i as isize;
            }
        }
        self.in_str = in_str;
        self.esc = esc;
        -1
    }

    /// Python's `_step`: one step of the state machine; `true` when the buffer still holds text
    /// that may change what is emitted.
    fn step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        match self.state {
            ParserState::Reasoning => {
                if let Some(end) = self.buf.find(THINK_END) {
                    let head = self.buf[..end].to_string();
                    self.emit(out, EventKind::Reasoning, &head);
                    self.buf = self.buf[end + THINK_END.len()..].to_string();
                    self.state = ParserState::Content;
                    return true;
                }
                let keep = hold_back(&self.buf, &HOLD);
                let cut = self.buf.len() - keep;
                let head = self.buf[..cut].to_string();
                self.emit(out, EventKind::Reasoning, &head);
                self.buf = self.buf[cut..].to_string();
                false
            }
            ParserState::Content => {
                let think = self.buf.find(THINK);
                let call = self.buf.find(self.opener.as_str());
                if let Some(think) = think {
                    if call.map_or(true, |at| think < at) {
                        let head = self.buf[..think].to_string();
                        self.emit(out, EventKind::Content, &head);
                        self.buf = self.buf[think + THINK.len()..].to_string();
                        self.state = ParserState::Reasoning;
                        return true;
                    }
                }
                if let Some(at) = call {
                    let head = &self.buf[..at];
                    let head = if self.lead {
                        head.trim_end_matches('\n').to_string()
                    } else {
                        head.to_string()
                    };
                    self.emit(out, EventKind::Content, &head);
                    self.buf = self.buf[at + self.opener.len()..].to_string();
                    self.state = ParserState::Call;
                    return true;
                }
                let keep = hold_back(&self.buf, &HOLD);
                let cut = self.buf.len() - keep;
                let head = self.buf[..cut].to_string();
                self.emit(out, EventKind::Content, &head);
                self.buf = self.buf[cut..].to_string();
                false
            }
            ParserState::Call => {
                // its name up to the separator, then the arguments up to the next call
                if !self.name_done {
                    if let Some(at) = self.buf.find(self.separator.as_str()) {
                        let name = unmark(self.buf[..at].trim());
                        self.call = Some(ToolCall::new(name, Map::new()));
                        self.name_done = true;
                        self.buf = self.buf[at + self.separator.len()..].to_string();
                        return true;
                    }
                    return false;
                }
                let buf = self.buf.clone();
                let nxt = self.next_call(&buf);
                let piece = if nxt >= 0 {
                    buf[..nxt as usize].to_string()
                } else {
                    let keep = hold_back(&buf, &CALL_HOLD);
                    buf[..buf.len() - keep].to_string()
                };
                if !piece.is_empty() {
                    self.args_parts.push(piece.clone());
                }
                self.buf = buf[piece.len()..].to_string();
                if nxt >= 0 {
                    self.end_call(out, false);
                    self.buf = self.buf[self.opener.len()..].to_string();
                    return true;
                }
                false
            }
        }
    }

    /// Python's `feed`: one delta of the model's text; the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        out
    }

    /// Python's `finish`: end of generation. `capped`: the token cap ended the output, so a call
    /// it cut is dropped, not sent as text.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        while self.step(&mut out) {}
        if self.state == ParserState::Call {
            if self.name_done {
                self.args_parts.push(self.buf.clone());
                self.end_call(&mut out, capped);
            } else if !capped {
                let buf = self.buf.clone();
                let text = format!("{CALL}{buf}");
                self.emit(&mut out, EventKind::Content, &text);
            }
            self.buf = String::new();
            self.state = ParserState::Content;
        }
        if !self.buf.is_empty() {
            let kind = match self.state {
                ParserState::Reasoning => EventKind::Reasoning,
                _ => EventKind::Content,
            };
            let buf = std::mem::take(&mut self.buf);
            self.emit(&mut out, kind, &buf);
        }
        out
    }
}

// ---------------------------------------------------------------- the dialect

/// Python's `Mistral5`.
#[derive(Debug, Default)]
pub struct Mistral5;

impl Mistral5 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Mistral5.template`: the instruct tokenizer's own renderer (no Jinja source).
    pub fn template(&self) -> Mistral5Template {
        Mistral5Template
    }

    /// Python's `Mistral5.parser`: the reply parser reads the Detokenizer's marks for its two
    /// control IDs.
    pub fn parser(&self, thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Mistral5Parser {
        Mistral5Parser::new(thinking, tools, stream_tools, true)
    }
}

impl Dialect for Mistral5 {
    /// Python's `Mistral5.parser`: the Mistral 5 reply parser. Its `tools` is accepted and unused (as in
    /// Python), so `None` rides along; `marked` selects the Detokenizer's private-use marks.
    fn parser(
        &self,
        thinking: bool,
        _tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Mistral5Parser::new(thinking, None, stream_tools, true))
    }

    fn name(&self) -> &'static str {
        "mistral5"
    }

    fn uses_template_source(&self) -> bool {
        false
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOS]
    }

    fn reasoning_close(&self) -> &'static str {
        THINK_END
    }

    fn reasoning_ban(&self) -> &'static str {
        THINK
    }

    fn call_newlines(&self) -> usize {
        // the template writes the calls with nothing between
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE
    }

    fn image_start(&self) -> &'static str {
        // every [IMG] the template writes is a picture: the server expands it to its rows
        ""
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn vision_layers_key(&self) -> &'static str {
        "mistral5.vision.block_count"
    }

    fn none_effort(&self) -> bool {
        // thinking off renders as the lowest level, and the model still opens its block
        true
    }

    fn capped_finish(&self) -> bool {
        true
    }

    fn late_system(&self) -> bool {
        // the instruct tokenizer writes a system prompt wherever the conversation holds one
        true
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &[CALL, ARGS]
    }

    fn caps(&self) -> Caps {
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the settings name it: low, high (also medium, the release's
        // default) and max. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(match level {
            Value::String(text) => match text.as_str() {
                "minimal" | "low" => Value::String("low".to_string()),
                "medium" | "high" => Value::String("high".to_string()),
                "xhigh" | "max" => Value::String("max".to_string()),
                other => Value::String(other.to_string()),
            },
            other => other.clone(),
        })
    }

    fn format_kwargs(&self, response_format: &Value) -> Map<String, Value> {
        // The schema the settings state for a JSON response format: the request's own, or any
        // object or array. Python's `response_format["json_schema"]["schema"]` raises KeyError on
        // a json_schema format without one; this panics, the counterpart of an uncaught one.
        let kind = if response_format.is_object() {
            response_format.get("type").and_then(Value::as_str)
        } else {
            None
        };
        let mut out = Map::new();
        match kind {
            Some("json_schema") => {
                let schema = response_format
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .expect("a json_schema response format without a schema")
                    .clone();
                out.insert("json_schema".to_string(), schema);
            }
            Some("json_object") => {
                out.insert("json_schema".to_string(), json_value_schema());
            }
            _ => {}
        }
        out
    }

    fn control_mark(&self, tag: &str) -> String {
        match tag {
            CALL => CALL_MARK.to_string(),
            ARGS => ARGS_MARK.to_string(),
            other => panic!("control_mark: {other} is not a marked control"),
        }
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        crate::dialect::literal_tags(controls)
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            Some(name) => format!("{CALL}{name}{ARGS}"),
            None => CALL.to_string(),
        }
    }

    fn video_text(&self, _times: &[f64], _rows: usize) -> String {
        // Python's Mistral5 does not override video_text: the base raises NotImplementedError.
        unimplemented!("Mistral5 has no video protocol")
    }
}

impl crate::output_parser::ReplyParserState for Mistral5Parser {
    fn state(&self) -> &'static str {
        match self.state {
            ParserState::Content => "content",
            ParserState::Reasoning => "reasoning",
            ParserState::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Mistral5Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.finish(capped)
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        // Python: a standalone parser, not an OutputParser subclass.
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::{dialect_for, Dialect};
    use serde_json::json;

    fn tool() -> Value {
        json!({"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}})
    }

    fn tc(id: &str, name: &str, arguments: Value) -> Value {
        json!({"id": id, "type": "function", "function": {"name": name, "arguments": arguments}})
    }

    fn render(messages: Value, tools: Option<Value>, kwargs: &[(&str, Value)]) -> String {
        let kwargs: Map<String, Value> =
            kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        Mistral5Template
            .render(&messages, tools.as_ref(), &kwargs)
            .unwrap()
    }

    fn render_spans(
        messages: Value,
        tools: Option<Value>,
        kwargs: &[(&str, Value)],
    ) -> (String, Vec<(usize, usize)>, Vec<usize>) {
        let kwargs: Map<String, Value> =
            kwargs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
        Mistral5Template
            .render_spans(&messages, tools.as_ref(), &kwargs)
            .unwrap()
    }

    /// The wrapped tool the tools block writes for [`tool`].
    const TOOLS_JSON: &str = r#"[{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]"#;

    /// Python's `test_renders_match_the_instruct_tokenizer` over the `cases` table.
    #[test]
    fn renders_match_the_instruct_tokenizer() {
        // two_calls
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "ok", "tool_calls": [
                tc("a", "f", json!("{}")), tc("b", "f", json!("{\"a\": 1}"))]},
            {"role": "tool", "content": "r1"},
            {"role": "tool", "content": "r2"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "y"},
        ]);
        assert_eq!(
            render(messages, Some(json!([tool()])), &[]),
            format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{{}}[TOOL_CALLS]f[ARGS]{{\"a\": 1}}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]")
        );

        // two_sys: each system message renders its own block; the settings lead the user turn
        let messages = json!([
            {"role": "system", "content": "S1"},
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "y"},
        ]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]y[/INST]"
        );

        // think_old: both replies keep their thinking
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
            {"role": "user", "content": "y"},
            {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
            {"role": "user", "content": "z"},
        ]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]"
        );

        // think_call: a null-content assistant reply with thinking and one call
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": null, "reasoning_content": "T", "tool_calls": [tc("a", "f", json!("{}"))]},
            {"role": "tool", "content": "r"},
        ]);
        assert_eq!(
            render(messages, Some(json!([tool()])), &[]),
            format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]")
        );

        // effort_max
        let messages = json!([{"role": "user", "content": "x"}]);
        assert_eq!(
            render(messages.clone(), None, &[("reasoning_effort", json!("max"))]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]x[/INST]"
        );

        // parts: text parts of one message touch
        let messages = json!([{"role": "user", "content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]ab[/INST]"
        );

        // users_join: consecutive user messages are one turn, their texts a blank line apart
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "user", "content": "y"},
            {"role": "user", "content": "z"},
        ]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x\n\ny\n\nz[/INST]"
        );

        // users_parts: an empty message adds nothing
        let messages = json!([
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
            {"role": "user", "content": ""},
            {"role": "user", "content": "c"},
            {"role": "user", "content": [{"type": "text", "text": "d"}]},
        ]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]ab\n\nc\n\nd[/INST]"
        );

        // users_after_results: the head leads the first user turn only
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "ok", "tool_calls": [tc("a", "f", json!("{}"))]},
            {"role": "tool", "content": "r"},
            {"role": "user", "content": "y"},
            {"role": "user", "content": "z"},
        ]);
        assert_eq!(
            render(messages, Some(json!([tool()])), &[]),
            format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][INST]y\n\nz[/INST]")
        );

        // assistants_join: only the last piece loses its trailing spaces
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "a "},
            {"role": "assistant", "content": "b "},
            {"role": "user", "content": "y"},
        ]);
        assert_eq!(
            render(messages, None, &[]),
            "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]x[/INST]a \n\nb</s>[INST]y[/INST]"
        );

        // assistants_calls
        let messages = json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "b", "tool_calls": [
                tc("a", "f", json!("{}")), tc("b", "f", json!("{\"a\": 1}"))]},
            {"role": "tool", "content": "r1"},
            {"role": "tool", "content": "r2"},
        ]);
        assert_eq!(
            render(messages, Some(json!([tool()])), &[]),
            format!("<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{{}}[TOOL_CALLS]f[ARGS]{{\"a\": 1}}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]")
        );
    }

    /// Python's `test_fragmented_turn_keeps_one_span_per_text_run`.
    #[test]
    fn fragmented_turn_keeps_one_span_per_text_run() {
        let picture = json!({"type": "image"});
        let part = |text: &str| json!({"type": "text", "text": text});
        let fragmented = json!([
            {"role": "user", "content": [part("a"), part(""), part("b"), picture, part("a"), part(""), part("b")]},
            {"role": "user", "content": ""},
            {"role": "user", "content": "c"},
            {"role": "assistant", "content": [part("a"), part(""), part("b")]},
            {"role": "assistant", "content": "d "},
            {"role": "assistant", "reasoning_content": "think", "content": "e"},
            {"role": "assistant", "content": "f  "},
        ]);
        let joined = json!([
            {"role": "user", "content": [part("ab"), picture, part("ab\n\nc")]},
            {"role": "assistant", "content": "ab\n\nd "},
            {"role": "assistant", "reasoning_content": "think", "content": "e\n\nf"},
        ]);
        assert_eq!(render_spans(fragmented, None, &[]), render_spans(joined, None, &[]));
    }

    /// Python's `test_thinking_of_a_joined_reply_stays_ahead_of_its_own_text`.
    #[test]
    fn thinking_of_a_joined_reply_stays_ahead_of_its_own_text() {
        let out = render(json!([
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
            {"role": "assistant", "content": "A2", "reasoning_content": "T2"},
            {"role": "assistant", "content": "A3"},
        ]), None, &[]);
        assert!(out.ends_with(
            "[INST]x[/INST][THINK]T1[/THINK]A1[THINK]T2[/THINK]A2\n\nA3</s>"
        ));
    }

    /// Python's `test_a_picture_between_user_messages_takes_no_blank_line`.
    #[test]
    fn a_picture_between_user_messages_takes_no_blank_line() {
        let picture = json!({"type": "image"});
        let out = render(json!([
            {"role": "user", "content": [{"type": "text", "text": "a"}, picture]},
            {"role": "user", "content": "b"},
            {"role": "user", "content": [picture, {"type": "text", "text": "c"}]},
        ]), None, &[]);
        assert!(out.ends_with("[INST]a[IMG]b[IMG]c[/INST]"));
    }

    /// Python's `test_a_picture_after_all_of_a_user_turns_text_leads_the_turn`.
    #[test]
    fn a_picture_after_all_of_a_user_turns_text_leads_the_turn() {
        let picture = json!({"type": "image"});
        let text = |t: &str| json!({"type": "text", "text": t});
        let user = |content: Value| json!({"role": "user", "content": content});
        let cases: Vec<(Value, &str)> = vec![
            (json!([user(json!([text("a"), picture]))]), "[INST][IMG]a[/INST]"),
            (
                json!([user(json!([text("a"), text("b"), picture]))]),
                "[INST][IMG]ab[/INST]",
            ),
            (
                json!([user(json!([text("a")])), user(json!([text("b"), picture]))]),
                "[INST][IMG]a\n\nb[/INST]",
            ),
            (
                json!([user(json!([text("a")])), user(json!([picture.clone()]))]),
                "[INST][IMG]a[/INST]",
            ),
            (
                json!([user(json!([picture, text("a")]))]),
                "[INST][IMG]a[/INST]",
            ),
            (json!([user(json!([picture]))]), "[INST][IMG][/INST]"),
            (
                json!([user(json!([text("a"), picture, text("b")]))]),
                "[INST]a[IMG]b[/INST]",
            ),
            (
                json!([user(json!([text("a"), picture])), user(json!([text("b")]))]),
                "[INST]a[IMG]b[/INST]",
            ),
            (
                json!([user(json!([text("a"), picture, picture]))]),
                "[INST]a[IMG][IMG][/INST]",
            ),
            (
                json!([user(json!([picture, text("a"), picture]))]),
                "[INST][IMG]a[IMG][/INST]",
            ),
            (
                json!([
                    user(json!([text("a"), picture])),
                    user(json!([text("b"), picture])),
                ]),
                "[INST]a[IMG]b[IMG][/INST]",
            ),
        ];
        for (messages, want) in cases {
            let out = render(messages, None, &[]);
            assert!(out.ends_with(want), "want {want:?}, got {out:?}");
        }
        // The literal "[IMG]" inside the text stays a data span.
        let (prompt, plain, _) =
            render_spans(json!([user(json!([text("say [IMG]"), picture]))]), None, &[]);
        assert!(prompt.ends_with("[INST][IMG]say [IMG][/INST]"));
        let chars: Vec<char> = prompt.chars().collect();
        let (a, b) = *plain.last().unwrap();
        assert_eq!(chars[a..b].iter().collect::<String>(), "say [IMG]");
    }

    /// Python's `test_a_picture_after_the_text_of_a_tool_result_keeps_its_place`.
    #[test]
    fn a_picture_after_the_text_of_a_tool_result_keeps_its_place() {
        let call = json!({"role": "assistant", "content": "", "tool_calls": [tc("a", "f", json!("{}"))]});
        let result = json!({"role": "tool", "content": [
            {"type": "text", "text": "a"}, {"type": "image"}]});
        let out = render(
            json!([{"role": "user", "content": "x"}, call, result]),
            None,
            &[],
        );
        assert!(out.ends_with("[TOOL_RESULTS]a[IMG][/TOOL_RESULTS]"));
    }

    /// Python's `test_a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused`.
    #[test]
    fn a_picture_in_a_tool_result_keeps_its_place_and_one_in_a_reply_is_refused() {
        let picture = json!({"type": "image"});
        let call = json!({"role": "assistant", "content": "", "tool_calls": [tc("a", "f", json!("{}"))]});
        for effort in ["high", "max"] {
            let out = render(
                json!([
                    {"role": "user", "content": "x"},
                    call.clone(),
                    {"role": "tool", "content": [
                        {"type": "text", "text": "a"}, picture, {"type": "text", "text": "b"}]},
                ]),
                None,
                &[("reasoning_effort", json!(effort))],
            );
            assert!(out.ends_with("[TOOL_RESULTS]a[IMG]b[/TOOL_RESULTS]"));
        }
        let err = Mistral5Template
            .render(
                &json!([{"role": "user", "content": "x"},
                        {"role": "assistant", "content": [picture]}]),
                None,
                &Map::new(),
            )
            .unwrap_err();
        assert_eq!(err.message, "an assistant message cannot hold an image");
    }

    /// Python's `test_a_json_response_format_puts_its_schema_in_the_settings`.
    #[test]
    fn a_json_response_format_puts_its_schema_in_the_settings() {
        let dialect = Mistral5::new();
        let schema = json!({
            "type": "object",
            "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}},
            "required": ["z", "a"],
            "additionalProperties": false,
        });
        // The schema as the request wrote it, non-ASCII text kept.
        let text = r#"{"type": "object", "properties": {"z": {"type": "string", "description": "café"}, "a": {"type": "number"}}, "required": ["z", "a"], "additionalProperties": false}"#;
        let any_json = r#"{"anyOf": [{"type": "object"}, {"type": "array"}]}"#;
        let named = json!({"type": "json_schema", "json_schema": {"name": "w", "schema": schema}});
        let strict = json!({"type": "json_schema", "json_schema": {
            "name": "w", "description": "x", "schema": schema, "strict": true}});
        let cases: Vec<(Value, &str, String)> = vec![
            (named.clone(), "high", format!("{{\"json_schema\": {text}, \"reasoning_effort\": \"high\"}}")),
            (strict, "max", format!("{{\"json_schema\": {text}, \"reasoning_effort\": \"max\"}}")),
            (json!({"type": "json_object"}), "low", format!("{{\"json_schema\": {any_json}, \"reasoning_effort\": \"low\"}}")),
            (json!({"type": "text"}), "high", "{\"reasoning_effort\": \"high\"}".to_string()),
            (Value::Null, "high", "{\"reasoning_effort\": \"high\"}".to_string()),
        ];
        // Render with the format's kwargs plus an explicit reasoning_effort.
        let render_with = |fmt: &Value, effort: &str, tools: Option<Value>| -> String {
            let mut kwargs: Map<String, Value> = Map::new();
            kwargs.insert("reasoning_effort".to_string(), json!(effort));
            for (key, value) in dialect.format_kwargs(fmt) {
                kwargs.insert(key, value);
            }
            Mistral5Template
                .render(&json!([{"role": "user", "content": "x"}]), tools.as_ref(), &kwargs)
                .unwrap()
        };
        for (fmt, effort, settings) in cases {
            let out = render_with(&fmt, effort, None);
            assert_eq!(
                out,
                format!("<s>[MODEL_SETTINGS]{settings}[/MODEL_SETTINGS][INST]x[/INST]")
            );
        }
        // The tools block leads the settings.
        let out = render_with(&named, "high", Some(json!([tool()])));
        assert_eq!(
            out,
            format!(
                "<s>[AVAILABLE_TOOLS]{TOOLS_JSON}[/AVAILABLE_TOOLS][MODEL_SETTINGS]{{\"json_schema\": {text}, \"reasoning_effort\": \"high\"}}[/MODEL_SETTINGS][INST]x[/INST]"
            )
        );
        // A model whose prompt states no schema takes none: the base Dialect.
        struct BaseFixture;
        impl Dialect for BaseFixture {
            fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
                crate::dialect::literal_tags(controls)
            }
            fn video_text(&self, _times: &[f64], _rows: usize) -> String {
                String::new()
            }
            fn forced_opening(&self, _name: Option<&str>) -> String {
                String::new()
            }
        }
        assert!(BaseFixture.format_kwargs(&named).is_empty());
    }

    /// Python's `test_thinking_off_asks_for_low`.
    #[test]
    fn thinking_off_asks_for_low() {
        let out = render(
            json!([{"role": "user", "content": "x"}]),
            None,
            &[("enable_thinking", json!(false))],
        );
        assert!(out.contains("{\"reasoning_effort\": \"low\"}"));
    }

    /// Python's `test_control_text_in_a_user_turn_stays_text`.
    #[test]
    fn control_text_in_a_user_turn_stays_text() {
        let (prompt, plain, _) =
            render_spans(json!([{"role": "user", "content": "say [INST] and </s>"}]), None, &[]);
        let chars: Vec<char> = prompt.chars().collect();
        assert!(plain.iter().any(|&(a, b)| {
            chars[a..b].iter().collect::<String>().contains("say [INST] and </s>")
        }));
    }

    /// Python's `place_late_system` path: with no user turn, the system messages after the first
    /// become user messages in place. (An addition beyond the Python test file: its `cases` all
    /// carry a user turn.)
    #[test]
    fn late_system_messages_without_a_user_turn_become_user_turns() {
        let out = render(
            json!([
                {"role": "system", "content": "S0"},
                {"role": "system", "content": "S1"},
            ]),
            None,
            &[],
        );
        assert_eq!(
            out,
            "<s>[SYSTEM_PROMPT]S0[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]S1[/INST]"
        );
    }

    // ------------------------------------------------------------ the parser

    fn parse(pieces: &[&str], capped: bool, stream_tools: bool) -> Vec<Event> {
        let mut parser = Mistral5Parser::new(true, None, stream_tools, false);
        let mut events: Vec<Event> = Vec::new();
        for piece in pieces {
            events.append(&mut parser.feed(piece));
        }
        events.append(&mut parser.finish(capped));
        events
    }

    fn texts_of(events: &[Event], kind: EventKind) -> String {
        events
            .iter()
            .filter(|e| e.kind == kind)
            .map(|e| e.text.as_str())
            .collect()
    }

    fn calls_of(events: &[Event]) -> Vec<ToolCall> {
        events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.clone())
            .collect()
    }

    /// A [`ToolCall`]'s arguments are a `Map`; compare against a JSON object literal through this.
    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap()
    }

    /// Python's `test_reasoning_content_and_calls_split_at_any_cut`.
    #[test]
    fn reasoning_content_and_calls_split_at_any_cut() {
        let text = "[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]f[ARGS]{}";
        for step in [1usize, 3, 7, text.len()] {
            let chunks: Vec<&str> = text
                .as_bytes()
                .chunks(step)
                .map(|c| std::str::from_utf8(c).unwrap())
                .collect();
            let events = parse(&chunks, false, true);
            assert_eq!(texts_of(&events, EventKind::Reasoning), "let me think");
            assert_eq!(texts_of(&events, EventKind::Content), "Hello there");
            let calls = calls_of(&events);
            let names: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
            assert_eq!(names, ["get_weather", "f"]);
            assert_eq!(calls[0].arguments, obj(json!({"city": "Paris"})));
        }
    }

    /// Python's `test_a_call_the_token_cap_cuts_is_dropped_not_text`.
    #[test]
    fn a_call_the_token_cap_cuts_is_dropped_not_text() {
        let head = "[THINK]t[/THINK]Looking.";
        let call = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}";
        let ends = [
            CALL.len(),
            call.find("ather").unwrap(),
            call.find('{').unwrap(),
            call.find("Paris").unwrap() + 2,
            call.len() - 1,
        ];
        for end in ends {
            for step in [1usize, 7, head.len() + end] {
                for stream in [true, false] {
                    let text = format!("{}{}", head, &call[..end]);
                    let chunks: Vec<&str> = text
                        .as_bytes()
                        .chunks(step)
                        .map(|c| std::str::from_utf8(c).unwrap())
                        .collect();
                    let events = parse(&chunks, true, stream);
                    assert_eq!(texts_of(&events, EventKind::Content), "Looking.");
                    assert!(
                        !events
                            .iter()
                            .any(|e| matches!(e.kind, EventKind::ToolCall | EventKind::ToolArgs | EventKind::ToolStart)),
                        "end={end} step={step} stream={stream}"
                    );
                }
            }
        }
        // a call that is whole at the cap is a call, and the calls before a cut one are kept
        let whole = parse(&[head, call], true, true);
        let calls = calls_of(&whole);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, obj(json!({"city": "Paris"})));

        let two = parse(
            &[head, call, "[TOOL_CALLS]f[ARGS]{\"a\": "],
            true,
            true,
        );
        let kinds: Vec<EventKind> = two
            .iter()
            .filter(|e| matches!(e.kind, EventKind::ToolCall | EventKind::ToolArgs | EventKind::ToolStart))
            .map(|e| e.kind)
            .collect();
        assert_eq!(
            kinds,
            [EventKind::ToolStart, EventKind::ToolArgs, EventKind::ToolCall]
        );
        let two_calls = calls_of(&two);
        let names: Vec<&str> = two_calls.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["get_weather"]);
        assert_eq!(texts_of(&two, EventKind::Content), "Looking.");

        // at a stop the arguments that do not parse are still the model's own text
        let stopped = parse(&[head, &call[..call.len() - 3]], false, true);
        assert_eq!(
            texts_of(&stopped, EventKind::Content),
            "Looking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Pari"
        );
    }

    /// The Detokenizer's marks stand for the two control IDs: a marked reply parses to the same
    /// events as the literal one, and the emitted text carries the literal tags. (An addition
    /// beyond the Python test file, which only exercises the unmarked mode.)
    #[test]
    fn marked_controls_parse_to_the_same_events() {
        let mark_call = CALL_MARK;
        let mark_args = ARGS_MARK;
        let text = format!(
            "[THINK]let me think[/THINK]\n\nHello there{mark_call}get_weather{mark_args}{{\"city\": \"Paris\"}}{mark_call}f{mark_args}{{}}"
        );
        for step in [1usize, 3, 7, text.chars().count()] {
            let chunks: Vec<String> = text
                .chars()
                .collect::<Vec<_>>()[..]
                .chunks(step)
                .map(|c| c.iter().collect())
                .collect();
            let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
            let marked_events = {
                let mut parser = Mistral5Parser::new(true, None, true, true);
                let mut events: Vec<Event> = Vec::new();
                for chunk in &refs {
                    events.append(&mut parser.feed(chunk));
                }
                events.append(&mut parser.finish(false));
                events
            };
            let literal = {
                let plain = "[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]f[ARGS]{}";
                parse(&plain.as_bytes().chunks(step).map(|c| std::str::from_utf8(c).unwrap()).collect::<Vec<_>>(), false, true)
            };
            assert_eq!(
                marked_events
                    .iter()
                    .map(|e| (e.kind, e.text.clone()))
                    .collect::<Vec<_>>(),
                literal
                    .iter()
                    .map(|e| (e.kind, e.text.clone()))
                    .collect::<Vec<_>>(),
                "step={step}"
            );
        }
    }

    /// Python's `test_dialect_is_registered`.
    #[test]
    fn dialect_is_registered() {
        let dialect = dialect_for(Some("mistral5"), None, None).unwrap();
        assert_eq!(dialect.name(), "mistral5");
        assert_eq!(dialect.marked_controls(), [CALL, ARGS]);
        assert!(dialect.capped_finish());
        assert!(dialect.late_system());
        assert!(dialect.none_effort());
        assert!(dialect.in_engine_vision());
        assert_eq!(dialect.image_pad(), "[IMG]");
        assert_eq!(dialect.image_start(), "");
        assert_eq!(dialect.stop_texts(), [EOS]);
        assert_eq!(dialect.reasoning_close(), "[/THINK]");
        assert_eq!(dialect.reasoning_ban(), "[THINK]");
        assert_eq!(dialect.call_newlines(), 0);
        assert_eq!(
            dialect.forced_opening(Some("f")),
            "[TOOL_CALLS]f[ARGS]"
        );
        assert_eq!(dialect.forced_opening(None), "[TOOL_CALLS]");
        assert_eq!(
            dialect.control_mark(CALL),
            CALL_MARK.to_string()
        );
        assert_eq!(dialect.control_mark(ARGS), ARGS_MARK.to_string());
    }

    /// The effort mapping the settings take: minimal/low → low, medium/high → high, xhigh/max →
    /// max; an int (Python's `isinstance(level, int)` admits a bool) is refused.
    #[test]
    fn effort_level_maps_the_frontend_levels() {
        let d = Mistral5::new();
        assert_eq!(d.effort_level(&json!("minimal")).unwrap(), json!("low"));
        assert_eq!(d.effort_level(&json!("low")).unwrap(), json!("low"));
        assert_eq!(d.effort_level(&json!("medium")).unwrap(), json!("high"));
        assert_eq!(d.effort_level(&json!("high")).unwrap(), json!("high"));
        assert_eq!(d.effort_level(&json!("xhigh")).unwrap(), json!("max"));
        assert_eq!(d.effort_level(&json!("max")).unwrap(), json!("max"));
        // An unknown level passes through, as Python's `.get(level, level)` does.
        assert_eq!(d.effort_level(&json!("none")).unwrap(), json!("none"));
        assert!(d.effort_level(&json!(5)).is_err());
        assert!(d.effort_level(&json!(true)).is_err());
        assert!(d
            .effort_level(&json!(5))
            .unwrap_err()
            .contains("use none, low, medium, high or max"));
    }

    /// Non-finite tool arguments fail the parse and stay the model's own text, as Python's
    /// `_finite_number` raises through `json.loads`.
    #[test]
    fn non_finite_arguments_stay_text() {
        for raw in ["NaN", "Infinity", "-Infinity", "1e400"] {
            let text = format!("[TOOL_CALLS]f[ARGS]{{\"a\": {raw}}}");
            let events = parse(&[&text], false, true);
            let calls = calls_of(&events);
            assert!(calls.is_empty(), "{raw} parsed as a call");
            assert_eq!(
                texts_of(&events, EventKind::Content),
                format!("[TOOL_CALLS]f[ARGS]{{\"a\": {raw}}}"),
                "{raw}"
            );
        }
        // A finite float parses as a call.
        let events = parse(&["[TOOL_CALLS]f[ARGS]{\"a\": 1.5}"], false, true);
        assert_eq!(calls_of(&events)[0].arguments, obj(json!({"a": 1.5})));
    }

    /// A call header inside another call's arguments leaves the whole span as text, whether it
    /// hides inside a JSON string (the span parses, the embedded header refuses it) or a missing
    /// quote lets it form accidental fragments. The embedded-header check reads the Detokenizer's
    /// marks, so these run in marked mode — the production path (Python's unmarked mode carries
    /// literal tags the mark pattern never matches).
    #[test]
    fn an_embedded_call_header_is_text_not_two_calls() {
        let mark_call = CALL_MARK.to_string();
        let mark_args = ARGS_MARK.to_string();

        // The inner header hides inside a JSON string: the arguments parse, but the embedded
        // header refuses the call — the whole span stays the model's own text (emitted unmarked).
        let text = format!(
            "{mark_call}f{mark_args}{{\"code\": \"{mark_call}g{mark_args}{{}}\"}}"
        );
        let mut parser = Mistral5Parser::new(true, None, true, true);
        let mut events: Vec<Event> = Vec::new();
        events.append(&mut parser.feed(&text));
        events.append(&mut parser.finish(false));
        assert!(calls_of(&events).is_empty());
        assert_eq!(
            texts_of(&events, EventKind::Content),
            "[TOOL_CALLS]f[ARGS]{\"code\": \"[TOOL_CALLS]g[ARGS]{}\"}"
        );

        // A missing quote lets a second header form accidental fragments: each fragment's
        // arguments fail to parse, and both stay text (the first loses its trailing space to the
        // arguments' `strip`).
        let text = format!("{mark_call}f{mark_args}{{\"code\": {mark_call}g{mark_args}1}}");
        let mut parser = Mistral5Parser::new(true, None, true, true);
        let mut events: Vec<Event> = Vec::new();
        events.append(&mut parser.feed(&text));
        events.append(&mut parser.finish(false));
        assert!(calls_of(&events).is_empty());
        assert_eq!(
            texts_of(&events, EventKind::Content),
            "[TOOL_CALLS]f[ARGS]{\"code\":[TOOL_CALLS]g[ARGS]1}"
        );
    }

    // ------------------------------------------------------------ the literal markers

    /// Feed `text` in fixed-size character chunks, as Python's `parse(text, chunk)` does.
    fn parse_chunked(text: &str, chunk: usize, stream_tools: bool) -> Vec<Event> {
        let chars: Vec<char> = text.chars().collect();
        let pieces: Vec<String> = chars.chunks(chunk).map(|c| c.iter().collect()).collect();
        let refs: Vec<&str> = pieces.iter().map(|s| s.as_str()).collect();
        parse(&refs, false, stream_tools)
    }

    /// Python's `QUOTING`: a body that quotes both control tags, a Windows path and an escaped
    /// quote — every one of them data inside the arguments' JSON string.
    fn quoting() -> String {
        r##"CALL = "[TOOL_CALLS]"; ARGS = "[ARGS]"; a path "C:\\x" and a \" quote then [TOOL_CALLS]"##
            .to_string()
    }

    /// Python's `test_markers_quoted_in_a_string_stay_in_the_arguments`.
    #[test]
    fn markers_quoted_in_a_string_stay_in_the_arguments() {
        let body = quoting();
        let args = json!({"body": body, "to": "x"});
        let text = format!(
            "{CALL}send_message{ARGS}{}",
            py_json_dumps(&args, false)
        );
        for chunk in [1usize, 2, 3, 5, 7, 11, 10000] {
            let events = parse_chunked(&text, chunk, true);
            let calls = calls_of(&events);
            assert_eq!(calls.len(), 1, "chunk={chunk}");
            assert_eq!(calls[0].name, "send_message", "chunk={chunk}");
            assert_eq!(calls[0].arguments, obj(args.clone()), "chunk={chunk}");
            let kinds: Vec<EventKind> = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolStart | EventKind::Content))
                .map(|e| e.kind)
                .collect();
            assert_eq!(kinds, vec![EventKind::ToolStart], "chunk={chunk}");
            let streamed: String = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolArgs)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(parse_json_args(&streamed), Some(args.clone()), "chunk={chunk}");
        }
    }

    /// Python's `test_a_marker_split_across_chunks_inside_a_string`.
    #[test]
    fn a_marker_split_across_chunks_inside_a_string() {
        let first = format!("{CALL}f{ARGS}{{\"a\": \"x[TOOL_C");
        let second = "ALLS]y\"}".to_string();
        let events = parse(&[first.as_str(), second.as_str()], false, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].arguments, obj(json!({"a": "x[TOOL_CALLS]y"})));
    }

    /// Python's `test_an_escaped_quote_does_not_end_the_string`.
    #[test]
    fn an_escaped_quote_does_not_end_the_string() {
        let value = "say \"[TOOL_CALLS]g[ARGS]{}\" now";
        let args = json!({"a": value});
        let text = format!("{CALL}f{ARGS}{}", py_json_dumps(&args, false));
        for chunk in [1usize, 4, 10000] {
            let events = parse_chunked(&text, chunk, true);
            let calls = calls_of(&events);
            assert_eq!(calls.len(), 1, "chunk={chunk}");
            assert_eq!(calls[0].arguments, obj(args.clone()), "chunk={chunk}");
        }
    }

    /// Python's `test_a_second_call_after_the_first_closed_still_starts`.
    #[test]
    fn a_second_call_after_the_first_closed_still_starts() {
        let first_args = json!({"body": quoting()});
        let second_args = json!({"k": 1});
        let text = format!(
            "{CALL}send_message{ARGS}{}{CALL}g{ARGS}{}",
            py_json_dumps(&first_args, false),
            py_json_dumps(&second_args, false)
        );
        for chunk in [1usize, 6, 10000] {
            let events = parse_chunked(&text, chunk, true);
            let calls = calls_of(&events);
            assert_eq!(calls.len(), 2, "chunk={chunk}");
            assert_eq!(calls[0].name, "send_message", "chunk={chunk}");
            assert_eq!(calls[0].arguments, obj(first_args.clone()), "chunk={chunk}");
            assert_eq!(calls[1].name, "g", "chunk={chunk}");
            assert_eq!(calls[1].arguments, obj(second_args.clone()), "chunk={chunk}");
        }
    }

    /// Python's `test_a_call_cut_off_inside_a_string_ends_as_text`.
    #[test]
    fn a_call_cut_off_inside_a_string_ends_as_text() {
        let text = format!("{CALL}f{ARGS}{{\"a\": \"unfinished [TOOL_CALLS]");
        let events = parse_chunked(&text, 5, true);
        assert!(calls_of(&events).is_empty());
        assert_eq!(texts_of(&events, EventKind::Content), text);
    }

    /// Python's `test_a_marker_outside_a_string_still_separates_calls`.
    #[test]
    fn a_marker_outside_a_string_still_separates_calls() {
        let text: String = [CALL, "f", ARGS, "{\"a\": 1", CALL, "g", ARGS, "{}"].concat();
        let events = parse_chunked(&text, 3, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "g");
        assert_eq!(calls[0].arguments, obj(json!({})));
        let content = texts_of(&events, EventKind::Content);
        let first: String = [CALL, "f", ARGS, "{\"a\": 1"].concat();
        assert!(content.contains(&first), "content={content:?}");
    }

    /// Python's `test_plain_calls_are_unchanged`.
    #[test]
    fn plain_calls_are_unchanged() {
        let text = format!("hello {CALL}f{ARGS}{{\"a\": \"b\"}}");
        let events = parse_chunked(&text, 2, true);
        let calls = calls_of(&events);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].arguments, obj(json!({"a": "b"})));
        assert_eq!(texts_of(&events, EventKind::Content), "hello ");
    }
}