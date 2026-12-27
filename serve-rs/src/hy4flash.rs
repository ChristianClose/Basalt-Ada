//! The Hy4-flash dialect: the model's Jinja chat template, `<think>` reasoning and `<tool_calls>` calls.
//!
//! Every special token of the template carries one suffix (`:opensource` in the Hugging Face release, another in a
//! quantized release's template); the dialect reads it from the template text it is given. A reply is optional
//! reasoning ending in `</think>`, the answer, then `<tool_calls>` holding `<tool_call>NAME<arg_key>K</arg_key>
//! <arg_value>V</arg_value>...</tool_call>` elements: a string value is written as it is, any other value as JSON.
//!
//! Python→Rust correspondence (`serve/models/hy4flash.py`):
//! - `suffix_of`'s `ValueError` becomes `Err(String)`; `template()` wraps it in a [`TemplateRequestError`] (a
//!   `ValueError` subclass), so a template without the HYTK suffix is refused the way Python refuses it.
//! - Python's `str.format(*args)` (`'<｜hy_start{}｜>'.format(HYTK)`) is a minijinja unknown method; the
//!   `chat_template` engine bridges it (auto-numbering `{}` substitution). `_encode_str` is
//!   `json.encoder.encode_basestring` (ensure_ascii=False), which `py_json_dump` reproduces for a string; its
//!   `[1:-1]` (the escaped content without the quotes) is [`encode_str_inner`]. `_JSON_ENCODE`
//!   (`JSONEncoder(ensure_ascii=False).encode`) is [`py_json_dump`].
//! - The Dialect trait's `&'static` accessors (`stop_texts`/`reasoning_close`/`image_pad`/`image_start`) are
//!   suffix-dynamic here, so [`Hy4Flash`] leaks the token texts once per `template()`/construction and hands out
//!   the `&'static` views (Python sets them as instance attributes in `_tokens`).
//! - Python's `Hy4Flash` does not override `video_text`: the base `Dialect` raises `NotImplementedError`, so
//!   [`Dialect::video_text`] is `unimplemented!` here.
//!
//! Staged like the other dialects: `template()`/`parser()` are inherent methods (the common `Template`/`Parser`
//! trait lands with the service layer, p4-router-service), and `dialect_for` accepts `hy4flash`/`hy_v4_flash`.
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::qwen4::{py_json_dump, py_repr};
use crate::tool_calls::{decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall};
use fancy_regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::LazyLock;

/// The token suffix the Hugging Face release's template names.
pub const OFFICIAL_SUFFIX: &str = ":opensource";

/// The marks of the dialect's own tokens while a message is rendered (`literal_tags`).
const MARK0: u32 = 0xF2100;

/// Python's `SUFFIX`: the template's HYTK variable assignment, capturing the suffix in group 2. The closing quote
/// must match the opening one (the `\1` backreference `fancy-regex` carries and the `regex` crate does not).
static SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"\{%-?\s*set\s+HYTK\s*=\s*(['"])(.*?)\1"#).expect("the HYTK suffix pattern compiles")
});

/// Python's `suffix_of`: the token suffix a template names (its HYTK variable). A template without one is not a
/// Hy4-flash template.
pub fn suffix_of(source: &str) -> Result<String, String> {
    let captures = SUFFIX
        .captures(source)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "this chat template has no HYTK token suffix: not a Hy4-flash template".to_string())?;
    Ok(captures
        .get(2)
        .map(|m| m.as_str().to_string())
        .unwrap_or_default())
}

/// Python's `_encode_str(s)[1:-1]`: the JSON-escaped content of `s` (non-ASCII kept as-is, control characters as
/// `\uXXXX`, quotes and backslashes escaped) without the surrounding quotes. `py_json_dump` is
/// `json.dumps(s, ensure_ascii=False)`, i.e. `encode_basestring(s)`, so stripping its quotes is exact.
fn encode_str_inner(text: &str) -> String {
    let encoded = py_json_dump(&Value::String(text.to_string()));
    encoded[1..encoded.len() - 1].to_string()
}

// ---------------------------------------------------------------- the token set

/// Python's `Tags`: the template's special tokens for one suffix. The `｜` is U+FF5C and the `▁` is U+2581.
#[derive(Debug, Clone)]
pub struct Tags {
    pub suffix: String,
    pub start: String,
    pub middle: String,
    pub end: String,
    pub image_start: String,
    pub image_pad: String,
    pub image_end: String,
    pub video_start: String,
    pub video_pad: String,
    pub video_end: String,
    pub reasoning_mode: String,
    pub think: String,
    pub think_end: String,
    pub calls: String,
    pub calls_end: String,
    pub call: String,
    pub call_end: String,
    pub key: String,
    pub key_end: String,
    pub value: String,
    pub value_end: String,
    pub response: String,
    pub response_end: String,
}

impl Tags {
    /// Python's `Tags.__init__`: every token is the template's notation for `suffix`.
    pub fn new(suffix: &str) -> Self {
        Self {
            suffix: suffix.to_string(),
            start: format!("<｜hy_start{suffix}｜>"),
            middle: format!("<｜hy_middle{suffix}｜>"),
            end: format!("<｜hy_end{suffix}｜>"),
            image_start: format!("<｜hy_image▁start{suffix}｜>"),
            image_pad: format!("<｜hy_image▁pad{suffix}｜>"),
            image_end: format!("<｜hy_image▁end{suffix}｜>"),
            video_start: format!("<｜hy_video▁start{suffix}｜>"),
            video_pad: format!("<｜hy_video▁pad{suffix}｜>"),
            video_end: format!("<｜hy_video▁end{suffix}｜>"),
            reasoning_mode: format!("<｜reasoning_mode{suffix}｜>"),
            think: format!("<think{suffix}>"),
            think_end: format!("</think{suffix}>"),
            calls: format!("<tool_calls{suffix}>"),
            calls_end: format!("</tool_calls{suffix}>"),
            call: format!("<tool_call{suffix}>"),
            call_end: format!("</tool_call{suffix}>"),
            key: format!("<arg_key{suffix}>"),
            key_end: format!("</arg_key{suffix}>"),
            value: format!("<arg_value{suffix}>"),
            value_end: format!("</arg_value{suffix}>"),
            response: format!("<tool_response{suffix}>"),
            response_end: format!("</tool_response{suffix}>"),
        }
    }

    /// Python's `Tags.all()`: every token notation (the suffix itself is not a token), in the order the attributes
    /// are set — the order `literal_tags` spends control marks in.
    pub fn all(&self) -> Vec<&str> {
        vec![
            &self.start,
            &self.middle,
            &self.end,
            &self.image_start,
            &self.image_pad,
            &self.image_end,
            &self.video_start,
            &self.video_pad,
            &self.video_end,
            &self.reasoning_mode,
            &self.think,
            &self.think_end,
            &self.calls,
            &self.calls_end,
            &self.call,
            &self.call_end,
            &self.key,
            &self.key_end,
            &self.value,
            &self.value_end,
            &self.response,
            &self.response_end,
        ]
    }
}

// ---------------------------------------------------------------- the incremental parser

/// The parser's channel: `state` is reasoning, content or the call block (Python's string `state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    Call,
}

/// Where inside a call block the parser is: between | name | args | key | open | value (Python's string `sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    Between,
    Name,
    Args,
    Key,
    Open,
    Value,
}

/// Python's `Hy4Parser`: incremental parser of the model's text. Text is held back while it may still be the
/// start of a marker, so a tag split across deltas is never read as the answer.
pub struct Hy4Parser {
    /// The dialect's tokens for the suffix (a clone: the parser outlives the dialect that made it).
    t: Tags,
    state: State,
    buf: String,
    stream_tools: bool,
    /// Each tool's name → its parameter schemas, so an argument can be decoded per its own type.
    props: HashMap<String, Map<String, Value>>,
    /// Inside a call block: between | name | args | key | open | value.
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// No argument written yet: the next one opens the streamed JSON object without a comma.
    first: bool,
    /// The parameter whose value is being read ("" when none is).
    key: String,
    /// The current parameter's JSON schema, for decoding its value.
    schema: Option<Value>,
    /// Whether the current value is streamed as the text it is (a string value); any other is decoded whole.
    text_value: bool,
    /// The raw pieces of the current argument's value, joined then decoded at its close.
    raw_parts: Vec<String>,
    /// A call has been seen in this block: a stray `<tool_calls...>` opener is text only before the first.
    block_called: bool,
}

impl Hy4Parser {
    /// Python's `Hy4Parser.__init__`. `tools` are bare function objects (the function, not its
    /// `{"type": "function", ...}` wrapper), as the frontend supplies them.
    pub fn new(tags: &Tags, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut props: HashMap<String, Map<String, Value>> = HashMap::new();
        if let Some(tools) = tools {
            for tool in tools {
                let name = tool
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                props.insert(name, tool_properties(Some(tool)));
            }
        }
        Self {
            t: tags.clone(),
            state: if thinking { State::Reasoning } else { State::Content },
            buf: String::new(),
            stream_tools,
            props,
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: None,
            text_value: false,
            raw_parts: Vec::new(),
            block_called: false,
        }
    }

    /// Python's `raw` property: the raw pieces of the current argument joined.
    pub fn raw(&self) -> String {
        self.raw_parts.concat()
    }

    /// Python's `_args`: one streamed argument piece, only while streaming is on.
    fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolArgs,
                piece.to_string(),
                self.call.clone(),
            ));
        }
    }

    /// Python's `_end_call`: close the streamed JSON and report the call (with the arguments read so far).
    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = &self.call {
            let final_call = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(
                EventKind::ToolCall,
                String::new(),
                Some(final_call),
            ));
        }
        self.call = None;
    }

    /// Python's `_reasoning`: advance reasoning; true when the state changed and the buffer is worth re-reading.
    fn reasoning_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event::reasoning(self.buf.clone()));
            self.buf.clear();
            return false;
        }
        let think_end = self.t.think_end.clone();
        let calls = self.t.calls.clone();
        let end = self.buf.find(think_end.as_str()).map(|i| i as i64).unwrap_or(-1);
        let calls_at = self.buf.find(calls.as_str()).map(|i| i as i64).unwrap_or(-1);
        if end >= 0 && (calls_at < 0 || end < calls_at) {
            let end = end as usize;
            if end > 0 {
                out.push(Event::reasoning(self.buf[..end].to_string()));
            }
            self.buf = self.buf[end + think_end.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        if calls_at >= 0 {
            // the thinking ran straight into the calls
            let calls_at = calls_at as usize;
            if calls_at > 0 {
                out.push(Event::reasoning(self.buf[..calls_at].to_string()));
            }
            self.buf = self.buf[calls_at + calls.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let holds = [think_end.as_str(), calls.as_str()];
        let keep = hold_back(&self.buf, &holds);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::reasoning(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`: advance the answer; true when the state changed and the buffer is worth re-reading.
    fn content_step(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.buf.contains('<') {
            out.push(Event::content(self.buf.clone()));
            self.buf.clear();
            return false;
        }
        let calls = self.t.calls.clone();
        let calls_at = self.buf.find(calls.as_str()).map(|i| i as i64).unwrap_or(-1);
        if calls_at >= 0 {
            let calls_at = calls_at as usize;
            if calls_at > 0 {
                out.push(Event::content(self.buf[..calls_at].to_string()));
            }
            self.buf = self.buf[calls_at + calls.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Between;
            self.block_called = false;
            return true;
        }
        let holds = [calls.as_str()];
        let keep = hold_back(&self.buf, &holds);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::content(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_call`: advance inside the call block; true when more may follow in the buffer.
    fn call_step(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Value => self.call_value_step(out),
            Sub::Between => self.call_between_step(out),
            Sub::Name => self.call_name_step(out),
            Sub::Args => self.call_args_step(out),
            Sub::Key => self.call_key_step(out),
            Sub::Open => self.call_open_step(out),
        }
    }

    /// Python's `_call`, the `sub == "value"` branch: read one argument's value.
    fn call_value_step(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.buf.contains('<') {
            if !self.buf.is_empty() {
                self.raw_parts.push(self.buf.clone());
                if self.text_value && self.stream_tools {
                    out.push(Event::with_call(
                        EventKind::ToolArgs,
                        encode_str_inner(&self.buf),
                        self.call.clone(),
                    ));
                }
                self.buf.clear();
            }
            return false;
        }
        let value_end = self.t.value_end.clone();
        if let Some(end) = self.buf.find(value_end.as_str()) {
            let end = end as usize;
            let text = &self.buf[..end];
            if !text.is_empty() {
                self.raw_parts.push(text.to_string());
            }
            let raw = self.raw_parts.concat();
            self.raw_parts = Vec::new();
            let decoded = decode_param(&raw, self.schema.as_ref());
            self.args.insert(self.key.clone(), decoded.clone());
            if self.stream_tools {
                if self.text_value {
                    self.args_event(out, &(encode_str_inner(text) + "\""));
                } else {
                    self.args_event(out, &py_json_dump(&decoded));
                }
            }
            self.buf = self.buf[end + value_end.len()..].to_string();
            self.sub = Sub::Args;
            return true;
        }
        let holds = [value_end.as_str()];
        let keep = hold_back(&self.buf, &holds);
        let cut = self.buf.len() - keep;
        if cut > 0 {
            let text = self.buf[..cut].to_string();
            self.buf = self.buf[cut..].to_string();
            self.raw_parts.push(text.clone());
            if self.text_value && self.stream_tools {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    encode_str_inner(&text),
                    self.call.clone(),
                ));
            }
        }
        false
    }

    /// Python's `_call`, the `sub == "between"` branch: the close of the block, a new call, or stray text.
    fn call_between_step(&mut self, out: &mut Vec<Event>) -> bool {
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let calls = self.t.calls.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(calls_end.as_str()) {
            self.buf = rest.to_string();
            self.state = State::Content;
            return true;
        }
        if let Some(rest) = s.strip_prefix(call.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Name;
            return true;
        }
        if !s.is_empty() && !(calls_end.starts_with(s) || call.starts_with(s)) {
            if !self.block_called {
                // not a call block: the opener is text
                out.push(Event::content(calls));
            } else {
                self.buf = s.to_string();
            }
            self.state = State::Content;
            self.sub = Sub::Between;
            return true;
        }
        false
    }

    /// Python's `_call`, the `sub == "name"` branch: the name ends at the first argument or at the call's close.
    fn call_name_step(&mut self, out: &mut Vec<Event>) -> bool {
        let key = self.t.key.clone();
        let call_end = self.t.call_end.clone();
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let mut marks: Vec<(usize, String)> = Vec::new();
        for tag in [&key, &call_end, &calls_end, &call] {
            if let Some(i) = self.buf.find(tag.as_str()) {
                marks.push((i, tag.clone()));
            }
        }
        if marks.is_empty() {
            return false;
        }
        marks.sort();
        let (end, tag) = marks.remove(0);
        if tag == calls_end {
            // the block closed before any valid call header: recover to content
            self.buf = self.buf[end + calls_end.len()..].to_string();
            self.state = State::Content;
            self.sub = Sub::Between;
            return true;
        }
        if tag == call {
            // a new call opened before this one ended: skip the broken name
            self.buf = self.buf[end + call.len()..].to_string();
            return true;
        }
        let name = self.buf[..end].trim().to_string();
        self.call = Some(ToolCall::new(name, Map::new()));
        self.args = Map::new();
        self.first = true;
        self.sub = Sub::Args;
        self.block_called = true;
        self.buf = self.buf[end..].to_string();
        if self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolStart,
                String::new(),
                self.call.clone(),
            ));
        }
        self.args_event(out, "{");
        true
    }

    /// Python's `_call`, the `sub == "args"` branch: a call's close, the next argument, or malformed text.
    fn call_args_step(&mut self, out: &mut Vec<Event>) -> bool {
        let call_end = self.t.call_end.clone();
        let key = self.t.key.clone();
        let calls_end = self.t.calls_end.clone();
        let call = self.t.call.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(call_end.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Between;
            self.end_call(out);
            return true;
        }
        if let Some(rest) = s.strip_prefix(key.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Key;
            self.key = String::new();
            return true;
        }
        if s.is_empty() || call_end.starts_with(s) || key.starts_with(s) {
            return false; // a tag is still arriving
        }
        // a malformed tag or unexpected text inside a call: close the streamed JSON (no tool_call) and recover
        self.args_event(out, "}");
        self.call = None;
        if s.starts_with(calls_end.as_str())
            || calls_end.starts_with(s)
            || s.starts_with(call.as_str())
            || call.starts_with(s)
        {
            self.buf = s.to_string();
            self.sub = Sub::Between;
            return true;
        }
        self.state = State::Content;
        self.sub = Sub::Between;
        true
    }

    /// Python's `_call`, the `sub == "key"` branch: the key's close, or a recovery.
    fn call_key_step(&mut self, out: &mut Vec<Event>) -> bool {
        let key_end = self.t.key_end.clone();
        let call_end = self.t.call_end.clone();
        let calls_end = self.t.calls_end.clone();
        let mut marks: Vec<(usize, String)> = Vec::new();
        for tag in [&key_end, &call_end, &calls_end] {
            if let Some(i) = self.buf.find(tag.as_str()) {
                marks.push((i, tag.clone()));
            }
        }
        if marks.is_empty() {
            return false;
        }
        marks.sort();
        let (end, tag) = marks.remove(0);
        if tag == key_end {
            self.key = self.buf[..end].to_string();
            self.buf = self.buf[end + key_end.len()..].to_string();
            self.sub = Sub::Open;
            return true;
        }
        self.args_event(out, "}");
        self.call = None;
        if tag == calls_end {
            self.buf = self.buf[end + calls_end.len()..].to_string();
            self.state = State::Content;
            self.sub = Sub::Between;
        } else {
            self.buf = self.buf[end + call_end.len()..].to_string();
            self.sub = Sub::Between;
        }
        true
    }

    /// Python's `_call`, the `open` branch: the value's opening follows the key.
    fn call_open_step(&mut self, out: &mut Vec<Event>) -> bool {
        let value = self.t.value.clone();
        let s = self.buf.trim_start();
        if let Some(rest) = s.strip_prefix(value.as_str()) {
            self.buf = rest.to_string();
            self.sub = Sub::Value;
            self.raw_parts = Vec::new();
            let schema = match self.call.as_ref() {
                Some(c) => {
                    let key = self.key.clone();
                    self.props
                        .get(&c.name)
                        .and_then(|props| props.get(&key))
                        .cloned()
                }
                None => None,
            };
            self.schema = schema.clone();
            let (text, null) = text_kinds(schema.as_ref());
            self.text_value = text && !null;
            if self.stream_tools {
                let prefix = if self.first { "" } else { "," };
                let encoded_key = py_json_dump(&Value::String(self.key.clone()));
                self.args_event(out, &format!("{prefix}{encoded_key}:"));
            }
            self.first = false;
            if self.text_value {
                self.args_event(out, "\"");
            }
            true
        } else if !s.is_empty() && !value.starts_with(s) {
            // a key with no value: skip it
            self.buf = s.to_string();
            self.sub = Sub::Args;
            true
        } else {
            false
        }
    }

    /// Python's `feed`: one delta of the model's text, as the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        if self.buf.is_empty() && !delta.is_empty() && !delta.contains('<') {
            if self.state == State::Call {
                if self.sub == Sub::Value {
                    self.raw_parts.push(delta.to_string());
                    if self.text_value && self.stream_tools {
                        return vec![Event::with_call(
                            EventKind::ToolArgs,
                            encode_str_inner(delta),
                            self.call.clone(),
                        )];
                    }
                    return Vec::new();
                }
                // a call block in any other sub-state: the text goes through the buffer and the call machine
            } else {
                let event = match self.state {
                    State::Content => Event::content(delta.to_string()),
                    _ => Event::reasoning(delta.to_string()),
                };
                return vec![event];
            }
        }
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Reasoning => self.reasoning_step(&mut out),
                State::Content => self.content_step(&mut out),
                State::Call => self.call_step(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation, flush what is held. A call cut off mid-way is closed without a
    /// "tool_call"; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if self.call.is_some() {
                if self.sub == Sub::Value {
                    if !self.buf.is_empty() {
                        self.raw_parts.push(self.buf.clone());
                    }
                    if self.stream_tools {
                        if self.text_value {
                            self.args_event(&mut out, &(encode_str_inner(&self.buf) + "\""));
                        } else {
                            let raw = self.raw_parts.concat();
                            let decoded = decode_param(&raw, self.schema.as_ref());
                            self.args_event(&mut out, &py_json_dump(&decoded));
                        }
                    }
                    self.raw_parts = Vec::new();
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if !self.block_called {
                let calls = self.t.calls.clone();
                let call = self.t.call.clone();
                let prefix = if self.sub == Sub::Name {
                    format!("{calls}{call}")
                } else {
                    calls
                };
                out.push(Event::content(format!("{prefix}{}", self.buf)));
            }
        } else if !self.buf.is_empty() {
            let kind = if self.state == State::Reasoning {
                EventKind::Reasoning
            } else {
                EventKind::Content
            };
            out.push(Event {
                kind,
                text: self.buf.clone(),
                call: None,
            });
        }
        self.buf.clear();
        out
    }
}

// ---------------------------------------------------------------- the dialect

/// Python's `Hy4Flash`: the Hy4-flash dialect. Implements [`Dialect`] directly (it composes nothing).
pub struct Hy4Flash {
    /// The template's tokens for the suffix it was built (or `template()`d) with.
    pub tags: Tags,
    // Leaked `&'static` views for the Dialect trait's `&'static` accessors: the tokens are suffix-dynamic, so
    // they are leaked once per construction/`template()` and handed out as `&'static` (Python's `_tokens`).
    stop_texts: &'static [&'static str],
    reasoning_close: &'static str,
    image_pad: &'static str,
    image_start: &'static str,
}

impl Hy4Flash {
    /// Python's `Hy4Flash()`: the official suffix.
    pub fn new() -> Self {
        Self::with_suffix(OFFICIAL_SUFFIX)
    }

    /// Build the dialect for one token suffix.
    pub fn with_suffix(suffix: &str) -> Self {
        let mut d = Hy4Flash {
            tags: Tags::new(suffix),
            stop_texts: &[],
            reasoning_close: "",
            image_pad: "",
            image_start: "",
        };
        d.leak_tokens();
        d
    }

    /// Python's `_tokens`: the reply's turn-end, thinking close and image tokens follow the template's own.
    fn leak_tokens(&mut self) {
        let end: &'static str = Box::leak(self.tags.end.clone().into_boxed_str());
        let think_end: &'static str = Box::leak(self.tags.think_end.clone().into_boxed_str());
        let image_pad: &'static str = Box::leak(self.tags.image_pad.clone().into_boxed_str());
        let image_start: &'static str = Box::leak(self.tags.image_start.clone().into_boxed_str());
        self.stop_texts = Box::leak(vec![end].into_boxed_slice());
        self.reasoning_close = think_end;
        self.image_pad = image_pad;
        self.image_start = image_start;
    }

    /// Python's `Hy4Flash.template`: read the suffix the template names, then the plain chat-template renderer.
    pub fn template(&mut self, source: &str) -> Result<ChatTemplate, TemplateRequestError> {
        let suffix = suffix_of(source).map_err(|message| TemplateRequestError { message })?;
        self.tags = Tags::new(&suffix);
        self.leak_tokens();
        ChatTemplate::new(source)
    }

    /// Python's `Hy4Flash.parser`: the model's own incremental parser.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Hy4Parser {
        Hy4Parser::new(&self.tags, thinking, tools, stream_tools)
    }
}

impl Dialect for Hy4Flash {
    /// Python's `Hy4Flash.parser`: the HY4 reply parser (carries the dialect's literal tags).
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Hy4Parser::new(&self.tags, thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "hy4flash"
    }

    fn in_engine_vision(&self) -> bool {
        // the encoder places its rows by the model's own grid (a newline column per line): no sidecar
        true
    }

    fn call_newlines(&self) -> usize {
        // the template writes the answer and the calls with nothing between
        0
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        self.stop_texts
    }

    fn reasoning_close(&self) -> &'static str {
        self.reasoning_close
    }

    fn image_pad(&self) -> &'static str {
        self.image_pad
    }

    fn image_start(&self) -> &'static str {
        self.image_start
    }

    fn caps(&self) -> Caps {
        // chat_template.jinja: tools and several calls per turn, an effort of no_think/high/max, a leading system
        // turn, and `preserved_thinking`.
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: true,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the template takes it: `no_think` is the thinking switch's, `max` is its own,
        // and every other level is `high`. Python's `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(Value::String(match level {
            Value::String(text) if text == "max" => "max".to_string(),
            _ => "high".to_string(),
        }))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // `enable_thinking` false is the template's `reasoning_effort: no_think`; `preserve_reasoning` (keep
        // earlier turns' thinking) is the template's `preserved_thinking`. Each renamed key is appended last.
        let mut out = kwargs.clone();
        let enable = out
            .shift_remove("enable_thinking")
            .unwrap_or(Value::Bool(true));
        if enable == Value::Bool(false) {
            out.insert(
                "reasoning_effort".to_string(),
                Value::String("no_think".to_string()),
            );
        }
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert("preserved_thinking".to_string(), value);
        }
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in `tags.all()`
        // order); a repeated tag keeps the dialect's own mark, then the whole thing sorts longest first.
        let mut tags: Vec<(String, String)> = crate::dialect::literal_tags(controls);
        for (k, token) in self.tags.all().iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.retain(|(tag, _)| tag != token);
            tags.push((token.to_string(), mark));
        }
        tags.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        tags
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Python's Hy4-flash does not override video_text: the base Dialect raises NotImplementedError.
        let _ = (times, rows);
        unimplemented!("Hy4-flash has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        format!("{}{}{}", self.tags.calls, self.tags.call, name.unwrap_or(""))
    }
}

// ---------------------------------------------------------------- tests

impl crate::output_parser::ReplyParserState for Hy4Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Hy4Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // Python's `finish()` takes no capped flag; the trait's `capped` is ignored.
        self.finish()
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
    use crate::dialect::dialect_for;
    use crate::qwen::Qwen;
    use serde_json::json;

    const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/hy4_flash_chat_template.jinja");
    const GOLDEN: &str = include_str!("../../serve/tests/fixtures/hy4_flash_golden.json");
    const PACK_SUFFIX: &str = ":6124c78e";

    /// Python's `pack_template()`: the same text with its own token suffix, and `low` accepted.
    fn pack_template() -> String {
        OFFICIAL
            .replace(OFFICIAL_SUFFIX, PACK_SUFFIX)
            .replace("['max', 'high', 'no_think']", "['max', 'high', 'low', 'no_think']")
            .replace("should be no_think/high/max", "should be no_think/low/high/max")
    }

    fn tags() -> Tags {
        Tags::new(OFFICIAL_SUFFIX)
    }

    /// Python's `tool`: a bare function object with its parameter schemas.
    fn tool(name: &str, properties: Value) -> Value {
        json!({"name": name, "parameters": {"type": "object", "properties": properties}})
    }

    /// The `WEATHER` tool: the schema kitchen sink the value tests lean on.
    fn weather() -> Value {
        tool(
            "get_weather",
            json!({
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "note": {"type": "string"},
                "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "units": {"enum": ["c", "f"]},
                "free": {}
            }),
        )
    }

    /// Python's `call`: one call element as the model writes it; a value is text.
    fn call(t: &Tags, name: &str, args: &[(&str, &str)]) -> String {
        let mut out = format!("{}{}", t.call, name);
        for (k, v) in args {
            out.push_str(&format!(
                "{}{}{}{}{}{}",
                t.key, k, t.key_end, t.value, v, t.value_end
            ));
        }
        out.push_str(&t.call_end);
        out
    }

    /// Python's `calls`: a call block holding the given call elements.
    fn calls(t: &Tags, items: &[String]) -> String {
        format!("{}{}{}", t.calls, items.concat(), t.calls_end)
    }

    /// Python's `parse`: feed `text` in the pieces the `cuts` (character indices) name, then finish; return
    /// (reasoning, content, completed calls, the streamed argument JSON per call in tool_start order).
    fn parse(
        t: &Tags,
        text: &str,
        thinking: bool,
        cuts: &[usize],
        tools: Option<&[Value]>,
    ) -> (String, String, Vec<ToolCall>, Vec<String>) {
        let mut p = Hy4Parser::new(t, thinking, tools, true);
        let chars: Vec<char> = text.chars().collect();
        let mut cut_points: Vec<usize> = cuts.to_vec();
        cut_points.push(chars.len());
        let mut events: Vec<Event> = Vec::new();
        let mut last = 0;
        for &c in &cut_points {
            let c = c.min(chars.len());
            let piece: String = if c > last {
                chars[last..c].iter().collect()
            } else {
                String::new()
            };
            events.extend(p.feed(&piece));
            last = c;
        }
        events.extend(p.finish());
        let reasoning: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Reasoning)
            .map(|e| e.text.clone())
            .collect();
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.clone())
            .collect();
        let done: Vec<ToolCall> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.clone())
            .collect();
        let mut streamed: HashMap<String, String> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for e in &events {
            match e.kind {
                EventKind::ToolStart => {
                    if let Some(c) = &e.call {
                        streamed.insert(c.id.clone(), String::new());
                        order.push(c.id.clone());
                    }
                }
                EventKind::ToolArgs => {
                    if let Some(c) = &e.call {
                        streamed
                            .entry(c.id.clone())
                            .or_default()
                            .push_str(&e.text);
                    }
                }
                _ => {}
            }
        }
        let streamed_list: Vec<String> = order
            .iter()
            .map(|id| streamed.get(id).cloned().unwrap_or_default())
            .collect();
        (reasoning, content, done, streamed_list)
    }

    /// Python's `norm`: compare parses by meaning (names + arguments + the parsed streamed JSON).
    fn norm(w: &(String, String, Vec<ToolCall>, Vec<String>)) -> (String, String, Vec<(String, Value)>, Vec<Value>) {
        (
            w.0.clone(),
            w.1.clone(),
            w.2
                .iter()
                .map(|c| (c.name.clone(), Value::Object(c.arguments.clone())))
                .collect(),
            w.3.iter().map(|s| serde_json::from_str(s).unwrap()).collect(),
        )
    }

    /// A deterministic PRNG (xorshift64) for the split-invariance test; the exact cuts need not match Python's
    /// `random.Random(7)` — the test's point is that ANY split reads the same.
    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    // ---- Parse ----

    #[test]
    fn reasoning_then_answer() {
        let t = tags();
        let (r, c, ..) = parse(&t, &format!("let me think{}The answer.", t.think_end), true, &[], None);
        assert_eq!((r.as_str(), c.as_str()), ("let me think", "The answer."));
    }

    #[test]
    fn no_thinking_starts_in_the_answer() {
        let t = tags();
        let (r, c, ..) = parse(&t, "Just the answer.", false, &[], None);
        assert_eq!((r.as_str(), c.as_str()), ("", "Just the answer."));
    }

    #[test]
    fn a_call_after_the_answer() {
        let t = tags();
        let tools = [weather()];
        let text = format!(
            "why{}Checking.{}",
            t.think_end,
            calls(&t, &[call(&t, "get_weather", &[("city", "Paris"), ("days", "2")])])
        );
        let (r, c, done, streamed) = parse(&t, &text, true, &[], Some(&tools));
        assert_eq!((r.as_str(), c.as_str()), ("why", "Checking."));
        assert_eq!(
            done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
            vec![("get_weather", json!({"city": "Paris", "days": 2}))]
        );
        assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), json!({"city": "Paris", "days": 2}));
    }

    #[test]
    fn the_thinking_may_run_straight_into_the_calls() {
        let t = tags();
        let text = format!("hmm{}", calls(&t, &[call(&t, "f", &[("a", "1")])]));
        let (r, c, done, _) = parse(&t, &text, true, &[], None);
        assert_eq!(r.as_str(), "hmm");
        assert_eq!(c.as_str(), "");
        assert_eq!(
            done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
            vec![("f", json!({"a": 1}))]
        );
    }

    #[test]
    fn parallel_calls_keep_their_order_and_ids() {
        let t = tags();
        let tools = [weather()];
        let text = calls(
            &t,
            &[
                call(&t, "get_weather", &[("city", "A")]),
                call(&t, "get_weather", &[("city", "B")]),
            ],
        );
        let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
        assert_eq!(
            done.iter().map(|x| x.arguments.get("city").unwrap().as_str().unwrap()).collect::<Vec<_>>(),
            vec!["A", "B"]
        );
        let ids: std::collections::HashSet<_> = done.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(ids.len(), 2);
        assert_eq!(
            streamed
                .iter()
                .map(|s| serde_json::from_str::<Value>(s).unwrap()["city"]
                    .as_str()
                    .unwrap()
                    .to_string())
                .collect::<Vec<_>>(),
            vec!["A", "B"]
        );
    }

    #[test]
    fn a_call_with_no_arguments() {
        let t = tags();
        let text = calls(&t, &[call(&t, "ping", &[])]);
        let (_, _, done, streamed) = parse(&t, &text, false, &[], None);
        assert_eq!(
            done.iter().map(|x| (x.name.as_str(), json!(x.arguments))).collect::<Vec<_>>(),
            vec![("ping", json!({}))]
        );
        assert_eq!(streamed, vec!["{}"]);
    }

    #[test]
    fn values_follow_the_declared_schema() {
        let t = tags();
        let tools = [weather()];
        let text = calls(
            &t,
            &[call(
                &t,
                "get_weather",
                &[
                    ("city", "42"),
                    ("days", "7"),
                    ("note", "say \"hi\"\nnow"),
                    ("opt", "null"),
                    ("units", "c"),
                    ("free", "[1, \"a\"]"),
                ],
            )],
        );
        let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
        let want = json!({"city": "42", "days": 7, "note": "say \"hi\"\nnow", "opt": null, "units": "c", "free": [1, "a"]});
        assert_eq!(json!(done[0].arguments), want);
        assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), want);
    }

    #[test]
    fn without_a_schema_a_value_is_json_when_it_parses() {
        let t = tags();
        let text = calls(
            &t,
            &[call(
                &t,
                "f",
                &[("a", "3"), ("b", "true"), ("c", "plain text"), ("d", "{\"x\": 1}")],
            )],
        );
        let (_, _, done, streamed) = parse(&t, &text, false, &[], None);
        let want = json!({"a": 3, "b": true, "c": "plain text", "d": {"x": 1}});
        assert_eq!(json!(done[0].arguments), want);
        assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), want);
    }

    #[test]
    fn unicode_and_markup_in_values() {
        let t = tags();
        let tools = [weather()];
        let text = calls(&t, &[call(&t, "get_weather", &[("city", "Zürich <b>&</b> 你好")])]);
        let (_, _, done, _) = parse(&t, &text, false, &[], Some(&tools));
        assert_eq!(done[0].arguments["city"].as_str().unwrap(), "Zürich <b>&</b> 你好");
    }

    #[test]
    fn text_that_looks_like_a_tag_stays_text() {
        let t = tags();
        let (r, c, done, _) = parse(&t, "a < b and <tool_calls> are tags", false, &[], None);
        assert_eq!(c.as_str(), "a < b and <tool_calls> are tags");
        assert!(done.is_empty());
        assert_eq!(r.as_str(), "");
    }

    #[test]
    fn a_cut_call_is_closed_without_a_tool_call() {
        let t = tags();
        let tools = [weather()];
        // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Par"
        let text = format!(
            "{}{}get_weather{}city{}{}Par",
            t.calls, t.call, t.key, t.key_end, t.value
        );
        let (_, _, done, streamed) = parse(&t, &text, false, &[], Some(&tools));
        assert!(done.is_empty());
        assert_eq!(serde_json::from_str::<Value>(&streamed[0]).unwrap(), json!({"city": "Par"}));
    }

    #[test]
    fn a_held_start_that_never_completes_is_text() {
        let t = tags();
        let (_, c, ..) = parse(&t, "answer <tool_c", false, &[], None);
        assert_eq!(c.as_str(), "answer <tool_c");
    }

    #[test]
    fn the_answer_after_the_calls() {
        let t = tags();
        let text = format!("{}done", calls(&t, &[call(&t, "ping", &[])]));
        let (_, c, done, _) = parse(&t, &text, false, &[], None);
        assert_eq!(done.len(), 1);
        assert_eq!(c.as_str(), "done");
    }

    #[test]
    fn no_split_of_the_stream_changes_what_it_means() {
        let t = tags();
        let tools = [weather()];
        let text = format!(
            "I think {}Let me check.{}{}",
            t.think_end,
            calls(
                &t,
                &[
                    call(&t, "get_weather", &[("city", "Zürich"), ("days", "2"), ("note", "\nx")]),
                    call(&t, "ping", &[]),
                ],
            ),
            "Done."
        );
        let want = norm(&parse(&t, &text, true, &[], Some(&tools)));
        let n = text.chars().count();
        let mut rng = XorShift64(7);
        for _ in 0..300 {
            let k = 1 + (rng.next() % 12) as usize;
            let mut cuts: Vec<usize> = (0..k)
                .map(|_| 1 + (rng.next() % (n as u64 - 1)) as usize)
                .collect();
            cuts.sort();
            cuts.dedup();
            assert_eq!(norm(&parse(&t, &text, true, &cuts, Some(&tools))), want, "{cuts:?}");
        }
        let all: Vec<usize> = (1..n).collect();
        assert_eq!(norm(&parse(&t, &text, true, &all, Some(&tools))), want);
    }

    #[test]
    fn a_forced_opening_reads_as_the_model_s_own() {
        let t = tags();
        let tools = [weather()];
        let d = Hy4Flash::new();
        let mut p = d.parser(false, Some(&tools), true);
        let mut ev = p.feed(&format!("{}{}", d.nothink_lead(), d.forced_opening(Some("get_weather"))));
        ev.extend(p.feed(&format!(
            "{}city{}{}Oslo{}{}{}",
            t.key,
            t.key_end,
            t.value,
            t.value_end,
            t.call_end,
            t.calls_end
        )));
        ev.extend(p.finish());
        let got: Vec<_> = ev
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .filter_map(|e| e.call.clone())
            .collect();
        assert_eq!(
            got.iter().map(|c| (c.name.as_str(), json!(c.arguments))).collect::<Vec<_>>(),
            vec![("get_weather", json!({"city": "Oslo"}))]
        );
    }

    #[test]
    fn malformed_call_block_recovers_without_stalling_or_dropping_tail() {
        let t = tags();
        let tools = [weather()];
        for (text, tail) in [
            // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + "oops prose after key"
            (
                format!(
                    "{}{}get_weather{}city{}oops prose after key",
                    t.calls, t.call, t.key, t.key_end
                ),
                "oops prose after key",
            ),
            // Python: T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Oslo" + T.value_end + "oops prose"
            (
                format!(
                    "{}{}get_weather{}city{}{}Oslo{}oops prose",
                    t.calls, t.call, t.key, t.key_end, t.value, t.value_end
                ),
                "oops prose",
            ),
            // Python: T.calls + T.call + "get_weather" + T.calls_end + "After empty calls."
            (
                format!("{}{}get_weather{}After empty calls.", t.calls, t.call, t.calls_end),
                "After empty calls.",
            ),
            // Python: T.calls + T.call + "get_weather" + T.key + "unclosed" + T.calls_end + "After unclosed key."
            (
                format!(
                    "{}{}get_weather{}unclosed{}After unclosed key.",
                    t.calls, t.call, t.key, t.calls_end
                ),
                "After unclosed key.",
            ),
        ] {
            let n = text.chars().count();
            let mut cut_sets: Vec<Vec<usize>> = vec![vec![], vec![3, 17, 40]];
            cut_sets.push((1..n).collect());
            for cuts in &cut_sets {
                let cuts: Vec<usize> = cuts.iter().copied().filter(|c| *c < n).collect();
                let (_, content, done, _) = parse(&t, &text, false, &cuts, Some(&tools));
                assert!(done.is_empty(), "{text:?} {cuts:?}");
                assert!(content.ends_with(tail), "{text:?} {cuts:?} {content:?}");
            }
        }
        // prose <tool_calls:...> followed by a real call block in one chunk and split
        let mixed = format!("Use {} to call tools.{}", t.calls, calls(&t, &[call(&t, "ping", &[])]));
        let n = mixed.chars().count();
        for cuts in [vec![], vec![10, 35], (1..n).collect()] {
            let cuts: Vec<usize> = cuts.iter().copied().filter(|c| *c < n).collect();
            let (_, content, done, _) = parse(&t, &mixed, false, &cuts, None);
            assert_eq!(content.as_str(), &format!("Use {} to call tools.", t.calls), "{cuts:?}");
            assert_eq!(
                done.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
                vec!["ping"],
                "{cuts:?}"
            );
        }
        // a second non-call <tool_calls:...> at EOF after an earlier call block is not dropped
        let trailing = format!("{} see {}partial", calls(&t, &[call(&t, "ping", &[])]), t.calls);
        let (_, content, done, _) = parse(&t, &trailing, false, &[], None);
        assert_eq!(
            done.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["ping"]
        );
        assert_eq!(content.as_str(), &format!(" see {}partial", t.calls));
    }

    #[test]
    fn stream_tools_false_drops_cut_call() {
        let t = tags();
        let tools = [weather()];
        let mut p = Hy4Parser::new(&t, false, Some(&tools), false);
        // Python: p.feed(T.calls + T.call + "get_weather" + T.key + "city" + T.key_end + T.value + "Par") + p.finish()
        let text = format!(
            "{}{}get_weather{}city{}{}Par",
            t.calls, t.call, t.key, t.key_end, t.value
        );
        let mut evs = p.feed(&text);
        evs.extend(p.finish());
        assert!(evs
            .iter()
            .all(|e| !matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall)));
    }

    // ---- Tokens ----

    #[test]
    fn the_stop_and_the_close_follow_the_template() {
        for suffix in [OFFICIAL_SUFFIX, PACK_SUFFIX] {
            let mut d = Hy4Flash::new();
            d.template(&OFFICIAL.replace(OFFICIAL_SUFFIX, suffix)).unwrap();
            assert_eq!(d.tags.suffix, suffix);
            let end = format!("<｜hy_end{suffix}｜>");
            assert_eq!(d.stop_texts().len(), 1);
            assert_eq!(d.stop_texts()[0], end.as_str());
            assert_eq!(d.reasoning_close(), format!("</think{suffix}>").as_str());
            assert_eq!(d.image_pad(), format!("<｜hy_image▁pad{suffix}｜>").as_str());
            assert_eq!(d.image_start(), format!("<｜hy_image▁start{suffix}｜>").as_str());
            assert_eq!(
                d.forced_opening(Some("f")),
                format!("<tool_calls{suffix}><tool_call{suffix}>f")
            );
            assert_eq!(
                d.forced_opening(None),
                format!("<tool_calls{suffix}><tool_call{suffix}>")
            );
        }
    }

    #[test]
    fn the_images_are_encoded_in_the_engine() {
        let d = Hy4Flash::new();
        assert!(d.in_engine_vision());
        assert_eq!(d.video_pad(), "");
        assert!(!d.image_start().is_empty() && !d.image_pad().is_empty());
    }

    #[test]
    fn the_caps_are_what_the_template_has() {
        for needle in ["tool_calls", "reasoning_effort", "preserved_thinking", "'system'"] {
            assert!(OFFICIAL.contains(needle), "{needle}");
        }
        let d = Hy4Flash::new();
        let caps = d.caps();
        assert!(caps.supports_tool_calls
            && caps.supports_parallel_tool_calls
            && caps.supports_reasoning_effort
            && caps.supports_system_role
            && caps.supports_preserve_reasoning);
    }

    // ---- Registry ----

    #[test]
    fn both_architecture_names_reach_the_dialect() {
        for arch in ["hy4flash", "hy_v4_flash"] {
            let d = dialect_for(Some(arch), None, None).unwrap();
            assert_eq!(d.name(), "hy4flash");
        }
        // `Box<dyn Dialect>` is not Debug, so take the error side without `unwrap_err`
        let err = dialect_for(Some("hy5"), None, None).err().expect("hy5 is refused");
        assert!(err.contains("no dialect"), "{err}");
    }

    #[test]
    fn the_server_marks_no_newlines_between_thinking_and_a_call() {
        let d = Hy4Flash::new();
        assert_eq!(d.call_newlines(), 0);
        assert_eq!(Qwen::new().call_newlines(), 2);
    }

    #[test]
    fn a_template_without_the_suffix_is_refused() {
        let mut d = Hy4Flash::new();
        // `ChatTemplate` is not Debug, so take the error side without `unwrap_err`
        let err = d.template("{{ messages }}").err().expect("no suffix is refused");
        assert!(err.message.contains("no HYTK token suffix"), "{}", err.message);
        assert_eq!(suffix_of(&pack_template()).unwrap(), PACK_SUFFIX);
    }

    #[test]
    fn the_corpus_covers_the_template() {
        let golden: Value = serde_json::from_str(GOLDEN).unwrap();
        let names: Vec<&str> = golden["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["name"].as_str().unwrap())
            .collect();
        for need in [
            "tools",
            "tool_round_trip",
            "image",
            "history_preserved",
            "no_think",
            "max",
            "low",
            "late_system",
        ] {
            assert!(names.contains(&need), "{need}");
        }
    }

    // ---- Reference: the golden corpus renders under the server's Jinja settings ----

    fn golden_cases() -> Vec<Value> {
        let golden: Value = serde_json::from_str(GOLDEN).unwrap();
        golden["cases"].as_array().unwrap().clone()
    }

    /// Render every corpus case against `template` and diff it against the golden `key` column.
    fn check(template: &ChatTemplate, key: &str) {
        for case in golden_cases() {
            let name = case["name"].as_str().unwrap();
            let want = &case[key];
            let messages = &case["messages"];
            let tools = if case["tools"].is_array() {
                Some(&case["tools"])
            } else {
                None
            };
            let mut kwargs = case["kwargs"].as_object().cloned().unwrap_or_default();
            let agp = kwargs
                .shift_remove("add_generation_prompt")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let result = template.render(messages, tools, agp, &kwargs);
            if want.is_object() {
                let err = result.unwrap_err();
                assert!(
                    err.message.contains("reasoning_effort error"),
                    "{name}: {}",
                    err.message
                );
            } else {
                let got = result.unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(got, want.as_str().unwrap(), "{name}");
            }
        }
    }

    #[test]
    fn the_official_template_renders_every_case() {
        let mut d = Hy4Flash::new();
        let template = d.template(OFFICIAL).unwrap();
        assert_eq!(d.tags.suffix, OFFICIAL_SUFFIX);
        check(&template, "official");
    }

    #[test]
    fn the_template_a_quantized_release_carries_renders_every_case() {
        let pack = pack_template();
        let mut d = Hy4Flash::new();
        let template = d.template(&pack).unwrap();
        assert_eq!(d.tags.suffix, PACK_SUFFIX);
        check(&template, "pack");
    }
}