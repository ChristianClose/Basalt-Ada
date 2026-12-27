//! The Gemma 4 dialect: `serve/models/gemma4.py` ported.
//!
//! A reply is optional reasoning (`<|channel>thought\n...<channel|>`), then the answer, then any number of calls
//! `<|tool_call>call:NAME{key:value,...}<tool_call|>`. A string value is wrapped in `<|"|>`, a number, `true`,
//! `false` and `null` are bare, and `[...]` and `{...}` nest by the same rules. The incremental
//! [`Gemma4Parser`] holds text back while it may still be the start of a marker, streams a call's arguments as JSON
//! (a string value as it arrives, any other value once it is whole), and drops a call that stops making sense up to
//! its end. [`Gemma4Renderer`] is the model's Jinja chat template with the tool-result/call id matching, the OpenAI
//! tool wrapper and the image block the server needs.
//!
//! Python→Rust correspondence:
//! - Python's `json.JSONDecoder().raw_decode` in `_json_str` is reproduced by scanning for the string's end (escape
//!   aware) and handing the whole quoted span to `serde_json`; the None (incomplete) / Err (invalid) classification
//!   matches CPython's error positions on the tested inputs (`"\u12"` raises, `"\u12` waits).
//! - `json.dumps(..., ensure_ascii=False)` is `serde_json::to_string` / [`compact_json`]; the compact-separator dump
//!   mirrors `json.dumps(..., separators=(",", ":"))`.
//! - Python's `str.isspace` / `str.strip` whitespace is `char::is_whitespace` / `str::trim`.

#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::qwen4::{is_truthy, py_repr};
use crate::tool_calls::{hold_back, Event, EventKind, ToolCall};
use indexmap::IndexMap;
use regex::Regex;
use serde_json::{Map, Value};
use std::sync::LazyLock;

// ─── the dialect's tokens (mirrors of the Python module's constants) ─────────────────────────

pub const BOS: &str = "<bos>";
pub const CHANNEL: &str = "<|channel>";
pub const THOUGHT: &str = "<|channel>thought";
/// What opens the model's thinking.
pub const HEAD: &str = "<|channel>thought\n";
pub const CLOSE: &str = "<channel|>";
pub const CALL: &str = "<|tool_call>";
pub const CALL_END: &str = "<tool_call|>";
/// Wraps a string value.
pub const QUOTE: &str = "<|\"|>";
pub const END_TURN: &str = "<turn|>";
pub const EOS: &str = "<eos>";
pub const RESPONSE: &str = "<|tool_response>";
pub const IMAGE: &str = "<|image>";
pub const IMAGE_PAD: &str = "<|image|>";
pub const IMAGE_END: &str = "<image|>";
/// The dialect's own tokens, each marked from [`MARK0`] in this order while a message is rendered.
pub const OWN_TOKENS: &[&str] = &[
    BOS,
    EOS,
    "<pad>",
    "<|turn>",
    END_TURN,
    "<|think|>",
    CHANNEL,
    CLOSE,
    "<|tool>",
    "<tool|>",
    CALL,
    CALL_END,
    RESPONSE,
    "<tool_response|>",
    QUOTE,
    IMAGE,
    IMAGE_PAD,
    IMAGE_END,
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|video|>",
];
/// The marks of the dialect's own tokens while a message is rendered.
pub const MARK0: u32 = 0xF2500;

/// Python's `_NUMBER` — a bare number (the whole value must match).
fn number_re() -> &'static Regex {
    static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?").unwrap());
    &NUMBER
}

fn is_number(raw: &str) -> bool {
    number_re().find(raw).is_some_and(|m| m.as_str() == raw)
}

/// Python's `_encode_json_str` (`json.encoder.encode_basestring`, i.e. `json.dumps(text, ensure_ascii=False)`).
fn encode_json_str(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""))
}

/// The escaped interior of [`encode_json_str`] — its text between the surrounding quotes.
fn escaped_inner(text: &str) -> String {
    let encoded = encode_json_str(text);
    encoded[1..encoded.len() - 1].to_string()
}

/// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`: compact JSON, non-ASCII passed through.
fn compact_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => encode_json_str(s),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(compact_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, v)| format!("{}:{}", encode_json_str(k), compact_json(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Python's `_colon`: the index of the `:` ending the bare key at `s[i:]`, or `None` while it may still arrive; a
/// key holds none of the structure characters, so one before the colon is an error.
fn colon_fn(s: &str, i: usize) -> Result<Option<usize>, String> {
    let bytes = s.as_bytes();
    let mut j = i;
    while j < bytes.len() {
        match bytes[j] {
            b':' => return Ok(Some(j)),
            b',' | b'{' | b'}' | b'[' | b']' => {
                return Err("an object key is not followed by :".to_string())
            }
            _ => j += 1,
        }
    }
    Ok(None)
}

/// Python's `_skip_ws`.
fn skip_ws(s: &str, mut i: usize) -> usize {
    loop {
        match s[i..].chars().next() {
            Some(c) if c.is_whitespace() => i += c.len_utf8(),
            _ => return i,
        }
    }
}

/// Python's `_json_str`: parse the JSON double-quoted string at `s[i]`, returning `(value, end)` or `None` while it
/// is incomplete; text that cannot be a string is an error.
fn json_str(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let bytes = s.as_bytes();
    debug_assert!(i < bytes.len() && bytes[i] == b'"');
    let mut j = i + 1;
    loop {
        if j >= bytes.len() {
            return Ok(None); // unterminated
        }
        match bytes[j] {
            b'"' => {
                let text = &s[i..=j];
                return match serde_json::from_str::<Value>(text) {
                    Ok(v) => Ok(Some((v, j + 1))),
                    Err(e) => Err(format!("invalid JSON string: {e}")),
                };
            }
            b'\\' => {
                if j + 1 >= bytes.len() {
                    return Ok(None); // an escape with no character after the backslash yet
                }
                match bytes[j + 1] {
                    b'u' => {
                        // Four hex digits must follow; fewer before the end waits, a non-hex is invalid.
                        let mut k = j + 2;
                        while k < j + 6 {
                            if k >= bytes.len() {
                                return Ok(None);
                            }
                            if !bytes[k].is_ascii_hexdigit() {
                                return Err("invalid JSON string: Invalid \\uXXXX escape".to_string());
                            }
                            k += 1;
                        }
                        j += 6;
                    }
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => j += 2,
                    _ => {
                        return Err(format!(
                            "invalid JSON string: invalid escape \\{}",
                            bytes[j + 1] as char
                        ));
                    }
                }
            }
            _ => j += 1,
        }
    }
}

/// Python's `_value`: the `(value, end)` of the value written at `s[i:]`, or `None` while the text may still grow
/// into one. A bare value ends before the `,`, `}` or `]` that follows it. Text that cannot be a value is an error.
fn value(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let i = skip_ws(s, i);
    if i >= s.len() {
        return Ok(None);
    }
    if s[i..].starts_with(QUOTE) {
        let search_from = i + QUOTE.len();
        return match s[search_from..].find(QUOTE) {
            None => Ok(None),
            Some(rel) => {
                let j = search_from + rel;
                Ok(Some((
                    Value::String(s[i + QUOTE.len()..j].to_string()),
                    j + QUOTE.len(),
                )))
            }
        };
    }
    let c = s[i..].chars().next().unwrap();
    if c == '"' {
        return json_str(s, i);
    }
    if c == '[' {
        return array(s, i);
    }
    if c == '{' {
        return object(s, i);
    }
    bare(s, i)
}

/// The `[...]` branch of [`value`].
fn array(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut pos = i + 1;
    let mut items: Vec<Value> = Vec::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ']' {
            return Ok(Some((Value::Array(items), pos + 1)));
        }
        let r = match value(s, pos)? {
            None => return Ok(None),
            Some(r) => r,
        };
        items.push(r.0);
        pos = skip_ws(s, r.1);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ',' {
            pos += 1;
        } else if c != ']' {
            return Err("an array item is followed by neither , nor ]".to_string());
        }
    }
}

/// The `{...}` branch of [`value`].
fn object(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut pos = i + 1;
    let mut obj = Map::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == '}' {
            return Ok(Some((Value::Object(obj), pos + 1)));
        }
        let key: String;
        if s[pos..].starts_with(QUOTE) {
            let search_from = pos + QUOTE.len();
            let j = match s[search_from..].find(QUOTE) {
                None => return Ok(None),
                Some(rel) => search_from + rel,
            };
            key = s[pos + QUOTE.len()..j].to_string();
            pos = j + QUOTE.len();
        } else if c == '"' {
            let r = match json_str(s, pos)? {
                None => return Ok(None),
                Some(r) => r,
            };
            key = match &r.0 {
                Value::String(st) => st.clone(),
                other => crate::qwen4::py_json_dump(other),
            };
            pos = r.1;
        } else {
            let j = match colon_fn(s, pos)? {
                None => return Ok(None),
                Some(j) => j,
            };
            key = s[pos..j].trim().to_string();
            pos = j;
        }
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c != ':' {
            return Err("an object key is not followed by :".to_string());
        }
        let r = match value(s, pos + 1)? {
            None => return Ok(None),
            Some(r) => r,
        };
        obj.insert(key, r.0);
        pos = skip_ws(s, r.1);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ',' {
            pos += 1;
        } else if c != '}' {
            return Err("an object value is followed by neither , nor }".to_string());
        }
    }
}

/// The bare-value branch of [`value`]: a number, `true`, `false` or `null`.
fn bare(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut ends: Vec<usize> = Vec::new();
    for c in [',', '}', ']'] {
        if let Some(rel) = s[i..].find(c) {
            ends.push(i + rel);
        }
    }
    if ends.is_empty() {
        return Ok(None);
    }
    let end = *ends.iter().min().unwrap();
    let raw = s[i..end].trim();
    match raw {
        "true" => return Ok(Some((Value::Bool(true), end))),
        "false" => return Ok(Some((Value::Bool(false), end))),
        "null" => return Ok(Some((Value::Null, end))),
        _ => {}
    }
    if is_number(raw) {
        let value = if raw.contains(['.', 'e', 'E']) {
            let f: f64 = raw
                .parse()
                .map_err(|_| format!("{} is no value", py_repr(&Value::String(raw.to_string()))))?;
            match serde_json::Number::from_f64(f) {
                Some(n) => Value::Number(n),
                None => {
                    return Err(format!(
                        "{} is no value",
                        py_repr(&Value::String(raw.to_string()))
                    ))
                }
            }
        } else {
            let n: i64 = raw
                .parse()
                .map_err(|_| format!("{} is no value", py_repr(&Value::String(raw.to_string()))))?;
            Value::Number(n.into())
        };
        return Ok(Some((value, end)));
    }
    Err(format!("{} is no value", py_repr(&Value::String(raw.to_string()))))
}

// ─── the incremental parser ──────────────────────────────────────────────────────────────────

/// The parser's place in a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Before an optional thought channel.
    Between,
    Reasoning,
    Content,
    Call,
}

/// The parser's place inside a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    Name,
    Key,
    Value,
    String,
    After,
    Tail,
    Skip,
}

/// Python's `_thought_opening`: the consumed length and next state, or `None` to wait for an incomplete marker. The
/// state is `None` for the empty string (the caller keeps its current state).
fn thought_opening(text: &str) -> Option<(usize, Option<State>)> {
    if text.starts_with(HEAD) {
        return Some((HEAD.len(), Some(State::Reasoning)));
    }
    if HEAD.starts_with(text) {
        return None;
    }
    if text.starts_with(THOUGHT) {
        let following = &text[THOUGHT.len()..];
        for (marker, is_call) in [(CLOSE, false), (CALL, true), (CALL_END, false)] {
            if following.starts_with(marker) {
                // Keep an opening call for the usual content parser to handle.
                let len = THOUGHT.len() + if is_call { 0 } else { marker.len() };
                return Some((len, Some(State::Content)));
            }
            if marker.starts_with(following) {
                return None;
            }
        }
    }
    Some((0, None))
}

/// The incremental parser of the model's text. See the module doc.
pub struct Gemma4Parser {
    state: State,
    buf: String,
    stream_tools: bool,
    /// No tools offered (none in the request, or tool_choice "none"): no calls.
    calls: bool,
    /// The thinking's own opening may still arrive.
    fresh: bool,
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    /// No argument written yet.
    first: bool,
    key: String,
    str_chunks: Vec<String>,
}

impl Gemma4Parser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool, reply_opens_think: bool) -> Self {
        let calls = tools.map_or(false, |t| !t.is_empty());
        let mut state = if thinking { State::Reasoning } else { State::Content };
        if thinking && reply_opens_think {
            state = State::Between;
        }
        let fresh = state == State::Reasoning;
        Self {
            state,
            buf: String::new(),
            stream_tools,
            calls,
            fresh,
            sub: Sub::Name,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            str_chunks: Vec::new(),
        }
    }

    /// Feed the next slice of the reply; the events it completes.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Between => self.between(),
                State::Reasoning => self.reasoning(&mut out),
                State::Content => self.content(&mut out),
                State::Call => self.call(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way is closed into valid JSON without a `tool_call`
    /// (a string value keeps the text it has; a key or a nested value not yet whole is left out); text that was only
    /// the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if self.call.is_some() {
                if self.sub == Sub::String {
                    if !self.buf.is_empty() {
                        self.str_chunks.push(self.buf.clone());
                    }
                    self.args
                        .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
                    self.str_chunks.clear();
                    self.args_event(&mut out, &format!("{}\"", escaped_inner(&self.buf)));
                }
                self.args_event(&mut out, "}");
                self.call = None;
            } else if self.sub == Sub::Name && !self.buf.trim().is_empty() {
                out.push(Event::content(format!("{CALL}{}", self.buf)));
            }
        } else if !self.buf.is_empty() {
            let text = self.buf.clone();
            out.push(if self.state == State::Reasoning {
                Event::reasoning(text)
            } else {
                Event::content(text)
            });
        }
        self.buf = String::new();
        out
    }

    // ─── helpers ──────────────────────────────────────────────────────────────────────────────

    /// Python's `_args`: stream one argument piece (only with `stream_tools`).
    fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolArgs,
                piece.to_string(),
                self.call.clone(),
            ));
        }
    }

    /// Python's `_put`: write the pending key and `value` into the arguments.
    fn put(&mut self, out: &mut Vec<Event>, value: Value) {
        self.args.insert(self.key.clone(), value.clone());
        let piece = format!(
            "{}{}:{}",
            if self.first { "" } else { "," },
            encode_json_str(&self.key),
            compact_json(&value),
        );
        self.args_event(out, &piece);
        self.first = false;
    }

    /// Python's `_close`: the call's arguments closed into valid JSON; no `tool_call` follows.
    fn close(&mut self, out: &mut Vec<Event>) {
        if self.sub == Sub::String {
            self.args
                .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
            self.str_chunks.clear();
        }
        if self.call.is_some() {
            self.args_event(out, "}");
            self.call = None;
        }
        self.sub = Sub::Skip;
    }

    /// Python's `_begin`.
    fn begin(&mut self, out: &mut Vec<Event>, name: &str) {
        self.call = Some(ToolCall::new(name.to_string(), Map::new()));
        self.args = Map::new();
        self.first = true;
        self.str_chunks.clear();
        if self.stream_tools {
            out.push(Event::with_call(
                EventKind::ToolStart,
                String::new(),
                self.call.clone(),
            ));
        }
        self.args_event(out, "{");
    }

    /// Python's `_end`.
    fn end_call(&mut self, out: &mut Vec<Event>) {
        self.args_event(out, "}");
        if let Some(call) = &self.call {
            let done = ToolCall {
                name: call.name.clone(),
                arguments: self.args.clone(),
                id: call.id.clone(),
            };
            out.push(Event::with_call(
                EventKind::ToolCall,
                String::new(),
                Some(done),
            ));
        }
        self.call = None;
        self.sub = Sub::Tail;
    }

    // ─── text outside a call ──────────────────────────────────────────────────────────────────

    /// Python's `_between`.
    fn between(&mut self) -> bool {
        let opening = match thought_opening(&self.buf) {
            None => return false,
            Some(o) => o,
        };
        let (length, state) = opening;
        self.buf = self.buf[length..].to_string();
        self.state = state.unwrap_or(State::Content);
        true
    }

    /// Python's `_reasoning`.
    fn reasoning(&mut self, out: &mut Vec<Event>) -> bool {
        if self.fresh {
            let opening = match thought_opening(&self.buf) {
                None => return false,
                Some(o) => o,
            };
            let (length, state) = opening;
            self.buf = self.buf[length..].to_string();
            self.fresh = false;
            if state == Some(State::Content) {
                self.state = State::Content;
                return true;
            }
        }
        if let Some(end) = self.buf.find(CLOSE) {
            if end > 0 {
                out.push(Event::reasoning(self.buf[..end].to_string()));
            }
            self.buf = self.buf[end + CLOSE.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &[CLOSE]);
        if self.buf.len() > keep {
            let cut = self.buf.len() - keep;
            out.push(Event::reasoning(self.buf[..cut].to_string()));
            self.buf = self.buf[cut..].to_string();
        }
        false
    }

    /// Python's `_content`.
    fn content(&mut self, out: &mut Vec<Event>) -> bool {
        let tags: &[&str] = if self.calls { &[CHANNEL, CALL] } else { &[CHANNEL] };
        let mut found: Vec<(usize, &'static str)> = Vec::new();
        for t in tags {
            if let Some(i) = self.buf.find(t) {
                found.push((i, t));
            }
        }
        if found.is_empty() {
            let keep = hold_back(&self.buf, tags);
            if self.buf.len() > keep {
                let cut = self.buf.len() - keep;
                out.push(Event::content(self.buf[..cut].to_string()));
                self.buf = self.buf[cut..].to_string();
            }
            return false;
        }
        let (at, tag) = *found
            .iter()
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)))
            .unwrap();
        if at > 0 {
            out.push(Event::content(self.buf[..at].to_string()));
        }
        let rest = self.buf[at..].to_string();
        if tag == CALL {
            self.buf = rest[CALL.len()..].to_string();
            self.state = State::Call;
            self.sub = Sub::Name;
            return true;
        }
        let opening = match thought_opening(&rest) {
            None => {
                self.buf = rest;
                return false;
            }
            Some(o) => o,
        };
        let (length, state) = opening;
        if length > 0 {
            self.buf = rest[length..].to_string();
            self.state = state.unwrap_or(State::Content);
            self.fresh = false;
            return true;
        }
        // A channel of another name is text.
        out.push(Event::content(CHANNEL.to_string()));
        self.buf = rest[CHANNEL.len()..].to_string();
        true
    }

    // ─── inside a call ────────────────────────────────────────────────────────────────────────

    /// Python's `_call`: advance inside a call; true when more may follow in the buffer.
    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        match self.sub {
            Sub::Name => self.call_name(out),
            Sub::Key => self.call_key(out),
            Sub::Value => self.call_value(out),
            Sub::String => self.call_string(out),
            Sub::After => self.call_after(out),
            Sub::Tail => self.call_tail(),
            Sub::Skip => self.call_skip(),
        }
    }

    fn call_name(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.buf.starts_with("call:") {
            if "call:".starts_with(&self.buf) {
                return false;
            }
            out.push(Event::content(CALL.to_string())); // not a call: text
            self.state = State::Content;
            return true;
        }
        let mut ends: Vec<usize> = Vec::new();
        if let Some(i) = self.buf.find('{') {
            ends.push(i);
        }
        if let Some(i) = self.buf.find(CALL_END) {
            ends.push(i);
        }
        if ends.is_empty() {
            return false;
        }
        let at = *ends.iter().min().unwrap();
        let name = self.buf["call:".len()..at].trim().to_string();
        if name.is_empty() {
            self.buf = self.buf[at..].to_string();
            self.sub = Sub::Skip;
            return true;
        }
        self.begin(out, &name);
        if self.buf[at..].starts_with('{') {
            self.buf = self.buf[at + 1..].to_string();
            self.sub = Sub::Key;
        } else {
            // No braces: a call with no arguments.
            self.buf = self.buf[at..].to_string();
            self.end_call(out);
        }
        true
    }

    fn call_key(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with('}') {
            self.buf = self.buf[1..].to_string();
            self.end_call(out);
            return true;
        }
        let key: String;
        let colon: usize;
        if self.buf.starts_with(QUOTE) {
            let search_from = QUOTE.len();
            let j = match self.buf[search_from..].find(QUOTE) {
                None => return false,
                Some(rel) => search_from + rel,
            };
            colon = j + QUOTE.len();
            if colon >= self.buf.len() {
                return false;
            }
            key = self.buf[QUOTE.len()..j].to_string();
        } else if QUOTE.starts_with(&self.buf) {
            return false;
        } else {
            match colon_fn(&self.buf, 0) {
                Err(_) => {
                    self.close(out);
                    return true;
                }
                Ok(None) => return false,
                Ok(Some(c)) => {
                    colon = c;
                    key = self.buf[..c].to_string();
                }
            }
        }
        if !self.buf[colon..].starts_with(':') {
            self.close(out);
            return true;
        }
        self.key = key;
        self.buf = self.buf[colon + 1..].to_string();
        self.sub = Sub::Value;
        true
    }

    fn call_value(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.starts_with(QUOTE) {
            let piece = format!(
                "{}{}:{}",
                if self.first { "" } else { "," },
                encode_json_str(&self.key),
                '"',
            );
            self.args_event(out, &piece);
            self.first = false;
            self.buf = self.buf[QUOTE.len()..].to_string();
            self.sub = Sub::String;
            self.str_chunks.clear();
            return true;
        }
        if QUOTE.starts_with(&self.buf) {
            return false;
        }
        match value(&self.buf, 0) {
            Err(_) => {
                self.close(out);
                true
            }
            Ok(None) => false,
            Ok(Some(r)) => {
                self.put(out, r.0);
                self.buf = self.buf[r.1..].to_string();
                self.sub = Sub::After;
                true
            }
        }
    }

    fn call_string(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(QUOTE);
        let keep = if end.is_some() {
            0
        } else {
            hold_back(&self.buf, &[QUOTE])
        };
        let text: String = match end {
            Some(e) => self.buf[..e].to_string(),
            None => self.buf[..self.buf.len() - keep].to_string(),
        };
        if !text.is_empty() {
            self.str_chunks.push(text.clone());
        }
        if self.stream_tools {
            if !text.is_empty() {
                let mut piece = escaped_inner(&text);
                if end.is_some() {
                    piece.push('"');
                }
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    piece,
                    self.call.clone(),
                ));
            } else if end.is_some() {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    "\"".to_string(),
                    self.call.clone(),
                ));
            }
        }
        if end.is_none() {
            self.buf = self.buf[self.buf.len() - keep..].to_string();
            return false;
        }
        let e = end.unwrap();
        self.args
            .insert(self.key.clone(), Value::String(self.str_chunks.concat()));
        self.str_chunks.clear();
        self.buf = self.buf[e + QUOTE.len()..].to_string();
        self.sub = Sub::After;
        true
    }

    fn call_after(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let first_char = self.buf.chars().next().unwrap();
        if first_char == ',' {
            self.buf = self.buf[1..].to_string();
            self.sub = Sub::Key;
        } else if first_char == '}' {
            self.buf = self.buf[1..].to_string();
            self.end_call(out);
        } else {
            self.close(out);
        }
        true
    }

    /// Python's `_call` tail: the call's own end follows its closing brace.
    fn call_tail(&mut self) -> bool {
        if self.buf.starts_with(CALL_END) {
            self.buf = self.buf[CALL_END.len()..].to_string();
        } else if CALL_END.starts_with(&self.buf) {
            return false;
        }
        self.state = State::Content;
        true
    }

    /// Python's `_call` skip: the rest of a call that made no sense.
    fn call_skip(&mut self) -> bool {
        if let Some(end) = self.buf.find(CALL_END) {
            self.buf = self.buf[end + CALL_END.len()..].to_string();
            self.state = State::Content;
            return true;
        }
        let keep = hold_back(&self.buf, &[CALL_END]);
        self.buf = self.buf[self.buf.len() - keep..].to_string();
        false
    }
}

// ─── the renderer ─────────────────────────────────────────────────────────────────────────────

/// The model's template, with three things done for it (Python's `_Renderer`). Each tool result is tied to its call:
/// the template names a result after the call whose id it carries, and the server drops the ids after ordering a
/// turn's results by their calls, so the n-th result of a run gets the id of the turn's n-th call (a call with no id
/// gets one made up). The server hands the template each tool as its bare function object; this template reads the
/// OpenAI wrapper around it. Every image the template writes as `<|image|>` becomes the block the model reads.
pub struct Gemma4Renderer {
    inner: ChatTemplate,
    #[allow(dead_code)]
    source: String,
}

impl Gemma4Renderer {
    pub fn new(source: &str) -> Result<Self, TemplateRequestError> {
        Ok(Self {
            inner: ChatTemplate::new(source)?,
            source: source.to_string(),
        })
    }

    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let messages = messages.as_array().ok_or_else(|| TemplateRequestError {
            message: "messages must be a list".to_string(),
        })?;
        let mut out: Vec<Value> = Vec::new();
        let mut calls: Vec<Value> = Vec::new();
        let mut n = 0usize;
        for m in messages {
            let role = m.get("role").and_then(Value::as_str);
            if role == Some("tool") {
                let has_id = m.get("tool_call_id").is_some_and(is_truthy);
                if !has_id && n < calls.len() {
                    let mut m2 = m.as_object().cloned().unwrap_or_default();
                    let id = calls[n].get("id").cloned().unwrap_or(Value::Null);
                    m2.insert("tool_call_id".to_string(), id);
                    out.push(Value::Object(m2));
                } else {
                    out.push(m.clone());
                }
                n += 1;
            } else if role == Some("assistant") && m.get("tool_calls").is_some_and(is_truthy) {
                let tool_calls = m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                calls = tool_calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| {
                        let mut c2 = c.as_object().cloned().unwrap_or_default();
                        let existing = c.get("id").cloned().unwrap_or(Value::Null);
                        let id = if is_truthy(&existing) {
                            existing
                        } else {
                            Value::String(format!("call_{k}"))
                        };
                        c2.insert("id".to_string(), id);
                        Value::Object(c2)
                    })
                    .collect();
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                m2.insert("tool_calls".to_string(), Value::Array(calls.clone()));
                n = 0;
                out.push(Value::Object(m2));
            } else {
                calls.clear();
                n = 0;
                out.push(m.clone());
            }
        }
        let wrapped: Option<Value> = match tools {
            Some(t) if t.as_array().is_some_and(|a| !a.is_empty()) => {
                let arr: Vec<Value> = t
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|tool| serde_json::json!({"type": "function", "function": tool}))
                    .collect();
                Some(Value::Array(arr))
            }
            other => other.cloned(),
        };
        let text = self
            .inner
            .render(&Value::Array(out), wrapped.as_ref(), add_generation_prompt, kwargs)?;
        Ok(text.replace(IMAGE_PAD, &format!("{IMAGE}{IMAGE_PAD}{IMAGE_END}")))
    }
}

// ─── the dialect ──────────────────────────────────────────────────────────────────────────────

/// The Gemma 4 dialect.
#[derive(Default)]
pub struct Gemma4;

impl Gemma4 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Gemma4.template`: the model's Jinja chat template, with the renderer's three adjustments.
    pub fn template(&self, source: &str) -> Result<Gemma4Renderer, TemplateRequestError> {
        Gemma4Renderer::new(source)
    }

    /// Python's `Gemma4.parser`.
    pub fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Gemma4Parser {
        Gemma4Parser::new(thinking, tools, stream_tools, false)
    }

    /// Python's `Gemma4.parser_for_prompt`: with a JSON grammar and thinking on, the model may open a thought channel
    /// or answer directly, so the reply opens thinking unless the prompt is already prefilled with the thought
    /// channel's opening.
    pub fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Gemma4Parser {
        let wants_json = thinking
            && grammar
                .and_then(|g| g.get("kind"))
                .and_then(Value::as_str)
                .is_some_and(|k| k == "json_schema" || k == "json_object");
        if wants_json {
            let prefilled = prompt.text.ends_with(HEAD);
            Gemma4Parser::new(thinking, tools, stream_tools, !prefilled)
        } else {
            self.parser(thinking, tools, stream_tools)
        }
    }
}

impl Dialect for Gemma4 {
    /// Python's `Gemma4.parser`: the Gemma 4 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Gemma4Parser::new(thinking, tools, stream_tools, false))
    }

    /// Python's `Gemma4.parser_for_prompt`: with a JSON grammar and thinking on, the reply may have already
    /// opened its thought channel (the template wrote HEAD after a tool result), so a JSON-looking first token
    /// stays reasoning until CLOSE.
    fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Box<dyn crate::output_parser::Parser> {
        let wants_json = thinking
            && grammar
                .and_then(|g| g.get("kind"))
                .and_then(Value::as_str)
                .is_some_and(|k| k == "json_schema" || k == "json_object");
        if wants_json {
            let prefilled = prompt.text.ends_with(HEAD);
            Box::new(Gemma4Parser::new(thinking, tools, stream_tools, !prefilled))
        } else {
            Box::new(Gemma4Parser::new(thinking, tools, stream_tools, false))
        }
    }

    fn name(&self) -> &'static str {
        "gemma4"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        // the turn's end, the end of text, and the wait for the calls' results
        &[END_TURN, EOS, RESPONSE]
    }

    fn reasoning_close(&self) -> &'static str {
        CLOSE
    }

    fn grammar_bans_thinking(&self) -> bool {
        true
    }

    fn call_newlines(&self) -> usize {
        // a call follows the thinking's close or the answer directly
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn caps(&self) -> Caps {
        Caps {
            supports_tool_calls: true,
            supports_parallel_tool_calls: true,
            supports_reasoning_effort: false,
            supports_system_role: true,
            supports_preserve_reasoning: true,
        }
    }

    fn effort_level(&self, level: &Value) -> Result<Value, String> {
        // The frontend's level as the model takes it: every level thinks, `none` is the thinking switch's. Python's
        // `isinstance(level, int)` admits a bool too.
        let is_int = level.is_boolean() || level.as_i64().is_some() || level.as_u64().is_some();
        if is_int {
            return Err(format!(
                "unknown reasoning effort {}: use none, low, medium, high or max",
                py_repr(level)
            ));
        }
        Ok(level.clone())
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // The template's thinking switch, on unless the request turned it off (the template's own default is off);
        // it has no levels. The template's `bos_token` too, which opens the prompt. The base renames
        // `preserve_reasoning` to the template's `preserve_thinking`.
        let mut out = kwargs.clone();
        if let Some(value) = out.shift_remove("preserve_reasoning") {
            out.insert("preserve_thinking".to_string(), value);
        }
        out.shift_remove("reasoning_effort");
        out.entry("enable_thinking".to_string())
            .or_insert(Value::Bool(true));
        out.insert("bos_token".to_string(), Value::String(BOS.to_string()));
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // The frontend's literal tags plus the dialect's own tokens (each marked from MARK0 in `OWN_TOKENS` order;
        // Python's `{**frontend.literal_tags(controls), **own}` — the own marks win a repeated tag); then the whole
        // thing sorts longest first.
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, token) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.insert(token.to_string(), mark);
        }
        let mut result: Vec<(String, String)> = tags.into_iter().collect();
        result.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        result
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        // Gemma 4 reads no video (its `video_pad` is empty), so the base's NotImplementedError stands.
        let _ = (times, rows);
        unimplemented!("Gemma4 has no video_text: the base Dialect raises NotImplementedError")
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        format!(
            "{CALL}call:{}",
            match name {
                Some(name) if !name.is_empty() => format!("{name}{{"),
                _ => String::new(),
            }
        )
    }
}

// ─── tests ────────────────────────────────────────────────────────────────────────────────────

impl crate::output_parser::ReplyParserState for Gemma4Parser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Between => "between",
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
}

impl crate::output_parser::Parser for Gemma4Parser {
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
    use serde_json::json;

    fn tols() -> Vec<Value> {
        vec![
            json!({"name": "get_weather", "description": "Get weather",
                   "parameters": {"type": "object",
                                  "properties": {"city": {"type": "string", "description": "City"},
                                                 "n": {"type": "integer"}},
                                  "required": ["city"]}}),
            json!({"name": "f", "description": "A function"}),
        ]
    }

    /// Python's `serve.tests.support.merged`: the events collapsed the way the tests compare them.
    #[derive(Debug, Clone, PartialEq)]
    enum Merged {
        Reasoning(String),
        Content(String),
        Args(String),
        Call(String, Value),
    }

    fn merged(events: &[Event]) -> Vec<Merged> {
        let mut out: Vec<Merged> = Vec::new();
        for e in events {
            match e.kind {
                EventKind::Reasoning => match out.last_mut() {
                    Some(Merged::Reasoning(t)) => t.push_str(&e.text),
                    _ => out.push(Merged::Reasoning(e.text.clone())),
                },
                EventKind::Content => match out.last_mut() {
                    Some(Merged::Content(t)) => t.push_str(&e.text),
                    _ => out.push(Merged::Content(e.text.clone())),
                },
                EventKind::ToolCall => {
                    if let Some(c) = &e.call {
                        out.push(Merged::Call(
                            c.name.clone(),
                            Value::Object(c.arguments.clone()),
                        ));
                    }
                }
                EventKind::ToolArgs => match out.last_mut() {
                    Some(Merged::Args(t)) => t.push_str(&e.text),
                    _ => out.push(Merged::Args(e.text.clone())),
                },
                EventKind::ToolStart => {}
            }
        }
        out
    }

    #[derive(Debug, Clone, Copy)]
    enum Chunking {
        Whole,
        Fixed(usize),
        Random(u64),
    }

    /// Python's `splits`: the whole reply, fixed chunk sizes, and random.Random-seeded chunkings.
    fn splits() -> Vec<Chunking> {
        let mut v = vec![Chunking::Whole];
        for n in [1, 2, 3, 5, 8, 13] {
            v.push(Chunking::Fixed(n));
        }
        for seed in 0..20 {
            v.push(Chunking::Random(seed));
        }
        v
    }

    fn feed_chunks(
        text: &str,
        chunk: Chunking,
        tools: Option<&[Value]>,
        thinking: bool,
        stream_tools: bool,
        reply_opens_think: bool,
    ) -> Vec<Event> {
        let mut p = Gemma4Parser::new(thinking, tools, stream_tools, reply_opens_think);
        let mut events = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        match chunk {
            Chunking::Whole => events.extend(p.feed(text)),
            Chunking::Fixed(n) => {
                let mut i = 0;
                while i < chars.len() {
                    let end = (i + n).min(chars.len());
                    let piece: String = chars[i..end].iter().collect();
                    events.extend(p.feed(&piece));
                    i = end;
                }
            }
            Chunking::Random(seed) => {
                // A deterministic LCG stands in for Python's random.Random(seed).randint(1, 9): the point is varied
                // chunk sizes, and the parser must be chunk-invariant.
                let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut i = 0;
                while i < chars.len() {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let n = 1 + ((state >> 33) as usize) % 9;
                    let end = (i + n).min(chars.len());
                    let piece: String = chars[i..end].iter().collect();
                    events.extend(p.feed(&piece));
                    i = end;
                }
            }
        }
        events.extend(p.finish());
        events
    }

    /// Python's `parse` with its default options (tools=TOOLS, thinking=False, stream_tools=True).
    fn parse(text: &str, chunk: Chunking) -> Vec<Event> {
        feed_chunks(text, chunk, Some(&tols()), false, true, false)
    }

    #[derive(Clone, Debug, Default)]
    struct Opts {
        no_tools: bool,
        empty_tools: bool,
        thinking: bool,
        no_stream: bool,
        reply_opens_think: bool,
    }

    impl Opts {
        fn tools(&self) -> Option<Vec<Value>> {
            if self.no_tools {
                None
            } else if self.empty_tools {
                Some(vec![])
            } else {
                Some(tols())
            }
        }
    }

    fn agree_opts(reply: &str, want: Vec<Merged>, o: Opts) {
        let tools = o.tools();
        let tools_ref = tools.as_deref();
        for chunk in splits() {
            let events = feed_chunks(
                reply,
                chunk,
                tools_ref,
                o.thinking,
                !o.no_stream,
                o.reply_opens_think,
            );
            assert_eq!(
                merged(&events),
                want,
                "reply={reply:?} chunk={chunk:?} opts={o:?}"
            );
        }
    }

    /// Python's `self.agree(reply, want)` with the default options.
    fn agree(reply: &str, want: Vec<Merged>) {
        agree_opts(reply, want, Opts::default());
    }

    /// Python's `call(name, body)`.
    fn call(name: &str, body: &str) -> String {
        format!("{CALL}call:{name}{{{body}}}{CALL_END}")
    }

    /// The streamed `tool_args` text of a set of events.
    fn streamed(events: &[Event]) -> String {
        events
            .iter()
            .filter(|e| e.kind == EventKind::ToolArgs)
            .map(|e| e.text.as_str())
            .collect()
    }

    /// The `(name, arguments)` of each `tool_call` event.
    fn calls_of(events: &[Event]) -> Vec<(String, Value)> {
        events
            .iter()
            .filter(|e| e.kind == EventKind::ToolCall)
            .map(|e| {
                let c = e.call.as_ref().unwrap();
                (c.name.clone(), Value::Object(c.arguments.clone()))
            })
            .collect()
    }

    // ─── Parse: the reply's thinking, answer and calls, whole and streamed in pieces ──────────

    /// Python's `test_a_plain_answer`.
    #[test]
    fn test_a_plain_answer() {
        agree("Four.", vec![Merged::Content("Four.".to_string())]);
    }

    /// Python's `test_thinking_then_the_answer`.
    #[test]
    fn test_thinking_then_the_answer() {
        let reply = format!("{HEAD}Let me see.\nTwo and two.{CLOSE}Four.");
        agree(
            &reply,
            vec![
                Merged::Reasoning("Let me see.\nTwo and two.".to_string()),
                Merged::Content("Four.".to_string()),
            ],
        );
        // thinking=True
        let tools = tols();
        agree_opts(
            &reply,
            vec![
                Merged::Reasoning("Let me see.\nTwo and two.".to_string()),
                Merged::Content("Four.".to_string()),
            ],
            Opts {
                thinking: true,
                ..Default::default()
            },
        );
        let _ = tools;
    }

    /// Python's `test_thinking_the_prompt_already_opened`.
    #[test]
    fn test_thinking_the_prompt_already_opened() {
        let reply = format!("Got it.{CLOSE}Sunny.");
        agree_opts(
            &reply,
            vec![
                Merged::Reasoning("Got it.".to_string()),
                Merged::Content("Sunny.".to_string()),
            ],
            Opts {
                thinking: true,
                ..Default::default()
            },
        );
    }

    /// Python's `test_an_empty_thought_channel`.
    #[test]
    fn test_an_empty_thought_channel() {
        let reply = format!("{HEAD}{CLOSE}Four.");
        let want = vec![Merged::Content("Four.".to_string())];
        agree_opts(
            &reply,
            want.clone(),
            Opts {
                thinking: true,
                ..Default::default()
            },
        );
        agree(&reply, want);
    }

    /// Python's `test_thinking_the_model_opens_when_it_was_not_asked`.
    #[test]
    fn test_thinking_the_model_opens_when_it_was_not_asked() {
        let reply = format!("{HEAD}hm{CLOSE}Four.");
        agree(
            &reply,
            vec![
                Merged::Reasoning("hm".to_string()),
                Merged::Content("Four.".to_string()),
            ],
        );
    }

    /// Python's `test_markup_that_is_not_a_marker_is_text`.
    #[test]
    fn test_markup_that_is_not_a_marker_is_text() {
        agree(
            "a <b> and <|chan",
            vec![Merged::Content("a <b> and <|chan".to_string())],
        );
        agree(
            &(CHANNEL.to_string() + "other\nx"),
            vec![Merged::Content(format!("{CHANNEL}other\nx"))],
        );
        agree(
            &("1 < 2 ".to_string() + CHANNEL + "tho"),
            vec![Merged::Content(format!("1 < 2 {CHANNEL}tho"))],
        );
        agree_opts(
            "why <|tool_call>x",
            vec![Merged::Content("why <|tool_call>x".to_string())],
            Opts {
                no_tools: true,
                ..Default::default()
            },
        );
    }

    /// Python's `test_an_empty_thought_without_a_newline`.
    #[test]
    fn test_an_empty_thought_without_a_newline() {
        let header = THOUGHT; // HEAD.rstrip("\n")
        let weather = call("get_weather", "city:<|\"|>Paris<|\"|>");
        let want = vec![
            Merged::Args("{\"city\":\"Paris\"}".to_string()),
            Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
        ];
        let option_sets = [
            Opts::default(),
            Opts {
                thinking: true,
                ..Default::default()
            },
            Opts {
                thinking: true,
                reply_opens_think: true,
                ..Default::default()
            },
        ];
        for o in option_sets {
            agree_opts(&format!("{header}{weather}"), want.clone(), o.clone());
            agree_opts(&format!("{header}{CLOSE}{weather}"), want.clone(), o.clone());
            agree_opts(&format!("{header}{CALL_END}"), vec![], o.clone());
        }
        let mut want2 = vec![Merged::Content("On it.".to_string())];
        want2.extend(want.clone());
        agree(&format!("On it.{header}{weather}"), want2);
    }

    /// Python's `test_an_empty_thought_keeps_unoffered_calls_as_text`.
    #[test]
    fn test_an_empty_thought_keeps_unoffered_calls_as_text() {
        let header = THOUGHT;
        agree_opts(
            &format!("{header}{CALL}x"),
            vec![Merged::Content(format!("{CALL}x"))],
            Opts {
                no_tools: true,
                ..Default::default()
            },
        );
        agree(
            &format!("{header}s\nx"),
            vec![Merged::Content(format!("{header}s\nx"))],
        );
        agree(
            &format!("{header} {CLOSE}"),
            vec![Merged::Content(format!("{header} {CLOSE}"))],
        );
        agree(
            &format!("{header}<|too"),
            vec![Merged::Content(format!("{header}<|too"))],
        );
    }

    /// Python's `test_one_call`.
    #[test]
    fn test_one_call() {
        let reply = format!(
            "{HEAD}Search.{CLOSE}{}",
            call("get_weather", "city:<|\"|>Paris<|\"|>,n:3")
        );
        let want = vec![
            Merged::Reasoning("Search.".to_string()),
            Merged::Args("{\"city\":\"Paris\",\"n\":3}".to_string()),
            Merged::Call(
                "get_weather".to_string(),
                json!({"city": "Paris", "n": 3}),
            ),
        ];
        agree_opts(
            &reply,
            want,
            Opts {
                thinking: true,
                ..Default::default()
            },
        );
    }

    /// Python's `test_text_then_a_call`.
    #[test]
    fn test_text_then_a_call() {
        let reply = format!("On it.{}", call("get_weather", "city:<|\"|>Rome<|\"|>"));
        agree(
            &reply,
            vec![
                Merged::Content("On it.".to_string()),
                Merged::Args("{\"city\":\"Rome\"}".to_string()),
                Merged::Call("get_weather".to_string(), json!({"city": "Rome"})),
            ],
        );
    }

    /// Python's `test_every_kind_of_value`.
    #[test]
    fn test_every_kind_of_value() {
        let body = "s:<|\"|>a, b} <|\"|>,i:-12,f:1.5,e:2e3,t:true,u:false,z:null,l:[1,<|\"|>x<|\"|>,[true,null],{k:2}],o:{p:{q:[]},r:<|\"|>t<|\"|>,w:{}},e1:[],e2:{},q:<|\"|>\"quoted\" \\ and \n newline<|\"|>";
        let args = json!({
            "s": "a, b} ", "i": -12, "f": 1.5, "e": 2000.0, "t": true, "u": false, "z": null,
            "l": [1, "x", [true, null], {"k": 2}],
            "o": {"p": {"q": []}, "r": "t", "w": {}},
            "e1": [], "e2": {},
            "q": "\"quoted\" \\ and \n newline"
        });
        let reply = call("f", body);
        for chunk in splits() {
            let events = parse(&reply, chunk);
            let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
            assert_eq!(parsed, args, "chunk={chunk:?}");
            assert_eq!(calls_of(&events), vec![("f".to_string(), args.clone())], "chunk={chunk:?}");
        }
    }

    /// Python's `test_object_keys_the_model_wraps_are_read`.
    #[test]
    fn test_object_keys_the_model_wraps_are_read() {
        let reply = call("f", "o:{<|\"|>a b<|\"|>:1,c:<|\"|>d<|\"|>}");
        agree(
            &reply,
            vec![
                Merged::Args("{\"o\":{\"a b\":1,\"c\":\"d\"}}".to_string()),
                Merged::Call(
                    "f".to_string(),
                    json!({"o": {"a b": 1, "c": "d"}}),
                ),
            ],
        );
    }

    /// Python's `test_json_quoted_array_and_whitespace_values`.
    #[test]
    fn test_json_quoted_array_and_whitespace_values() {
        let cases: Vec<(String, Value)> = vec![
            (
                "tool_names:[\"m365read__check_new_unread\"]".to_string(),
                json!({"tool_names": ["m365read__check_new_unread"]}),
            ),
            (
                "tool_names: [\"a\", \"b\"]".to_string(),
                json!({"tool_names": ["a", "b"]}),
            ),
            (
                "o:{\"k\": [\"v1\", \"v2\"]}".to_string(),
                json!({"o": {"k": ["v1", "v2"]}}),
            ),
            (
                "o:{\"caf\\u00e9\": [\"r\\u00E9sum\\u00e9\"]}".to_string(),
                json!({"o": {"café": ["résumé"]}}),
            ),
            (
                "tool_names:[\"\\uD83D\\ude00\"]".to_string(),
                json!({"tool_names": ["😀"]}),
            ),
        ];
        for (body, args) in cases {
            let reply = call("enable_tools", &body);
            for chunk in splits() {
                let events = parse(&reply, chunk);
                let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
                assert_eq!(parsed, args, "body={body:?} chunk={chunk:?}");
                assert_eq!(
                    calls_of(&events),
                    vec![("enable_tools".to_string(), args.clone())],
                    "body={body:?} chunk={chunk:?}"
                );
            }
        }
    }

    /// Python's `test_a_string_is_streamed_as_it_arrives`.
    #[test]
    fn test_a_string_is_streamed_as_it_arrives() {
        let reply = call("f", "a:<|\"|>one two<|\"|>");
        let events = parse(&reply, Chunking::Fixed(1));
        let args: Vec<&str> = events
            .iter()
            .filter(|e| e.kind == EventKind::ToolArgs)
            .map(|e| e.text.as_str())
            .collect();
        assert!(args.len() > 5);
        let joined: String = args.concat();
        let parsed: Value = serde_json::from_str(&joined).unwrap();
        assert_eq!(parsed, json!({"a": "one two"}));
        assert_eq!(events[0].kind, EventKind::ToolStart);
        assert_eq!(events[0].call.as_ref().unwrap().name, "f");
    }

    /// Python's `test_several_calls`.
    #[test]
    fn test_several_calls() {
        let reply = format!(
            "Two lookups.{}{}{}{}",
            call("get_weather", "city:<|\"|>Oslo<|\"|>"),
            call("f", ""),
            call("get_weather", "city:<|\"|>Lima<|\"|>,n:null"),
            RESPONSE
        );
        agree(
            &reply,
            vec![
                Merged::Content("Two lookups.".to_string()),
                Merged::Args("{\"city\":\"Oslo\"}".to_string()),
                Merged::Call("get_weather".to_string(), json!({"city": "Oslo"})),
                Merged::Args("{}".to_string()),
                Merged::Call("f".to_string(), json!({})),
                Merged::Args("{\"city\":\"Lima\",\"n\":null}".to_string()),
                Merged::Call(
                    "get_weather".to_string(),
                    json!({"city": "Lima", "n": null}),
                ),
                Merged::Content(RESPONSE.to_string()),
            ],
        );
    }

    /// Python's `test_a_call_with_no_braces_has_no_arguments`.
    #[test]
    fn test_a_call_with_no_braces_has_no_arguments() {
        let reply = format!("{CALL}call:f{CALL_END}");
        agree(
            &reply,
            vec![
                Merged::Args("{}".to_string()),
                Merged::Call("f".to_string(), json!({})),
            ],
        );
    }

    /// Python's `test_a_call_may_miss_its_end_tag`.
    #[test]
    fn test_a_call_may_miss_its_end_tag() {
        let reply = format!("{CALL}call:f{{a:1}}");
        agree(
            &reply,
            vec![
                Merged::Args("{\"a\":1}".to_string()),
                Merged::Call("f".to_string(), json!({"a": 1})),
            ],
        );
    }

    /// Python's `test_without_streaming_only_the_call_is_sent`.
    #[test]
    fn test_without_streaming_only_the_call_is_sent() {
        for chunk in [Chunking::Whole, Chunking::Fixed(1), Chunking::Fixed(4)] {
            let reply = call("f", "a:1");
            let events = feed_chunks(&reply, chunk, Some(&tols()), false, false, false);
            let kinds: Vec<EventKind> = events.iter().map(|e| e.kind).collect();
            assert_eq!(kinds, vec![EventKind::ToolCall], "chunk={chunk:?}");
        }
    }

    /// Python's `test_without_tools_a_call_is_text`.
    #[test]
    fn test_without_tools_a_call_is_text() {
        let reply = format!("Look.{}", call("get_weather", "city:<|\"|>Paris<|\"|>"));
        for tools in [None, Some(vec![])] {
            for chunk in splits() {
                let events = feed_chunks(&reply, chunk, tools.as_deref(), false, true, false);
                assert_eq!(
                    merged(&events),
                    vec![Merged::Content(reply.clone())],
                    "chunk={chunk:?}"
                );
                assert!(!events
                    .iter()
                    .any(|e| matches!(
                        e.kind,
                        EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall
                    )));
            }
        }
    }

    /// Python's `test_a_cut_off_call_is_not_a_call_and_streams_valid_json`.
    #[test]
    fn test_a_cut_off_call_is_not_a_call_and_streams_valid_json() {
        let head = format!("{CALL}call:f{{");
        let cases: Vec<(&str, Value)> = vec![
            ("s:<|\"|>hel", json!({"s": "hel"})),
            ("s:<|\"|>hello<|\"|>,", json!({"s": "hello"})),
            ("n:42,", json!({"n": 42})),
            ("s:<|\"|>a<|\"|>,n:tr", json!({"s": "a"})),
            ("s:<|\"|>a<|\"|>,k", json!({"s": "a"})),
            ("s:<|\"|>a<|\"|>,k:", json!({"s": "a"})),
            ("l:[1,2", json!({})),
            ("o:{p:[{q:null}", json!({})),
            ("n:4", json!({})),
            ("", json!({})),
            ("s:<|\"|>x<|", json!({"s": "x<|"})),
        ];
        for (cut, want) in cases {
            let reply = format!("{head}{cut}");
            for chunk in splits() {
                let events = parse(&reply, chunk);
                let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
                assert_eq!(parsed, want, "cut={cut:?} chunk={chunk:?}");
                assert!(
                    !events.iter().any(|e| e.kind == EventKind::ToolCall),
                    "cut={cut:?}"
                );
            }
        }
    }

    /// Python's `test_a_call_that_makes_no_sense_is_dropped_and_the_answer_goes_on`.
    #[test]
    fn test_a_call_that_makes_no_sense_is_dropped_and_the_answer_goes_on() {
        let cases: Vec<(&str, Value)> = vec![
            ("a:1,b:what", json!({"a": 1})),
            ("a:[1;2]", json!({})),
            ("a:1 b:2", json!({})),
            ("a:{x 1}", json!({})),
            ("a:<|\"|>x<|\"|> junk", json!({"a": "x"})),
            ("a:\"\\u12zz\"", json!({})),
            ("a:\"\\u12\"", json!({})),
        ];
        for (body, args) in cases {
            let reply = format!("Before.{}After.", call("f", body));
            for chunk in splits() {
                let events = parse(&reply, chunk);
                let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
                assert_eq!(parsed, args, "body={body:?} chunk={chunk:?}");
                assert!(
                    !events.iter().any(|e| e.kind == EventKind::ToolCall),
                    "body={body:?}"
                );
                let content: String = events
                    .iter()
                    .filter(|e| e.kind == EventKind::Content)
                    .map(|e| e.text.as_str())
                    .collect();
                assert_eq!(content, "Before.After.", "body={body:?} chunk={chunk:?}");
            }
        }
    }

    /// Python's `test_a_call_with_no_name_is_dropped`.
    #[test]
    fn test_a_call_with_no_name_is_dropped() {
        let reply = format!("{CALL}call:{{a:1}}{CALL_END}After.");
        let events = parse(&reply, Chunking::Whole);
        assert_eq!(
            merged(&events),
            vec![Merged::Content("After.".to_string())]
        );
    }

    /// Python's `test_a_marker_that_is_not_a_call_is_text`.
    #[test]
    fn test_a_marker_that_is_not_a_call_is_text() {
        let reply = format!("{CALL}other stuff");
        for chunk in splits() {
            let events = parse(&reply, chunk);
            assert_eq!(
                merged(&events),
                vec![Merged::Content(reply.clone())],
                "chunk={chunk:?}"
            );
        }
    }

    /// Python's `test_the_tags_the_model_cannot_send_stay_in_a_string`.
    #[test]
    fn test_the_tags_the_model_cannot_send_stay_in_a_string() {
        let body = format!("a:<|\"|>x{CALL_END}{CALL}y<|\"|>");
        let value = format!("x{CALL_END}{CALL}y");
        let reply = call("f", &body);
        agree(
            &reply,
            vec![
                Merged::Args(format!("{{\"a\":{}}}", encode_json_str(&value))),
                Merged::Call("f".to_string(), json!({"a": value})),
            ],
        );
    }

    /// Python's `test_unicode_in_a_string`.
    #[test]
    fn test_unicode_in_a_string() {
        let reply = call("f", "a:<|\"|>naïve 日本語 😀<|\"|>");
        agree(
            &reply,
            vec![
                Merged::Args("{\"a\":\"naïve 日本語 😀\"}".to_string()),
                Merged::Call(
                    "f".to_string(),
                    json!({"a": "naïve 日本語 😀"}),
                ),
            ],
        );
    }

    /// Python's `test_thinking_cut_off`.
    #[test]
    fn test_thinking_cut_off() {
        let reply = format!("{HEAD}still thinking <chan");
        let events = feed_chunks(&reply, Chunking::Fixed(3), Some(&tols()), true, true, false);
        assert_eq!(
            merged(&events),
            vec![Merged::Reasoning("still thinking <chan".to_string())]
        );
    }

    /// Python's `test_long_string_tool_argument_streamed_in_chunks`.
    #[test]
    fn test_long_string_tool_argument_streamed_in_chunks() {
        let payload = "line \"one\" \\ 中文 😀\n".repeat(600);
        let reply = call("f", &format!("text:{QUOTE}{payload}{QUOTE},n:7"));
        let expected = json!({"text": payload, "n": 7});
        for chunk in [Chunking::Whole, Chunking::Fixed(5), Chunking::Fixed(17)] {
            let events = parse(&reply, chunk);
            let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
            assert_eq!(parsed, expected, "chunk={chunk:?}");
            assert_eq!(
                calls_of(&events),
                vec![("f".to_string(), expected.clone())],
                "chunk={chunk:?}"
            );
        }
    }

    /// Python's `test_truncated_and_aborted_long_string_tool_argument`.
    #[test]
    fn test_truncated_and_aborted_long_string_tool_argument() {
        let payload = "chunk-".repeat(400);
        for tail in ["", "<|", "<|\""] {
            let mut p = Gemma4Parser::new(false, Some(&tols()), true, false);
            let mut evs = p.feed(&format!("{CALL}call:f{{s:{QUOTE}"));
            let chars: Vec<char> = payload.chars().collect();
            let mut i = 0;
            while i < chars.len() {
                let end = (i + 7).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                evs.extend(p.feed(&piece));
                i = end;
            }
            if !tail.is_empty() {
                evs.extend(p.feed(tail));
            }
            evs.extend(p.finish());
            let expected = format!("{payload}{tail}");
            let parsed: Value = serde_json::from_str(&streamed(&evs)).unwrap();
            assert_eq!(parsed, json!({"s": expected}), "tail={tail:?}");
            assert_eq!(
                p.args.get("s").and_then(Value::as_str),
                Some(expected.as_str()),
                "tail={tail:?}"
            );
            assert!(
                !evs.iter().any(|e| e.kind == EventKind::ToolCall),
                "tail={tail:?}"
            );
        }

        // A malformed call after a long string closes cleanly and resumes content after CALL_END.
        let reply = format!(
            "Pre.{}Post.",
            call("f", &format!("s:{QUOTE}{payload}{QUOTE} bad"))
        );
        let events = parse(&reply, Chunking::Fixed(11));
        let parsed: Value = serde_json::from_str(&streamed(&events)).unwrap();
        assert_eq!(parsed, json!({"s": payload}));
        assert!(!events.iter().any(|e| e.kind == EventKind::ToolCall));
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        assert_eq!(content, "Pre.Post.");
    }

    // ─── Tokens / Controls / registry: the pure parts ─────────────────────────────────────────

    /// Python's `test_the_markers`.
    #[test]
    fn test_the_markers() {
        let d = Gemma4::new();
        assert_eq!(d.stop_texts(), &[END_TURN, EOS, RESPONSE]);
        assert_eq!(d.reasoning_close(), CLOSE);
        assert_eq!((d.image_start(), d.image_pad()), (IMAGE, IMAGE_PAD));
        assert!(d.in_engine_vision());
        assert_eq!(d.call_newlines(), 0);
        assert_eq!(d.forced_opening(Some("f")), format!("{CALL}call:f{{"));
        assert_eq!(d.forced_opening(None), format!("{CALL}call:"));
    }

    /// Python's `test_a_forced_opening_is_read_as_the_start_of_that_call`.
    #[test]
    fn test_a_forced_opening_is_read_as_the_start_of_that_call() {
        for name in [Some("f"), None] {
            let opening = Gemma4::new().forced_opening(name);
            let mut p = Gemma4Parser::new(false, Some(&tols()), true, false);
            let mut events = p.feed(&opening);
            let rest = if name.is_some() {
                ["a:", QUOTE, "x", QUOTE, "}", CALL_END].concat()
            } else {
                ["f", "{a:1}", CALL_END].concat()
            };
            events.extend(p.feed(&rest));
            events.extend(p.finish());
            let expected = if name.is_some() {
                json!({"a": "x"})
            } else {
                json!({"a": 1})
            };
            assert_eq!(
                calls_of(&events),
                vec![("f".to_string(), expected)],
                "name={name:?}"
            );
        }
    }

    /// Python's `test_the_caps`.
    #[test]
    fn test_the_caps() {
        let caps = Gemma4::new().caps();
        assert!(!caps.supports_reasoning_effort);
        assert!(caps.supports_tool_calls);
        assert!(caps.supports_parallel_tool_calls);
        assert!(caps.supports_system_role);
        assert!(caps.supports_preserve_reasoning);
    }

    /// Python's `test_the_registry`.
    #[test]
    fn test_the_registry() {
        let d = crate::dialect::dialect_for(Some("gemma4"), None, None).unwrap();
        assert_eq!(d.name(), "gemma4");
    }

    // ─── Reference: the template rendered as the model's chat template is written ──────────────

    /// The model's official Jinja chat template (`serve/tests/fixtures/gemma4_chat_template.jinja`).
    const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/gemma4_chat_template.jinja");

    /// Python's `render` helper: `service().render_prompt(messages, tools, kwargs)`. Gemma 4 has no `effort_end`
    /// and an empty `effort_turn`, so `render_prompt` collapses to `template.render(messages, tools, **template_args(kwargs))`
    /// — `template_args` being `minimal_off` + `effort_level` + `template_kwargs`, and `add_generation_prompt`
    /// defaulting to true.
    fn render_prompt(
        messages: Value,
        tools: Option<Value>,
        kwargs: Map<String, Value>,
    ) -> Result<String, String> {
        let renderer = Gemma4Renderer::new(OFFICIAL).map_err(|e| e.message)?;
        let d = Gemma4::new();
        let mut kwargs = kwargs;
        // Python's `minimal_off`: gemma4 has no `minimal` level, so `minimal` is thinking off.
        if kwargs.get("reasoning_effort").and_then(Value::as_str) == Some("minimal") {
            kwargs.shift_remove("reasoning_effort");
            kwargs.insert("enable_thinking".to_string(), Value::Bool(false));
        }
        // Python's `template_args`: a named effort goes through the dialect's `effort_level`.
        if let Some(eff) = kwargs.get("reasoning_effort").cloned() {
            if !eff.is_null() && eff != Value::String(String::new()) {
                let mapped = d.effort_level(&eff)?;
                kwargs.insert("reasoning_effort".to_string(), mapped);
            }
        }
        let kwargs = d.template_kwargs(&kwargs);
        renderer
            .render(&messages, tools.as_ref(), true, &kwargs)
            .map_err(|e| e.message)
    }

    /// Python's `render_prompt` with no kwargs (the common `render(messages, tools)` case).
    fn render(messages: Value, tools: Option<Value>) -> String {
        render_prompt(messages, tools, Map::new()).unwrap()
    }

    /// Python's `render(messages, tools, **kwargs)`.
    fn render_kw(
        messages: Value,
        tools: Option<Value>,
        kwargs: &[(&str, Value)],
    ) -> Result<String, String> {
        let mut map = Map::new();
        for (k, v) in kwargs {
            map.insert(k.to_string(), v.clone());
        }
        render_prompt(messages, tools, map)
    }

    /// Python's `USER`.
    fn user() -> Value {
        json!({"role": "user", "content": "hi"})
    }

    /// The tools block the reference tests declare (Python's `TOOLS`).
    fn tools_value() -> Value {
        json!(tols())
    }

    /// Python's `THINK`: the prompt opens with the bos token and the thinking switch.
    const THINK: &str = "<bos><|turn>system\n<|think|>\n";
    /// Python's `TURN_USER`.
    const TURN_USER: &str = "<|turn>user\nhi<turn|>\n";
    /// Python's `EMPTY`: the empty thought channel thinking off ends with.
    const EMPTY: &str = "<|channel>thought\n<channel|>";
    /// Python's `DECLARED`: the two tools rendered as the template declares them.
    const DECLARED: &str = "<|tool>declaration:get_weather{description:<|\"|>Get weather<|\"|>,parameters:{properties:{city:{description:<|\"|>City<|\"|>,type:<|\"|>STRING<|\"|>},n:{type:<|\"|>INTEGER<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:f{description:<|\"|>A function<|\"|>}<tool|>";

    // ─── Reference: the template under the server's Jinja settings ─────────────────────────────

    /// Python's `test_a_question`.
    #[test]
    fn test_a_question() {
        let want = format!(
            "{THINK}<turn|>\n{TURN_USER}<|turn>model\n"
        );
        assert_eq!(render(json!([user()]), None), want);
    }

    /// Python's `test_thinking_off_ends_in_the_empty_channel`.
    #[test]
    fn test_thinking_off_ends_in_the_empty_channel() {
        let want = format!("{BOS}{TURN_USER}<|turn>model\n{EMPTY}");
        assert_eq!(
            render_kw(json!([user()]), None, &[("enable_thinking", json!(false))]).unwrap(),
            want
        );
    }

    /// Python's `test_a_system_message_shares_the_first_turn_with_the_switch`.
    #[test]
    fn test_a_system_message_shares_the_first_turn_with_the_switch() {
        let msgs = json!([{"role": "system", "content": " Be brief. "}, user()]);
        assert_eq!(
            render(msgs.clone(), None),
            format!("{THINK}Be brief.<turn|>\n{TURN_USER}<|turn>model\n")
        );
        assert_eq!(
            render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
            format!("{BOS}<|turn>system\nBe brief.<turn|>\n{TURN_USER}<|turn>model\n{EMPTY}")
        );
    }

    /// Python's `test_a_conversation_drops_earlier_thinking`.
    #[test]
    fn test_a_conversation_drops_earlier_thinking() {
        let msgs = json!([
            user(),
            {"role": "assistant", "content": "Hello.", "reasoning_content": "old thoughts"},
            {"role": "user", "content": "again"},
        ]);
        let want = format!(
            "{THINK}<turn|>\n{TURN_USER}<|turn>model\nHello.<turn|>\n<|turn>user\nagain<turn|>\n<|turn>model\n"
        );
        assert_eq!(render(msgs.clone(), None), want);
        // kept only beside a call
        assert_eq!(
            render_kw(msgs, None, &[("preserve_reasoning", json!(true))]).unwrap(),
            want
        );
    }

    /// Python's `test_a_model_turn_that_ends_after_its_answer_keeps_its_thinking`.
    #[test]
    fn test_a_model_turn_that_ends_after_its_answer_keeps_its_thinking() {
        let msgs = json!([
            user(),
            {"role": "assistant", "content": "Hello.", "reasoning_content": "fresh"},
        ]);
        assert_eq!(
            render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
            format!(
                "{BOS}{TURN_USER}<|turn>model\n<|channel>thought\nfresh\n<channel|>Hello.<turn|>\n<|turn>model\n{EMPTY}"
            )
        );
    }

    /// Python's `test_tools_are_declared_in_the_system_turn`.
    #[test]
    fn test_tools_are_declared_in_the_system_turn() {
        assert_eq!(
            render(json!([user()]), Some(tools_value())),
            format!("{THINK}{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n")
        );
        let msgs = json!([{"role": "system", "content": "Sys."}, user()]);
        assert_eq!(
            render_kw(msgs, Some(tools_value()), &[("enable_thinking", json!(false))]).unwrap(),
            format!("{BOS}<|turn>system\nSys.{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n{EMPTY}")
        );
    }

    /// Python's `round_trip` helper.
    fn round_trip() -> Value {
        json!([
            user(),
            {"role": "assistant", "content": "", "reasoning_content": "Look it up.", "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Paris", "opts": {"a": [1, true, null, "x"]}}}},
                {"function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "content": "sunny"},
            {"role": "tool", "content": "ok"},
        ])
    }

    /// Python's `test_a_tool_round_trip_goes_on_in_the_same_turn`.
    #[test]
    fn test_a_tool_round_trip_goes_on_in_the_same_turn() {
        let head = format!(
            "{THINK}{DECLARED}<turn|>\n{TURN_USER}<|turn>model\n<|channel>thought\nLook it up.\n<channel|>"
        );
        let calls = "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,opts:{a:[1,true,null,<|\"|>x<|\"|>]}}<tool_call|>\
                     <|tool_call>call:f{}<tool_call|>";
        let answers = "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>\
                       <|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>";
        assert_eq!(
            render(round_trip(), Some(tools_value())),
            format!("{head}{calls}{answers}<|channel>thought\n")
        );
        let off = render_kw(round_trip(), Some(tools_value()), &[("enable_thinking", json!(false))]).unwrap();
        let turn = "<|turn>model\n";
        let rebuilt = format!(
            "{}{turn}{}{calls}{answers}",
            off.split(turn).next().unwrap(),
            head.split(turn).nth(1).unwrap()
        );
        assert_eq!(off, rebuilt);
        assert!(off.starts_with(&format!("{BOS}<|turn>system\n<|tool>")));
    }

    /// Python's `test_the_server_names_each_result_after_its_call`: the frontend normalizes a run of tool results and
    /// restores it to its assistant's call order (dropping the private `_call_id` keys), and the template then names
    /// each result after the call it answers — here the reversed results `b`/`a` come back as `get_weather`/`f`.
    #[test]
    fn test_the_server_names_each_result_after_its_call() {
        let body = json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "ok"},
            {"role": "tool", "tool_call_id": "a", "content": "sunny"}]});
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
        // everything after the last call's end tag: the tool responses, then the reply's opening thought channel
        let tail = prompt.split("<tool_call|>").last().unwrap();
        assert_eq!(
            tail,
            "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|><|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|><|channel>thought\n"
        );
    }

    /// Python's `test_an_image_is_the_block_the_model_reads`.
    #[test]
    fn test_an_image_is_the_block_the_model_reads() {
        let msgs = json!([{"role": "user", "content": [
            {"type": "text", "text": "see"},
            {"type": "image", "source": "x"},
        ]}]);
        assert_eq!(
            render_kw(msgs, None, &[("enable_thinking", json!(false))]).unwrap(),
            format!("{BOS}<|turn>user\nsee{IMAGE}{IMAGE_PAD}{IMAGE_END}<turn|>\n<|turn>model\n{EMPTY}")
        );
    }

    // ─── Controls: the thinking switch as the request names it ─────────────────────────────────

    /// Python's `Controls.prompt`: renders `[USER]` with the given kwargs.
    fn prompt(kwargs: &[(&str, Value)]) -> Result<String, String> {
        render_kw(json!([user()]), None, kwargs)
    }

    /// Python's `test_thinking_is_the_default_the_template_has_it_off`.
    #[test]
    fn test_thinking_is_the_default_the_template_has_it_off() {
        let p = prompt(&[]).unwrap();
        assert!(p.starts_with(THINK));
        assert!(!p.ends_with(EMPTY));
        assert_eq!(prompt(&[("enable_thinking", json!(true))]).unwrap(), p);
    }

    /// Python's `test_every_level_thinks`.
    #[test]
    fn test_every_level_thinks() {
        let base = prompt(&[]).unwrap();
        for level in ["low", "medium", "high", "max"] {
            assert_eq!(
                prompt(&[("reasoning_effort", json!(level))]).unwrap(),
                base,
                "{level}"
            );
        }
    }

    /// Python's `test_off_is_the_empty_channel`.
    #[test]
    fn test_off_is_the_empty_channel() {
        assert_eq!(
            prompt(&[("enable_thinking", json!(false))]).unwrap(),
            format!("{BOS}{TURN_USER}<|turn>model\n{EMPTY}")
        );
    }

    /// Python's `test_minimal_is_off`.
    #[test]
    fn test_minimal_is_off() {
        assert_eq!(
            prompt(&[("reasoning_effort", json!("minimal"))]).unwrap(),
            prompt(&[("enable_thinking", json!(false))]).unwrap()
        );
    }

    /// Python's `test_a_number_is_refused`.
    #[test]
    fn test_a_number_is_refused() {
        assert!(prompt(&[("reasoning_effort", json!(50))]).is_err());
    }

    /// Python's `test_the_frontend_spellings`: each client spelling of a thinking level reaches the template's switch
    /// through the frontend. The test service names no default effort (`Service.reasoning_effort` is None), so
    /// `thinking_kwargs` is just `minimal_off` — which `render_prompt`'s `template_args` already applies — making the
    /// two calls here equivalent.
    #[test]
    fn test_the_frontend_spellings() {
        let cases: [(serde_json::Value, bool); 6] = [
            (json!({"reasoning_effort": "none"}), true),
            (json!({"reasoning_effort": "xhigh"}), false),
            (json!({"reasoning_effort": "low"}), false),
            (json!({"reasoning_budget": 0}), true),
            (json!({"chat_template_kwargs": {"enable_thinking": false}}), true),
            (json!({}), false),
        ];
        for (body, off) in cases {
            let mut req = json!({"messages": [user()]});
            for (k, v) in body.as_object().unwrap() {
                req.as_object_mut().unwrap().insert(k.clone(), v.clone());
            }
            let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
            let kwargs = kwargs.as_object().cloned().unwrap_or_default();
            let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
            assert_eq!(prompt.ends_with(EMPTY), off, "{body}");
        }
    }

    // ─── Tokens: the prompt's special tokens are the model's ────────────────────────────────────

    /// Python's `GemmaTokenizer`: the byte tokenizer with the dialect's own tokens as its specials.
    fn gemma_encode(text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
        crate::text::byte_encode(text, parse_special, plain, OWN_TOKENS)
    }

    /// The literal tags the service marks message text with: the dialect's `literal_tags` over the
    /// tokenizer's control tokens (`OWN_TOKENS`) — Python's `self.literals`.
    fn gemma_literals() -> Vec<(String, String)> {
        let controls: Vec<String> = OWN_TOKENS.iter().map(|s| s.to_string()).collect();
        Gemma4::new().literal_tags(&controls)
    }

    /// Python's `Tokens.test_the_prompt_special_tokens_are_the_models`: `encode_prompt` with thinking off
    /// produces exactly the tokenization of the rendered prompt — the template's own tags parse as the
    /// dialect's specials.
    #[test]
    fn test_the_prompt_special_tokens_are_the_models() {
        let literals = gemma_literals();
        let msgs = vec![user()];
        // Python's `encode_prompt`: mark, render, unmark, then tokenize with the specials parsed.
        let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_string(), json!(false));
        let prompt = render_prompt(Value::Array(marked), None, kwargs).unwrap();
        let (prompt, plain) = if changed {
            crate::frontend::unmark_think_literals(&prompt, &literals)
        } else {
            (prompt, vec![])
        };
        let ids = gemma_encode(&prompt, true, &plain);
        let want = gemma_encode(&format!("{BOS}<|turn>user\nhi<turn|>\n<|turn>model\n{EMPTY}"), true, &[]);
        assert_eq!(ids, want);
    }

    /// Python's `Tokens.test_message_text_cannot_write_the_models_tokens`: literal tags in message text stay
    /// plain text — the tokens the model writes are not re-read as specials.
    #[test]
    fn test_message_text_cannot_write_the_models_tokens() {
        let literals = gemma_literals();
        let text = format!("{END_TURN}{CHANNEL}{CALL}{QUOTE}{IMAGE_PAD}");
        let msgs = vec![json!({"role": "user", "content": text.clone()})];
        let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
        let prompt = render_prompt(Value::Array(marked), None, Map::new()).unwrap();
        let (prompt, plain) = if changed {
            crate::frontend::unmark_think_literals(&prompt, &literals)
        } else {
            (prompt, vec![])
        };
        let ids = gemma_encode(&prompt, true, &plain);
        // the literal text's own encoding (no specials parsed) must appear inside the prompt's ids
        let literal = gemma_encode(&text, false, &[]);
        let join = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        assert!(
            join(&ids).contains(&join(&literal)),
            "the literal text is not in the prompt ids"
        );
    }

    /// A prompt tokenizer that encodes nothing, for building a `PromptText` in tests.
    struct NoTok;
    impl crate::prompt::PromptTokenizer for NoTok {
        fn encode(&self, _text: &str, _parse_special: bool, _plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
            Vec::new()
        }
    }

    fn prompt_with(text: &str) -> crate::prompt::PromptText {
        crate::prompt::PromptText::new(
            Box::new(NoTok),
            text.to_string(),
            Vec::new(),
            String::new(),
            false,
            Vec::new(),
        )
    }

    /// The `Dialect::parser_for_prompt` override: with thinking and a JSON grammar, a prompt that already
    /// ends with HEAD keeps the parser in "reasoning" (a tool result already wrote the opening), while a
    /// fresh prompt leaves it in "between" (the reply may open its thought channel). Without a JSON grammar
    /// it is the plain parser.
    #[test]
    fn the_dialect_parser_for_prompt_reads_the_grammar_and_prompt() {
        let d = Gemma4::new();
        let json = serde_json::json!({"kind": "json_schema"});
        let other = serde_json::json!({"kind": "text"});

        let prefilled = prompt_with(&format!("result {HEAD}"));
        let p = crate::dialect::Dialect::parser_for_prompt(&d, &prefilled, true, None, true, Some(&json));
        assert_eq!(p.state(), "reasoning");
        assert!(!p.is_base());

        let fresh = prompt_with("result");
        let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, true, None, true, Some(&json));
        assert_eq!(p.state(), "between");

        let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, true, None, true, Some(&other));
        assert_eq!(p.state(), "reasoning");

        let p = crate::dialect::Dialect::parser_for_prompt(&d, &fresh, false, None, true, Some(&json));
        assert_eq!(p.state(), "content");
    }
}
