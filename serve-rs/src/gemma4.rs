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
#[path = "../test/test_gemma4.rs"]
mod tests;
