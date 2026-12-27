//! The Inkling 2 dialect: the model's Jinja chat template, and a reply made of blocks that each end in
//! `<|end_message|>`.
//!
//! A reply is a list of blocks, every one opened by `<|message_model|>`: `<|content_thinking|>` reasoning,
//! `<|content_text|>` text, or a tool call `NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}`. The calls come
//! last; `<|content_model_end_sampling|>` ends the turn. The template takes `reasoning_effort` as a level name or a
//! number from 0 to 0.99 and writes it in a system message; it adds no generation prompt, the model opens its own
//! blocks.
//!
//! Python→Rust correspondence (`serve/models/inkling2.py`):
//! - Python's `_Blocks` / `_XmlCalls(frontend.CodeTracker)` / `Inkling2Parser(_Blocks)` become [`Blocks`],
//!   [`XmlCalls`] (which COMPOSES a [`CodeTracker`] — Rust has no inheritance) and [`Inkling2Parser`].
//! - `frontend.JsonPrefix` (serve/output_parser.py) is not ported there; it lives here as [`JsonPrefix`] because
//!   only this dialect streams its calls' JSON arguments through it. Its `safe`/`closer` are BYTE offsets: every
//!   character the state machine keys on (`" \ { } [ ] : , \ t n u r / b f` and the hex digits) is ASCII, and a
//!   multi-byte character outside a string leaves the machine in `bad`, so a byte offset always lands on a character
//!   boundary and the two indices agree.
//! - Python's class attributes are trait methods (see [`crate::dialect`]); `_Renderer` is [`InklingRenderer`].
//! - `_INVOKE`/`_PARAM` carry backreferences (`\1`, `\3`), so they are `fancy_regex` (the `regex` crate has none).
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use std::sync::LazyLock;

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::output_parser::CodeTracker;
use crate::tool_calls::{decode_param, hold_back, tool_properties, Event, EventKind, ToolCall};

// ─── the dialect's markers (serve/models/inkling2.py:17-32) ──────────────────────────────────────────────────────

pub const HEADER: &str = "<|message_model|>";
pub const THINK: &str = "<|content_thinking|>";
pub const TEXT: &str = "<|content_text|>";
pub const TOOL_ERROR: &str = "<|content_tool_error|>";
pub const TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const END: &str = "<|end_message|>";
pub const END_TURN: &str = "<|content_model_end_sampling|>";
pub const IMAGE: &str = "<|content_image|>";
pub const IMAGE_PAD: &str = "<|unused_200054|>";

/// The dialect's own tokens: specials of its tokenizer and the literal tags it marks while a message renders.
pub const OWN_TOKENS: [&str; 16] = [
    "<|endoftext|>",
    "<|message_user|>",
    HEADER,
    "<|message_system|>",
    "<|message_tool|>",
    TEXT,
    IMAGE,
    END_TURN,
    THINK,
    END,
    TOOL_ERROR,
    "<|content_xml|>",
    "<|begin_of_text|>",
    TOOL_JSON,
    TOOL_TEXT,
    IMAGE_PAD,
];

/// The marks of the dialect's own tokens while a message is rendered.
pub const MARK0: u32 = 0xF2400;
/// The highest reasoning effort the template takes.
pub const MAX_EFFORT: f64 = 0.99;

/// A call object's own name, first key: `_NAME`. Python's `re.match` anchors at the start, so this is `^`-anchored.
static NAME_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r#"^\s*\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")"#).expect("compiles")
});
/// The `"args":` key of a call object: `_ARGS` (a search, not anchored).
static ARGS_RE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#""args"\s*:"#).expect("compiles"));

// ─── JsonPrefix (serve/output_parser.py:12-135) ──────────────────────────────────────────────────────────────────

/// The state of a [`JsonPrefix`] as it reads a JSON value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonState {
    Value,
    FirstKey,
    FirstValue,
    Key,
    Colon,
    After,
    Str,
    Escape,
    Unicode,
    Word,
    End,
    Bad,
}

/// A JSON value read as it streams. `safe` is the byte offset of the longest prefix read so far that text appended
/// after it closes into valid JSON without inventing a key or a value, and `closer` is that text. A dangling key,
/// colon or comma and a number or literal not yet ended are not such points. The value's own end is the last point.
pub struct JsonPrefix {
    stack: Vec<u8>, // the open containers, b'{' or b'['
    state: JsonState,
    key: bool,
    word: String,
    hex: u32,
    pos: usize,
    /// The byte offset of the safe point.
    pub safe: usize,
    /// The text that closes the value at `safe`.
    pub closer: String,
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-')
}

impl JsonPrefix {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            state: JsonState::Value,
            key: false,
            word: String::new(),
            hex: 0,
            pos: 0,
            safe: 0,
            closer: String::new(),
        }
    }

    fn mark(&mut self, at: usize, open_string: bool) {
        self.safe = at;
        let mut closer = String::new();
        if open_string {
            closer.push('"');
        }
        for &c in self.stack.iter().rev() {
            closer.push(if c == b'{' { '}' } else { ']' });
        }
        self.closer = closer;
    }

    fn after_value(&mut self, at: usize) {
        self.state = if self.stack.is_empty() {
            JsonState::End
        } else {
            JsonState::After
        };
        self.mark(at, false);
    }

    /// Read `text` (the bytes fed since the last call); updates `safe`/`closer`.
    pub fn feed(&mut self, text: &str) {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let base = self.pos;
        let mut i = 0usize;
        self.pos += n;
        while i < n && self.state != JsonState::End && self.state != JsonState::Bad {
            let c = bytes[i];
            match self.state {
                JsonState::Str => {
                    let mut j = i;
                    while j < n && bytes[j] != b'"' && bytes[j] != b'\\' {
                        j += 1;
                    }
                    if j > i {
                        i = j;
                        if !self.key {
                            self.mark(base + i, true);
                        }
                    } else if c == b'"' {
                        i += 1;
                        if self.key {
                            self.state = JsonState::Colon;
                        } else {
                            self.after_value(base + i);
                        }
                    } else {
                        self.state = JsonState::Escape;
                        i += 1;
                    }
                }
                JsonState::Escape => {
                    i += 1;
                    if c == b'u' {
                        self.state = JsonState::Unicode;
                        self.hex = 0;
                    } else if !matches!(c, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.state = JsonState::Bad;
                    } else {
                        self.state = JsonState::Str;
                        if !self.key {
                            self.mark(base + i, true);
                        }
                    }
                }
                JsonState::Unicode => {
                    if !c.is_ascii_hexdigit() {
                        self.state = JsonState::Bad;
                    } else {
                        i += 1;
                        self.hex += 1;
                        if self.hex == 4 {
                            self.state = JsonState::Str;
                            if !self.key {
                                self.mark(base + i, true);
                            }
                        }
                    }
                }
                JsonState::Word => {
                    let mut j = i;
                    while j < n && is_word_byte(bytes[j]) {
                        j += 1;
                    }
                    self.word.push_str(&text[i..j]);
                    i = j;
                    if i < n {
                        if serde_json::from_str::<Value>(&self.word).is_ok() {
                            self.after_value(base + i);
                        } else {
                            self.state = JsonState::Bad;
                        }
                    }
                }
                _ => {
                    // whitespace, then the structural states (value/first_value/first_key/key/colon/after)
                    if matches!(c, b' ' | b'\t' | b'\r' | b'\n') {
                        i += 1;
                        continue;
                    }
                    match self.state {
                        JsonState::Value | JsonState::FirstValue => {
                            if self.state == JsonState::FirstValue && c == b']' {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else if c == b'{' || c == b'[' {
                                self.stack.push(c);
                                self.state = if c == b'{' {
                                    JsonState::FirstKey
                                } else {
                                    JsonState::FirstValue
                                };
                                self.mark(base + i + 1, false);
                            } else if c == b'"' {
                                self.state = JsonState::Str;
                                self.key = false;
                                self.mark(base + i + 1, true);
                            } else if matches!(c, b'-' | b'0'..=b'9' | b't' | b'f' | b'n') {
                                self.state = JsonState::Word;
                                self.word.clear();
                                continue;
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                        JsonState::FirstKey | JsonState::Key => {
                            if self.state == JsonState::FirstKey && c == b'}' {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else if c == b'"' {
                                self.state = JsonState::Str;
                                self.key = true;
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                        JsonState::Colon => {
                            self.state = if c == b':' { JsonState::Value } else { JsonState::Bad };
                            i += 1;
                        }
                        _ => {
                            // after a value
                            let top = *self.stack.last().unwrap_or(&b'{');
                            if c == b',' {
                                self.state = if top == b'{' {
                                    JsonState::Key
                                } else {
                                    JsonState::Value
                                };
                            } else if c == (if top == b'{' { b'}' } else { b']' }) {
                                self.stack.pop();
                                self.after_value(base + i + 1);
                            } else {
                                self.state = JsonState::Bad;
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

// ─── the block structure of the model's text (_Blocks, serve/models/inkling2.py:35-274) ─────────────────────────

/// The state of [`Blocks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockState {
    /// A block may open.
    Between,
    Reasoning,
    Content,
    /// A tool call's name.
    Name,
    /// Its JSON.
    Call,
    /// The JSON of a call the request cannot make, passed on as text.
    LiteralCall,
}

/// The smallest index of any marker in `buf`, -1 when none is present.
fn min_find(buf: &str, markers: &[&str]) -> i64 {
    let mut best = -1i64;
    for m in markers {
        if let Some(i) = buf.find(m) {
            let i = i as i64;
            if best < 0 || i < best {
                best = i;
            }
        }
    }
    best
}

/// The block structure of the model's text. Text is held back while it may still be the start of a marker.
pub struct Blocks {
    state: BlockState,
    buf: String,
    stream_tools: bool,
    /// No tools offered (none in the request, or tool_choice "none"): no calls.
    calls: bool,
    call: Option<ToolCall>,
    /// The call's `{"name":...,"args":` prefix, once read.
    head: String,
    /// The call's JSON so far.
    raw: String,
    /// Characters of its arguments already streamed.
    streamed: usize,
    /// The arguments read: up to where they can be closed.
    json: JsonPrefix,
    /// Bytes of the arguments fed to it.
    fed: usize,
    /// Its "tool_start" sent (a call with no name in its header waits for its JSON's).
    started: bool,
}

impl Blocks {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let _ = thinking; // the block parser's state starts in "between"; thinking only seeds the first block's kind
        Self {
            state: BlockState::Between,
            buf: String::new(),
            stream_tools,
            calls: tools.is_some_and(|t| !t.is_empty()),
            call: None,
            head: String::new(),
            raw: String::new(),
            streamed: 0,
            json: JsonPrefix::new(),
            fed: 0,
            started: false,
        }
    }

    // ---- a block's text ----
    fn text(&mut self, out: &mut Vec<Event>, kind: EventKind) -> bool {
        let end = self.buf.find(END);
        // a header or a call marker before the block's end: the model opened the next block without closing this one
        let cut = min_find(&self.buf, &[HEADER, TOOL_JSON]);
        if cut >= 0 && (end.is_none() || cut < end.unwrap() as i64) {
            let cut = cut as usize;
            if cut > 0 {
                out.push(Event::with_call(kind, self.buf[..cut].to_string(), None));
            }
            self.buf = self.buf[cut..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        if let Some(end) = end {
            if end > 0 {
                out.push(Event::with_call(kind, self.buf[..end].to_string(), None));
            }
            self.buf = self.buf[end + END.len()..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        let keep = hold_back(&self.buf, &[END, HEADER, TOOL_JSON]);
        if self.buf.len() > keep {
            out.push(Event::with_call(
                kind,
                self.buf[..self.buf.len() - keep].to_string(),
                None,
            ));
            self.buf = self.buf[self.buf.len() - keep..].to_string();
        }
        false
    }

    fn between(&mut self, out: &mut Vec<Event>) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(END) {
            // the end of a block already closed
            self.buf = self.buf[END.len()..].to_string();
            return true;
        }
        if self.buf.starts_with(TOOL_JSON) {
            // a call with no header: its name is in its JSON
            self.open_call(out, "");
            self.buf = self.buf[TOOL_JSON.len()..].to_string();
            return true;
        }
        if !self.buf.starts_with(HEADER) {
            if [HEADER, TOOL_JSON, END].iter().any(|m| m.starts_with(&self.buf)) {
                return false; // a header, a call marker or an end still arriving
            }
            let stray = min_find(&self.buf, &[HEADER, TOOL_JSON, END]);
            let text = if stray < 0 {
                self.buf.clone()
            } else {
                self.buf[..stray as usize].to_string()
            };
            let keep = if stray >= 0 {
                0
            } else {
                hold_back(&text, &[HEADER, TOOL_JSON, END])
            };
            if text.len() > keep {
                // text outside a block: shown as it is
                out.push(Event::content(text[..text.len() - keep].to_string()));
            }
            self.buf = self.buf[text.len() - keep..].to_string();
            return stray >= 0;
        }
        let rest = self.buf[HEADER.len()..].to_string();
        if rest.starts_with(TOOL_JSON) {
            // a header with no name: the name is in the call's JSON
            self.open_call(out, "");
            self.buf = rest[TOOL_JSON.len()..].to_string();
            return true;
        }
        for (tag, state) in [
            (THINK, BlockState::Reasoning),
            (TEXT, BlockState::Content),
            (TOOL_ERROR, BlockState::Content),
            (TOOL_TEXT, BlockState::Content),
        ] {
            if rest.starts_with(tag) {
                self.buf = rest[tag.len()..].to_string();
                self.state = state;
                return true;
            }
            if tag.starts_with(&rest) {
                return false;
            }
        }
        if rest.starts_with("<|") {
            // another block's marker: not a call
            if [TOOL_JSON, END].iter().any(|t| t.starts_with(&rest)) {
                return false;
            }
            self.buf = rest.clone();
            self.state = BlockState::Content;
            return true;
        }
        self.buf = rest.clone();
        self.state = if self.calls { BlockState::Name } else { BlockState::Content };
        true
    }

    // ---- a tool call ----
    fn name(&mut self, out: &mut Vec<Event>) -> bool {
        let at = self.buf.find(TOOL_JSON);
        let end = self.buf.find(END);
        let hdr = self.buf.find(HEADER);
        // this block ended (or a new one opened) with no call: text
        let (cut, cut_is_end) = match (end, hdr) {
            (Some(e), Some(h)) => {
                if e <= h {
                    (e, true)
                } else {
                    (h, false)
                }
            }
            (Some(e), None) => (e, true),
            (None, Some(h)) => (h, false),
            (None, None) => (usize::MAX, false),
        };
        if cut != usize::MAX && (at.is_none() || cut < at.unwrap()) {
            if cut > 0 {
                out.push(Event::content(self.buf[..cut].to_string()));
            }
            let skip = if cut_is_end { END.len() } else { 0 };
            self.buf = self.buf[cut + skip..].to_string();
            self.state = BlockState::Between;
            return true;
        }
        let at = match at {
            Some(a) => a,
            None => return false,
        };
        let nm = self.buf[..at].trim().to_string();
        self.open_call(out, &nm);
        self.buf = self.buf[at + TOOL_JSON.len()..].to_string();
        true
    }

    fn open_call(&mut self, out: &mut Vec<Event>, name: &str) {
        if !self.calls {
            // the request offers no tools: the call is text, its marker and JSON as written
            out.push(Event::content(TOOL_JSON.to_string()));
            self.state = BlockState::LiteralCall;
            return;
        }
        self.call = Some(ToolCall::new(name.to_string(), Map::new()));
        self.state = BlockState::Call;
        self.head = String::new();
        self.raw = String::new();
        self.streamed = 0;
        self.started = false;
        self.json = JsonPrefix::new();
        self.fed = 0;
        self.start(out);
    }

    /// Sends "tool_start" once the call has a name: its header's, or the one its JSON opens with.
    fn start(&mut self, out: &mut Vec<Event>) {
        if self.started {
            return;
        }
        {
            let call = self.call.as_mut().expect("a call is open");
            if call.name.is_empty() {
                let caps = match NAME_RE.captures(&self.raw) {
                    Some(c) => c,
                    None => return,
                };
                let name_str = caps.get(1).expect("group").as_str();
                match serde_json::from_str::<String>(name_str) {
                    Ok(name) => call.name = name,
                    Err(_) => return,
                }
            }
        }
        if !self.stream_tools {
            return;
        }
        self.started = true;
        if let Some(call) = self.call.clone() {
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call)));
        }
    }

    /// The arguments' JSON text read so far, once the `{"name":...,"args":` prefix has passed.
    fn ensure_head(&mut self) -> bool {
        if !self.head.is_empty() {
            return true;
        }
        match ARGS_RE.find(&self.raw) {
            Some(m) => {
                self.head = self.raw[..m.end()].to_string();
                true
            }
            None => false,
        }
    }

    /// Streams the arguments up to where they can be closed into valid JSON.
    fn stream_args(&mut self, out: &mut Vec<Event>) {
        if !self.ensure_head() {
            return;
        }
        let head_len = self.head.len();
        let total = self.raw.len();
        let new_start = head_len + self.fed;
        if new_start < total {
            self.json.feed(&self.raw[new_start..total]);
        }
        self.fed = total - head_len;
        if self.started && self.json.safe > self.streamed {
            let piece = self.raw[head_len + self.streamed..head_len + self.json.safe].to_string();
            let call = self.call.clone();
            out.push(Event::with_call(EventKind::ToolArgs, piece, call));
            self.streamed = self.json.safe;
        }
    }

    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        let end = self.buf.find(END);
        let keep = if end.is_some() {
            0
        } else {
            hold_back(&self.buf, &[END])
        };
        let take = match end {
            Some(e) => self.buf[..e].to_string(),
            None => self.buf[..self.buf.len() - keep].to_string(),
        };
        self.buf = match end {
            Some(e) => self.buf[e + END.len()..].to_string(),
            None => self.buf[self.buf.len() - keep..].to_string(),
        };
        if self.state == BlockState::LiteralCall {
            if !take.is_empty() {
                out.push(Event::content(take));
            }
            if end.is_some() {
                self.state = BlockState::Between;
                return true;
            }
            return false;
        }
        self.raw.push_str(&take);
        self.start(out);
        self.stream_args(out);
        if end.is_none() {
            return false;
        }
        self.end_call(out);
        self.state = BlockState::Between;
        true
    }

    fn end_call(&mut self, out: &mut Vec<Event>) {
        let obj = serde_json::from_str::<Value>(&self.raw).ok();
        let obj_name = obj.as_ref().and_then(|o| o.get("name")).and_then(Value::as_str);
        let mut name = obj_name.unwrap_or("").to_string();
        if name.is_empty() {
            name = self.call.as_ref().map(|c| c.name.clone()).unwrap_or_default();
        }
        let mut args: Option<&Value> = obj.as_ref().and_then(|o| o.get("args"));
        if !args.is_some_and(Value::is_object) {
            args = None;
        }
        let obj_is_dict = obj.as_ref().is_some_and(Value::is_object);
        if name.is_empty() || (!self.call.as_ref().map(|c| c.name.is_empty()).unwrap_or(true) && !obj_is_dict) {
            // a marker whose JSON names no function: text
            out.push(Event::content(format!("{TOOL_JSON}{}", self.raw)));
            self.call = None;
            return;
        }
        let call_id = self.call.as_ref().map(|c| c.id.clone()).unwrap_or_default();
        if let Some(call) = self.call.as_mut() {
            call.name = name.clone();
        }
        if self.stream_tools {
            if !self.started {
                // the name came with the end: the call is told whole
                self.started = true;
                if let Some(call) = self.call.clone() {
                    out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call)));
                }
            }
            if self.streamed == 0 {
                // zero-arg call (no "args" key) or args never reached a safe prefix before end
                let args_value = args.cloned().unwrap_or_else(|| json!({}));
                let args_text = serde_json::to_string(&args_value).expect("serialises");
                if let Some(call) = self.call.clone() {
                    out.push(Event::with_call(EventKind::ToolArgs, args_text, Some(call)));
                }
            }
        }
        let arguments = match args {
            Some(Value::Object(map)) => map.clone(),
            _ => Map::new(),
        };
        out.push(Event::with_call(
            EventKind::ToolCall,
            String::new(),
            Some(ToolCall {
                name: name.clone(),
                arguments,
                id: call_id,
            }),
        ));
        self.call = None;
    }

    /// The call's JSON parses whole: a name and an object of arguments.
    fn whole(&self) -> bool {
        let obj = match serde_json::from_str::<Value>(&self.raw) {
            Ok(o) => o,
            Err(_) => return false,
        };
        let has_args = obj.get("args").is_some_and(Value::is_object);
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .is_some()
            || self.call.as_ref().map(|c| !c.name.is_empty()).unwrap_or(false);
        obj.is_object() && has_args && name
    }

    // ---- interface ----
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                BlockState::Between => self.between(&mut out),
                BlockState::Reasoning => self.text(&mut out, EventKind::Reasoning),
                BlockState::Content => self.text(&mut out, EventKind::Content),
                BlockState::Name => self.name(&mut out),
                BlockState::Call | BlockState::LiteralCall => self.call(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// End of generation: flush what is held. A call cut off mid-way gets no "tool_call", and the arguments it
    /// streamed are closed into valid JSON; text that was only the start of a marker is text.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        match self.state {
            BlockState::Call => {
                let pending = std::mem::take(&mut self.buf); // at most the start of an end marker: not the call's
                if self.whole() {
                    self.start(&mut out);
                    self.stream_args(&mut out);
                    self.end_call(&mut out);
                } else if self.stream_tools && self.call.is_some() && self.started {
                    self.stream_args(&mut out);
                    let close = if self.streamed > 0 {
                        self.json.closer.clone()
                    } else {
                        "{}".to_string()
                    };
                    if !close.is_empty() {
                        if let Some(call) = self.call.clone() {
                            out.push(Event::with_call(EventKind::ToolArgs, close, Some(call)));
                        }
                    }
                } else if self
                    .call
                    .as_ref()
                    .map(|c| c.name.is_empty())
                    .unwrap_or(true)
                    && !self.started
                {
                    out.push(Event::content(format!("{TOOL_JSON}{}{pending}", self.raw)));
                }
                self.call = None;
            }
            BlockState::Name => {
                if !self.buf.trim().is_empty() {
                    out.push(Event::content(std::mem::take(&mut self.buf)));
                }
            }
            _ => {
                if !self.buf.is_empty() && self.buf != HEADER {
                    let kind = if self.state == BlockState::Reasoning {
                        EventKind::Reasoning
                    } else {
                        EventKind::Content
                    };
                    let text = if let Some(rest) = self.buf.strip_prefix(HEADER) {
                        rest.to_string()
                    } else {
                        std::mem::take(&mut self.buf)
                    };
                    out.push(Event::with_call(kind, text, None));
                }
            }
        }
        self.buf = String::new();
        out
    }
}

// ─── calls written as XML (serve/models/inkling2.py:277-545) ─────────────────────────────────────────────────────

/// The openers that begin text which may be a call.
const XML_OPENERS: [&str; 5] = ["<tool_call>", "<function_calls>", "<invoke name=", "<functions.", "{"];

/// `<invoke name="NAME">`: a backreference, so `fancy_regex`.
static INVOKE_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r#"^<invoke\s+name=(["'])([^"'<>]*)\1\s*>"#).expect("compiles")
});
/// `<parameter name="KEY" string="true|false">`: backreferences, so `fancy_regex`.
static PARAM_RE: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(r#"^<parameter\s+name=(["'])([^"'<>]*)\1(?:\s+string=(["'])(true|false)\3)?\s*>"#)
        .expect("compiles")
});
/// `<functions.edit_file>`: the XML form with the tool in the tag.
static FUNCTION_RE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<functions\.([^"'<>\s]+)>"#).expect("compiles"));

/// `pos` moved past the whitespace there.
fn skip(s: &str, pos: usize) -> usize {
    let mut j = pos;
    let bytes = s.as_bytes();
    while j < bytes.len() && matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n') {
        j += 1;
    }
    j
}

/// Whether `s` (JSON that does not parse yet) may still become JSON: a string or a bracket is still open.
fn json_may_grow(s: &str) -> bool {
    let mut depth: i32 = 0;
    let mut quote = false;
    let mut esc = false;
    for ch in s.chars() {
        if quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                quote = false;
            }
        } else if ch == '"' {
            quote = true;
        } else if matches!(ch, '{' | '[' | '(') {
            depth += 1;
        } else if matches!(ch, '}' | ']' | ')') {
            depth -= 1;
        }
    }
    quote || depth > 0
}

/// The result of [`parse_xml`] / [`params`] / [`json_call`]: a value plus a consumed offset, a "may still grow", or
/// a "no". Python returns `(value, pos)` / `(MORE[, ">"])` / `(NO,)`; the `MORE` flag carries the `>` wait.
enum Parsed<T> {
    Ok((T, usize)),
    More { wait_gt: bool },
    No,
}

/// A parsed XML call: a name with either `<parameter>` values or a JSON argument object.
struct XmlCall {
    name: String,
    args: XmlArgs,
}

enum XmlArgs {
    Params(Vec<(String, String, Option<String>)>),
    Value(Value),
}

/// Where the JSON value at the start of `s` ends (a byte offset).
fn value_end(s: &str) -> usize {
    // Re-parse a prefix to find the value's extent: grow until it no longer parses as a standalone value is wrong;
    // instead use a streaming scan. The simplest faithful approach: try prefixes from the full length down.
    let bytes = s.as_bytes();
    let mut depth: i32 = 0;
    let mut quote = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if quote {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                quote = false;
                if depth == 0 {
                    return i + 1; // a top-level string ends here
                }
            }
        } else if b == b'"' {
            quote = true;
            depth += 1;
        } else if matches!(b, b'{' | b'[') {
            depth += 1;
        } else if matches!(b, b'}' | b']') {
            depth -= 1;
            if depth == 0 {
                return i + 1;
            }
        } else if depth == 0 && (b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' || b == b',' ) {
            // a bare value (number/literal) ended by a delimiter
            return i;
        }
    }
    s.len()
}

/// The call written as a JSON object at the start of `s`.
fn json_call(s: &str, tools: &IndexMap<String, Value>, final_: bool) -> Parsed<XmlCall> {
    let _ = final_; // a JSON call is whole or it grows; the end of the text changes nothing here
    let value = match serde_json::from_str::<Value>(s) {
        Ok(value) => value,
        Err(_) => {
            // more text may still complete it: no closing bracket yet, or a string/bracket is open
            if (!s.contains('}') && !s.contains(']')) || json_may_grow(s) {
                return Parsed::More { wait_gt: false };
            }
            return Parsed::No;
        }
    };
    let value = match value {
        Value::Object(_) => value,
        _ => return Parsed::No,
    };
    let name = value.get("name").and_then(Value::as_str);
    let args = value.get("arguments").or_else(|| value.get("args"));
    if let (Some(name), Some(args)) = (name, args) {
        if args.is_object() && tools.contains_key(name) {
            let end = value_end(s);
            return Parsed::Ok((
                XmlCall {
                    name: name.to_string(),
                    args: XmlArgs::Value(args.clone()),
                },
                end,
            ));
        }
    }
    Parsed::No
}

/// The `<parameter name=...>` values up to `close` (which is consumed).
fn params(s: &str, pos: usize, close: &str, final_: bool) -> Parsed<Vec<(String, String, Option<String>)>> {
    let mut params: Vec<(String, String, Option<String>)> = Vec::new();
    let mut pos = pos;
    loop {
        pos = skip(s, pos);
        if s[pos..].starts_with(close) {
            return Parsed::Ok((params, pos + close.len()));
        }
        if close.starts_with(&s[pos..]) {
            return if final_ { Parsed::No } else { Parsed::More { wait_gt: false } };
        }
        let rest = &s[pos..];
        let caps = match PARAM_RE.captures(rest) {
            Ok(Some(c)) => c,
            _ => {
                // _open_tag: a match, else MORE while it may still arrive, else NO
                let head = "<parameter name=";
                let wait_more = head.starts_with(rest)
                    || (rest.starts_with(head) && !rest.contains('>') && rest.len() < 400);
                return if final_ || !wait_more {
                    Parsed::No
                } else {
                    Parsed::More { wait_gt: false }
                };
            }
        };
        let key = caps.get(2).expect("key").as_str().to_string();
        let flag = caps.get(4).map(|m| m.as_str().to_string());
        let start = pos + caps.get(0).expect("m").end();
        let mut at = start;
        let end_at;
        loop {
            // a close counts when a parameter or the close of the call follows it
            match s[at..].find("</parameter>") {
                None => {
                    return if final_ {
                        Parsed::No
                    } else {
                        Parsed::More { wait_gt: false }
                    }
                }
                Some(off) => {
                    let i = at + off;
                    let tail_start = skip(s, i + "</parameter>".len());
                    let tail = &s[tail_start..];
                    if tail.starts_with("<parameter ") || tail.starts_with(close) {
                        end_at = i;
                        break;
                    }
                    if tail.is_empty() {
                        return if final_ {
                            Parsed::No
                        } else {
                            Parsed::More { wait_gt: false }
                        };
                    }
                    if "<parameter ".starts_with(tail) || close.starts_with(tail) {
                        return if final_ {
                            Parsed::No
                        } else {
                            Parsed::More { wait_gt: false }
                        };
                    }
                    at = i + 1; // quoted inside the value
                }
            }
        }
        params.push((key, s[start..end_at].to_string(), flag));
        pos = end_at + "</parameter>".len();
    }
}

/// The calls written at the start of `s` (which begins with an opener).
fn parse_xml(s: &str, tools: &IndexMap<String, Value>, final_: bool) -> Parsed<Vec<XmlCall>> {
    let mut pos = 0usize;
    let mut wrap: Vec<&str> = Vec::new();
    let mut calls: Vec<XmlCall> = Vec::new();
    for tag in ["<tool_call>", "<function_calls>"] {
        if s[pos..].starts_with(tag) {
            wrap.push(tag);
            pos = skip(s, pos + tag.len());
        } else if tag.starts_with(&s[pos..]) {
            return if final_ { Parsed::No } else { Parsed::More { wait_gt: false } };
        }
    }
    loop {
        if s[pos..].starts_with('{') {
            // a call written as JSON
            let r = json_call(&s[pos..], tools, final_);
            match r {
                Parsed::Ok((call, end)) => {
                    calls.push(call);
                    pos = skip(s, pos + end);
                    if pos >= s.len() {
                        if !final_ {
                            return Parsed::More { wait_gt: false };
                        }
                        break;
                    }
                    continue;
                }
                Parsed::More { .. } => return Parsed::More { wait_gt: false },
                Parsed::No => {
                    if !calls.is_empty() {
                        break;
                    }
                    return Parsed::No;
                }
            }
        }
        let rest = &s[pos..];
        let head = "<invoke name=";
        let (name, at, close): (String, usize, String) = match INVOKE_RE.captures(rest) {
            Ok(Some(caps)) => {
                let name = caps.get(2).expect("name").as_str().to_string();
                (name, pos + caps.get(0).expect("m").end(), "</invoke>".to_string())
            }
            _ => {
                match FUNCTION_RE.captures(rest) {
                    Some(caps) => {
                        let name = caps.get(1).expect("name").as_str().to_string();
                        let close = format!("</functions.{name}>");
                        (name, pos + caps.get(0).expect("m").end(), close)
                    }
                    None => {
                        // _open_tag returned NO; try _function_wait
                        let wait = function_wait(rest);
                        if !calls.is_empty() {
                            if wait && !final_ {
                                return Parsed::More { wait_gt: true };
                            }
                            break;
                        }
                        return if final_ {
                            Parsed::No
                        } else if wait {
                            Parsed::More { wait_gt: true }
                        } else {
                            Parsed::No
                        };
                    }
                }
            }
        };
        let _ = head;
        if !tools.contains_key(&name) {
            return Parsed::No;
        }
        let r = params(s, at, &close, final_);
        let (plist, new_pos) = match r {
            Parsed::Ok((p, np)) => (p, np),
            other => return other.map_no(),
        };
        calls.push(XmlCall {
            name,
            args: XmlArgs::Params(plist),
        });
        pos = skip(s, new_pos);
        if pos >= s.len() {
            if !final_ {
                return Parsed::More { wait_gt: false };
            }
            break;
        }
    }
    for tag in wrap.iter().rev() {
        let close = tag.replacen('<', "</", 1);
        let rest = &s[pos..];
        if rest.starts_with(&close) {
            pos = skip(s, pos + close.len());
        } else if close.starts_with(rest) && !final_ {
            return Parsed::More { wait_gt: false };
        }
        // a wrapper left open: the calls inside it are whole, taken as they are
    }
    Parsed::Ok((calls, pos))
}

impl<T> Parsed<T> {
    fn map_no<U>(self) -> Parsed<U> {
        match self {
            Parsed::Ok(..) => unreachable!("a params Ok is handled before map_no"),
            Parsed::More { wait_gt } => Parsed::More { wait_gt },
            Parsed::No => Parsed::No,
        }
    }
}

/// NO when `rest` cannot open a `<functions.name>`, MORE while it may still arrive.
fn function_wait(rest: &str) -> bool {
    if rest.starts_with("<functions.") && !rest.contains('>') && rest.len() < 400 {
        return true;
    }
    "<functions.".starts_with(rest)
}

/// Turns the XML-written calls in the answer text into call events; every other text goes on as it came.
pub struct XmlCalls {
    tools: IndexMap<String, Value>,
    stream_tools: bool,
    buf: String,
    /// buf starts (after whitespace) with an opener that begins a call's text.
    pend: bool,
    /// inside a parameter value: nothing can change until a closing '>' arrives.
    wait_gt: bool,
    /// a call just ended: the whitespace after it is dropped.
    lead: bool,
    tracker: CodeTracker,
}

impl XmlCalls {
    pub fn new(tools: IndexMap<String, Value>, stream_tools: bool) -> Self {
        let mut tracker = CodeTracker::new();
        tracker.reset_track(false);
        Self {
            tools,
            stream_tools,
            buf: String::new(),
            pend: false,
            wait_gt: false,
            lead: false,
            tracker,
        }
    }

    fn call(&mut self, name: &str, args: XmlArgs) -> Vec<Event> {
        let arguments: Map<String, Value> = match args {
            XmlArgs::Value(value) => value.as_object().cloned().unwrap_or_default(),
            XmlArgs::Params(plist) => {
                let props = tool_properties(self.tools.get(name));
                let mut map = Map::new();
                for (key, text, flag) in plist {
                    match flag.as_deref() {
                        Some("true") => {
                            map.insert(key, Value::String(text));
                        }
                        Some("false") => {
                            map.insert(key, serde_json::from_str::<Value>(&text).unwrap_or(Value::String(text)));
                        }
                        _ => {
                            let schema = props.get(&key);
                            map.insert(key, decode_param(&text, schema));
                        }
                    }
                }
                map
            }
        };
        let call = ToolCall::new(name.to_string(), arguments);
        let mut out = Vec::new();
        if self.stream_tools {
            let args_text = serde_json::to_string(&Value::Object(call.arguments.clone())).expect("serialises");
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
            out.push(Event::with_call(EventKind::ToolArgs, args_text, Some(call.clone())));
        }
        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
        out
    }

    fn content(&mut self, out: &mut Vec<Event>, t: &str) {
        if !t.is_empty() {
            self.tracker.track(t);
            out.push(Event::content(t.to_string()));
        }
    }

    pub fn push(&mut self, text: &str, final_: bool) -> Vec<Event> {
        if self.pend && self.wait_gt && !final_ && !text.contains('>') {
            // inside a parameter value: wait for '>'
            self.buf.push_str(text);
            return Vec::new();
        }
        self.buf.push_str(text);
        let mut out: Vec<Event> = Vec::new();
        while !self.buf.is_empty() {
            if self.lead && !self.pend {
                self.buf = self.buf.trim_start().to_string();
                self.lead = self.buf.is_empty();
                if self.buf.is_empty() {
                    break;
                }
            }
            if !self.pend {
                // the opener with the smallest index
                let mut found: Option<(usize, &str)> = None;
                for op in XML_OPENERS {
                    if let Some(i) = self.buf.find(op) {
                        if found.is_none_or(|(j, _)| i < j) {
                            found = Some((i, op));
                        }
                    }
                }
                let (i, op) = match found {
                    Some(f) => f,
                    None => {
                        // a call drops the whitespace before it
                        let hb = hold_back(&self.buf, &XML_OPENERS);
                        let head = &self.buf[..self.buf.len() - hb];
                        let keep = head.trim_end().len();
                        let t = self.buf[..keep].to_string();
                        self.content(&mut out, &t);
                        self.buf = self.buf[keep..].to_string();
                        break;
                    }
                };
                let snap = self.tracker.snap();
                self.tracker.track(&self.buf[..i]);
                let quoted = self.tracker.in_code(true);
                self.tracker.restore(&snap);
                if quoted {
                    // an example in code (a fence or backticks) is text
                    let t = self.buf[..i + op.len()].to_string();
                    self.content(&mut out, &t);
                    self.buf = self.buf[i + op.len()..].to_string();
                    continue;
                }
                let cut = self.buf[..i].trim_end().len();
                let t = self.buf[..cut].to_string();
                self.content(&mut out, &t);
                self.buf = self.buf[cut..].to_string();
                self.pend = true;
                self.wait_gt = false;
            }
            let body = self.buf.trim_start();
            let ws = self.buf.len() - body.len();
            let r = parse_xml(body, &self.tools, final_);
            match r {
                Parsed::More { wait_gt } => {
                    self.wait_gt = wait_gt;
                    break;
                }
                Parsed::No => {
                    self.pend = false;
                    self.wait_gt = false;
                    // text after all: the whitespace and the opener
                    let opener = XML_OPENERS.iter().find(|o| body.starts_with(**o)).copied().unwrap();
                    let take = ws + opener.len();
                    let t = self.buf[..take].to_string();
                    self.content(&mut out, &t);
                    self.buf = self.buf[take..].to_string();
                    continue;
                }
                Parsed::Ok((calls, consumed)) => {
                    self.pend = false;
                    self.wait_gt = false;
                    let rest = body[consumed..].to_string();
                    for call in calls {
                        out.extend(self.call(&call.name, call.args));
                    }
                    self.buf = rest;
                    self.lead = true;
                    self.tracker.reset_track(false);
                }
            }
        }
        if final_ && !self.buf.is_empty() {
            let t = self.buf.clone();
            self.content(&mut out, &t);
            self.buf = String::new();
            self.pend = false;
            self.wait_gt = false;
        }
        out
    }
}

// ─── Inkling2Parser (serve/models/inkling2.py:548-576) ───────────────────────────────────────────────────────────

/// The block parser, and the XML-written calls of the answer text read as calls when the request offers tools. A
/// request that offers none (tool_choice "none" offers none) gets no calls in either notation.
pub struct Inkling2Parser {
    blocks: Blocks,
    xml: Option<XmlCalls>,
}

impl crate::output_parser::ReplyParserState for Inkling2Parser {
    fn state(&self) -> &'static str {
        match self.blocks.state {
            BlockState::Between => "between",
            BlockState::Reasoning => "reasoning",
            BlockState::Content => "content",
            BlockState::Name => "name",
            BlockState::Call => "call",
            BlockState::LiteralCall => "literal_call",
        }
    }
}

impl crate::output_parser::Parser for Inkling2Parser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // Inherent methods shadow trait methods of the same name, so this is the inherent `feed`.
        self.feed(delta)
    }
    fn finish(&mut self, _capped: bool) -> Vec<Event> {
        // Python's `finish()` takes no capped flag; the trait's `capped` is ignored.
        self.finish()
    }
    fn buf(&self) -> &str {
        &self.blocks.buf
    }
    fn is_base(&self) -> bool {
        // Python: `Inkling2Parser(_Blocks)` — standalone, not an OutputParser subclass.
        false
    }
}

impl Inkling2Parser {
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let mut names = IndexMap::new();
        for t in tools.unwrap_or(&[]) {
            if let Some(name) = t.get("name").and_then(Value::as_str) {
                if !name.is_empty() {
                    names.insert(name.to_string(), t.clone());
                }
            }
        }
        let xml = if names.is_empty() {
            None
        } else {
            Some(XmlCalls::new(names, stream_tools))
        };
        Self {
            blocks: Blocks::new(thinking, tools, stream_tools),
            xml,
        }
    }

    fn through(&mut self, events: Vec<Event>, final_: bool) -> Vec<Event> {
        let xml = match self.xml.as_mut() {
            Some(xml) => xml,
            None => return events,
        };
        let mut out: Vec<Event> = Vec::new();
        for mut e in events {
            if e.kind == EventKind::Content {
                let text = std::mem::take(&mut e.text);
                out.extend(xml.push(&text, false));
            } else {
                // another kind of event ends the text before it
                out.extend(xml.push("", true));
                out.push(e);
            }
        }
        if final_ {
            out.extend(xml.push("", true));
        }
        out
    }

    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let events = self.blocks.feed(delta);
        self.through(events, false)
    }

    pub fn finish(&mut self) -> Vec<Event> {
        let events = self.blocks.finish();
        self.through(events, true)
    }
}

// ─── the renderer (serve/models/inkling2.py:579-600) ─────────────────────────────────────────────────────────────

/// The pack's template, each tool result named after its call so its header names the tool: the server orders a
/// turn's results by their calls (when their ids allow it) and drops the ids, so the n-th result of a run answers the
/// turn's n-th call.
pub struct InklingRenderer {
    inner: ChatTemplate,
    #[allow(dead_code)]
    source: String,
}

impl InklingRenderer {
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
                let has_name = m.get("name").and_then(Value::as_str).is_some_and(|s| !s.is_empty());
                let has_id = m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty());
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                if !has_name && !has_id && n < calls.len() {
                    let name = calls[n]
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(name) = name.filter(|s| !s.is_empty()) {
                        m2.insert("name".to_string(), Value::String(name));
                    }
                }
                out.push(Value::Object(m2));
                n += 1;
            } else {
                calls = if role == Some("assistant") {
                    m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default()
                } else {
                    Vec::new()
                };
                n = 0;
                out.push(m.clone());
            }
        }
        self.inner
            .render(&Value::Array(out), tools, add_generation_prompt, kwargs)
    }
}

// ─── the tokenizer (serve/tests/test_inkling2_dialect.py:23-25) ──────────────────────────────────────────────────

/// One id per byte, and the dialect's tokens as specials: Python's `InkTokenizer(ByteTokenizer)`.
#[derive(Default)]
pub struct InkTokenizer;

impl InkTokenizer {
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        crate::text::byte_encode(text, parse_special, &[], &OWN_TOKENS)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        // Python's `ByteTokenizer.decode`: an id >= 256 is the special's UTF-8, an id < 256 is the single
        // byte `t`; the concatenation is UTF-8 decoded with invalid bytes replaced.
        let mut raw: Vec<u8> = Vec::new();
        for &t in ids {
            if t >= 256 {
                if let Some(s) = OWN_TOKENS.get((t - 256) as usize) {
                    raw.extend_from_slice(s.as_bytes());
                }
            } else {
                raw.push(t as u8);
            }
        }
        String::from_utf8_lossy(&raw).into_owned()
    }
}

// ─── the dialect (serve/models/inkling2.py:603-649) ──────────────────────────────────────────────────────────────

/// The Inkling 2 dialect.
#[derive(Default)]
pub struct Inkling2;

impl Inkling2 {
    pub fn new() -> Self {
        Self
    }

    /// Python's `Inkling2.template`: the model's Jinja chat template.
    pub fn template(&self, source: &str) -> Result<InklingRenderer, TemplateRequestError> {
        InklingRenderer::new(source)
    }

    /// Python's `Inkling2.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Inkling2Parser {
        Inkling2Parser::new(thinking, tools, stream_tools)
    }
}

impl Dialect for Inkling2 {
    /// Python's `Inkling2.parser`: the Inkling 2 reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(Inkling2Parser::new(thinking, tools, stream_tools))
    }

    fn name(&self) -> &'static str {
        "inkling2"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[END_TURN]
    }

    fn reasoning_close(&self) -> &'static str {
        END // a thinking block closes with its own end; the model opens the next block
    }

    fn answer_lead(&self) -> &'static str {
        HEADER // after a forced close, open the model turn; model picks text or tool call (#588)
    }

    fn reasoning_ban(&self) -> &'static str {
        THINK // ban <|content_thinking|> for the rest of the request so it cannot reopen thinking
    }

    fn call_newlines(&self) -> usize {
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        IMAGE
    }

    fn in_engine_vision(&self) -> bool {
        true // the engine's encoder reads the picture at its own size: no sidecar
    }

    fn thinks_in_blocks(&self) -> bool {
        true // the grammar guard lets its thinking blocks through, unless thinking is off
    }

    fn minimal_effort(&self) -> bool {
        true // the template's effort map has minimal (0.1)
    }

    fn none_effort(&self) -> bool {
        true // its none level (0.0) still opens a short thinking block: the level, not a ban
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
        // The frontend's level as the template takes it: the level names are the template's own; a number from 1 to
        // 100 is that many hundredths, at most 0.99. Python's `isinstance(level, int)` admits a JSON bool too.
        let as_int = level
            .as_i64()
            .or_else(|| level.as_u64().map(|u| u as i64))
            .or_else(|| level.as_bool().map(|b| i64::from(b)));
        if let Some(i) = as_int {
            let v = (i as f64) / 100.0;
            return Ok(json!(v.min(MAX_EFFORT)));
        }
        Ok(level.clone())
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        let mut out = kwargs.clone();
        // Python: `if out.pop("enable_thinking", True) is False: out["reasoning_effort"] = "none"`
        let enable_thinking = out
            .shift_remove("enable_thinking")
            .unwrap_or(Value::Bool(true));
        if enable_thinking == Value::Bool(false) {
            out.insert("reasoning_effort".to_string(), Value::String("none".to_string()));
        }
        // the template keeps every message's reasoning_content
        out.shift_remove("preserve_reasoning");
        out
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, tok) in OWN_TOKENS.iter().enumerate() {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the marks stay inside the private-use plane")
                .to_string();
            tags.insert((*tok).to_string(), mark);
        }
        let mut out: Vec<(String, String)> = tags.into_iter().collect();
        out.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        out
    }

    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            None => HEADER.to_string(),
            Some(name) => format!(
                "{HEADER}{name}{TOOL_JSON}{{\"name\":{},\"args\":",
                serde_json::to_string(name).expect("a string serialises")
            ),
        }
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        let _ = (times, rows); // the model reads no video
        String::new()
    }
}

// ─── tests (serve/tests/test_inkling2_dialect.py) ─────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The model's official Jinja chat template (`serve/tests/fixtures/inkling2_chat_template.jinja`).
    const OFFICIAL: &str = include_str!("../../serve/tests/fixtures/inkling2_chat_template.jinja");
    /// The golden corpus the template must reproduce (`serve/tests/fixtures/inkling2_golden.json`).
    const GOLDEN: &str = include_str!("../../serve/tests/fixtures/inkling2_golden.json");

    /// Python's `EFFORT`: the template's effort system message, with the rendered level in place of `{}`.
    fn effort(text: &str) -> String {
        format!("<|message_system|><|content_text|>Thinking effort level: {text}<|end_message|>")
    }

    /// What follows the effort message in every Controls case: the user's turn (Python's `self.tail`).
    const TAIL: &str = "<|message_user|><|content_text|>hi<|end_message|>";

    /// Python's `self.msgs`.
    fn user() -> Value {
        json!({"role": "user", "content": "hi"})
    }

    /// Python's `service().render_prompt(messages, tools, kwargs)`. Inkling 2 has no `effort_end` and an empty
    /// `effort_turn`, so `render_prompt` collapses to `template.render(messages, tools, **template_args(kwargs))`
    /// — `template_args` being `minimal_off` + `effort_level` + `template_kwargs`, and `add_generation_prompt`
    /// defaulting to true. Inkling 2's `minimal_off` is a no-op: the template has a minimal level (0.1), so
    /// `render_prompt` never turns `minimal` into thinking off (serve/service_prompt.py:43-48, 102-117).
    fn render_prompt(
        messages: Value,
        tools: Option<Value>,
        kwargs: Map<String, Value>,
    ) -> Result<String, String> {
        let renderer = Inkling2::new().template(OFFICIAL).map_err(|e| e.message)?;
        let d = Inkling2::new();
        let mut kwargs = kwargs;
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

    // ─── Reference: the template under the server's Jinja settings ─────────────────────────────

    /// Python's `Reference.test_the_corpus`: every corpus case renders exactly as transformers did.
    #[test]
    fn test_the_corpus() {
        let golden: Map<String, Value> = serde_json::from_str(GOLDEN).unwrap();
        let renderer = Inkling2::new().template(OFFICIAL).expect("the official fixture loads");
        for (name, case) in golden {
            let messages = case.get("messages").cloned().expect("messages");
            let tools = match case.get("tools") {
                Some(t) if !t.is_null() => Some(t.clone()),
                _ => None,
            };
            let kwargs = case
                .get("kwargs")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let want = case.get("text").and_then(Value::as_str).expect("text");
            let got = renderer
                .render(&messages, tools.as_ref(), true, &kwargs)
                .expect("renders");
            assert_eq!(got, want, "case {name}");
        }
    }

    /// Python's `Reference.test_the_server_messages_name_the_tool_of_a_result`.
    #[test]
    fn test_the_server_messages_name_the_tool_of_a_result() {
        let golden: Map<String, Value> = serde_json::from_str(GOLDEN).unwrap();
        let case = &golden["tool_round"];
        // A client sends tool-call arguments as a JSON string; `openai_to_messages` parses it back.
        let mut messages = Vec::new();
        for m in case["messages"].as_array().unwrap() {
            let mut m = m.as_object().cloned().unwrap();
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array).cloned() {
                let mut new_calls = Vec::new();
                for c in calls {
                    let mut c = c.as_object().cloned().unwrap();
                    let mut function = c["function"].as_object().cloned().unwrap();
                    let args = serde_json::to_string(&function["arguments"]).unwrap();
                    function.insert("arguments".to_string(), Value::String(args));
                    c.insert("function".to_string(), Value::Object(function));
                    new_calls.push(Value::Object(c));
                }
                m.insert("tool_calls".to_string(), Value::Array(new_calls));
            }
            messages.push(Value::Object(m));
        }
        let body = json!({"messages": messages, "tools": case["tools"]});
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
        let kwargs = kwargs.as_object().cloned().unwrap_or_default();
        let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
        assert_eq!(prompt, case["text"].as_str().unwrap());
    }

    /// Python's `Reference.test_the_registry`.
    #[test]
    fn test_the_registry() {
        let d = crate::dialect::dialect_for(Some("inkling2"), None, None).unwrap();
        assert_eq!(d.name(), "inkling2");
    }

    // ─── Controls: the effort and thinking switches mapped to the template's ───────────────────

    /// Python's `Controls.test_the_default_is_high`.
    #[test]
    fn test_the_default_is_high() {
        let got = render_prompt(json!([user()]), None, Map::new()).unwrap();
        assert_eq!(got, format!("{}{TAIL}", effort("0.9")));
    }

    /// Python's `Controls.test_the_levels_are_the_templates`.
    #[test]
    fn test_the_levels_are_the_templates() {
        for (level, text) in [("low", "0.2"), ("medium", "0.7"), ("high", "0.9"), ("max", "0.99")] {
            let mut kw = Map::new();
            kw.insert("reasoning_effort".to_string(), json!(level));
            let got = render_prompt(json!([user()]), None, kw).unwrap();
            assert_eq!(got, format!("{}{TAIL}", effort(text)), "{level}");
        }
    }

    /// Python's `Controls.test_minimal_is_the_templates`.
    #[test]
    fn test_minimal_is_the_templates() {
        let mut kw = Map::new();
        kw.insert("reasoning_effort".to_string(), json!("minimal"));
        let got = render_prompt(json!([user()]), None, kw).unwrap();
        assert_eq!(got, format!("{}{TAIL}", effort("0.1")));
        // Python asserts `svc.thinking_kwargs(kwargs) == {"reasoning_effort": "minimal"}`. The test service
        // names no default effort, so `thinking_kwargs` is the identity (serve/service_prompt.py:160-166) —
        // what it returns is what `openai_to_messages` produced.
        let req = json!({"messages": [user()], "reasoning_effort": "minimal"});
        let (_msgs, _tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
        let want: Map<String, Value> = serde_json::from_str(r#"{"reasoning_effort": "minimal"}"#).unwrap();
        assert_eq!(kwargs.as_object().unwrap(), &want);
    }

    /// Python's `Controls.test_the_prompt_is_not_prefilled_when_thinking_is_off`.
    #[test]
    fn test_the_prompt_is_not_prefilled_when_thinking_is_off() {
        let mut kw = Map::new();
        kw.insert("enable_thinking".to_string(), json!(false));
        let got = render_prompt(json!([user()]), None, kw).unwrap();
        assert!(got.ends_with(TAIL));
    }

    /// Python's `Controls.test_off_is_the_lowest_effort`.
    #[test]
    fn test_off_is_the_lowest_effort() {
        let mut kw = Map::new();
        kw.insert("enable_thinking".to_string(), json!(false));
        let got = render_prompt(json!([user()]), None, kw).unwrap();
        assert_eq!(got, format!("{}{TAIL}", effort("0")));
    }

    /// Python's `Controls.test_a_number_is_hundredths`.
    #[test]
    fn test_a_number_is_hundredths() {
        for (n, text) in [(50i64, "0.5"), (100, "0.99")] {
            let mut kw = Map::new();
            kw.insert("reasoning_effort".to_string(), json!(n));
            let got = render_prompt(json!([user()]), None, kw).unwrap();
            assert_eq!(got, format!("{}{TAIL}", effort(text)), "{n}");
        }
    }

    /// Python's `Controls.test_the_frontend_spellings`: each client spelling of a thinking level reaches the
    /// template's effort message through the frontend.
    #[test]
    fn test_the_frontend_spellings() {
        let cases: [(Value, &str); 6] = [
            (json!({"reasoning_effort": "none"}), "0"),
            (json!({"reasoning_effort": "xhigh"}), "0.99"),
            (json!({"reasoning_effort": "low"}), "0.2"),
            (json!({"reasoning_budget": 0}), "0"),
            (json!({"chat_template_kwargs": {"enable_thinking": false}}), "0"),
            (json!({}), "0.9"),
        ];
        for (body, want) in cases {
            let mut req = json!({"messages": [user()]});
            for (k, v) in body.as_object().unwrap() {
                req.as_object_mut().unwrap().insert(k.clone(), v.clone());
            }
            let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&req, false).unwrap();
            let kwargs = kwargs.as_object().cloned().unwrap_or_default();
            let prompt = render_prompt(Value::Array(msgs), tools, kwargs).unwrap();
            let needle = format!("Thinking effort level: {want}<");
            assert!(prompt.contains(&needle), "{body} did not render {needle:?}");
        }
    }

    // ─── Parse: the reply's blocks parsed into reasoning, content and tool calls ────────────────

    /// Python's `OFFERED`: the tools the calls below name.
    fn offered() -> Vec<Value> {
        vec![
            json!({"name": "search"}),
            json!({"name": "get_weather"}),
            json!({"name": "f"}),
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
                        out.push(Merged::Call(c.name.clone(), Value::Object(c.arguments.clone())));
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

    /// Python's `parse(text, chunk=None, tools=OFFERED)`: `Inkling2Parser(tools=tools)` (thinking and
    /// stream_tools default to true) fed whole or in `chunk`-sized pieces, then finished.
    fn parse(text: &str, chunk: Option<usize>) -> Vec<Event> {
        parse_tools(text, chunk, Some(offered()))
    }

    fn parse_tools(text: &str, chunk: Option<usize>, tools: Option<Vec<Value>>) -> Vec<Event> {
        let mut parser = Inkling2Parser::new(true, tools.as_deref(), true);
        let mut events = Vec::new();
        match chunk {
            None => events.extend(parser.feed(text)),
            Some(size) => {
                let chars: Vec<char> = text.chars().collect();
                let mut i = 0;
                while i < chars.len() {
                    let end = (i + size).min(chars.len());
                    let piece: String = chars[i..end].iter().collect();
                    events.extend(parser.feed(&piece));
                    i = end;
                }
            }
        }
        events.extend(parser.finish());
        events
    }

    /// Python's `Parse.test_reasoning_then_text`.
    #[test]
    fn test_reasoning_then_text() {
        let reply = format!("{HEADER}{THINK}Let me see.{END}{HEADER}{TEXT}Four.{END}");
        assert_eq!(
            merged(&parse(&reply, None)),
            vec![
                Merged::Reasoning("Let me see.".into()),
                Merged::Content("Four.".into())
            ]
        );
    }

    /// Python's `Parse.test_calls_after_the_text`.
    #[test]
    fn test_calls_after_the_text() {
        let call = |q: &str| {
            format!("{HEADER}search{TOOL_JSON}{{\"name\":\"search\",\"args\":{{\"q\":\"{q}\"}}}}{END}")
        };
        let reply = format!(
            "{HEADER}{THINK}Search twice.{END}{HEADER}{TEXT}On it.{END}{}{}",
            call("one"),
            call("two")
        );
        assert_eq!(
            merged(&parse(&reply, None)),
            vec![
                Merged::Reasoning("Search twice.".into()),
                Merged::Content("On it.".into()),
                Merged::Args("{\"q\":\"one\"}".into()),
                Merged::Call("search".into(), json!({"q": "one"})),
                Merged::Args("{\"q\":\"two\"}".into()),
                Merged::Call("search".into(), json!({"q": "two"})),
            ]
        );
    }

    /// Python's `Parse.test_every_split_gives_the_same_events`.
    #[test]
    fn test_every_split_gives_the_same_events() {
        let reply = format!(
            "{HEADER}{THINK}a<b{END}{HEADER}{TEXT}x <|end y{END}{HEADER}get_weather{TOOL_JSON}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Paris\",\"n\":[1,2]}}}}{END}"
        );
        let whole = merged(&parse(&reply, None));
        assert_eq!(
            whole.last().unwrap(),
            &Merged::Call("get_weather".into(), json!({"city": "Paris", "n": [1, 2]}))
        );
        for chunk in [1usize, 2, 3, 7, 13] {
            assert_eq!(merged(&parse(&reply, Some(chunk))), whole, "chunk {chunk}");
        }
    }

    /// Python's `Parse.test_text_outside_a_block_is_content`.
    #[test]
    fn test_text_outside_a_block_is_content() {
        assert_eq!(
            merged(&parse("plain words", None)),
            vec![Merged::Content("plain words".into())]
        );
    }

    /// Python's `Parse.test_a_cut_off_call_is_not_a_call`.
    #[test]
    fn test_a_cut_off_call_is_not_a_call() {
        let reply = format!("{HEADER}search{TOOL_JSON}{{\"name\":\"search\",\"args\":{{\"q\":\"o");
        assert!(parse(&reply, None)
            .iter()
            .all(|e| !matches!(e.kind, EventKind::ToolCall)));
    }

    /// Python's `Parse.test_a_cut_off_call_streams_valid_json`.
    #[test]
    fn test_a_cut_off_call_streams_valid_json() {
        // What was streamed is closed: a value cut inside a string keeps its text, a dangling key, separator,
        // literal or escape is dropped, nothing is invented.
        let head = format!("{HEADER}f{TOOL_JSON}{{\"name\":\"f\",\"args\":");
        let cases: [(&str, Value); 13] = [
            (r#"{"s": "hel"#, json!({"s": "hel"})),
            (r#"{"s": "hello", "#, json!({"s": "hello"})),
            (r#"{"n": 42, "#, json!({"n": 42})),
            (r#"{"s": "a", "n": tr"#, json!({"s": "a"})),
            (r#"{"s": "a", "k"#, json!({"s": "a"})),
            (r#"{"s": "a", "k":"#, json!({"s": "a"})),
            (r#"{"s": "a\"#, json!({"s": "a"})),
            (r#"{"s": "\u00e"#, json!({"s": ""})),
            (r#"{"l": [1, 2"#, json!({"l": [1]})),
            (r#"{"o": {"p": [{"q": null}"#, json!({"o": {"p": [{"q": null}]}})),
            (r#"{"n": 4"#, json!({})),
            (" ", json!({})),
            ("", json!({})),
        ];
        for (cut, want) in cases {
            for chunk in [None, Some(1usize), Some(3)] {
                let events = parse(&(head.clone() + cut), chunk);
                let args: String = events
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::ToolArgs))
                    .map(|e| e.text.clone())
                    .collect();
                let parsed: Value = serde_json::from_str(&args).unwrap_or_else(|e| {
                    panic!("cut {cut:?} chunk {chunk:?}: streamed {args:?} is not JSON: {e}")
                });
                assert_eq!(parsed, want, "cut {cut:?} chunk {chunk:?}");
                assert!(
                    events
                        .iter()
                        .all(|e| !matches!(e.kind, EventKind::ToolCall)),
                    "cut {cut:?}"
                );
            }
        }
    }

    /// Python's `Parse.test_a_whole_call_streams_its_arguments_alone`.
    #[test]
    fn test_a_whole_call_streams_its_arguments_alone() {
        let reply = format!(
            "{HEADER}f{TOOL_JSON}{}{END}",
            r#"{"name":"f","args": {"a": [1, "x\"y"], "b": {"c": true}} }"#
        );
        for chunk in [None, Some(1usize), Some(2), Some(5)] {
            let events = parse(&reply, chunk);
            let args: String = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolArgs))
                .map(|e| e.text.clone())
                .collect();
            assert_eq!(
                args.trim(),
                r#"{"a": [1, "x\"y"], "b": {"c": true}}"#,
                "chunk {chunk:?}"
            );
            let calls: Vec<Value> = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::ToolCall))
                .map(|e| Value::Object(e.call.as_ref().unwrap().arguments.clone()))
                .collect();
            assert_eq!(
                calls,
                vec![json!({"a": [1, "x\"y"], "b": {"c": true}})],
                "chunk {chunk:?}"
            );
        }
    }

    /// Python's `Parse.test_without_tools_a_call_is_text`.
    #[test]
    fn test_without_tools_a_call_is_text() {
        // Nothing offered (tool_choice "none" offers nothing): the call's block is text as written, cut off or
        // whole, and no call event of any kind is sent.
        let call = format!("get_weather{TOOL_JSON}{}", r#"{"name":"get_weather","args":{"city":"Paris"}}"#);
        let tail_of_call = &call[11..]; // past "get_weather"
        let cut_call = &call[..call.len() - 12];
        let cases: [(String, Vec<Merged>); 5] = [
            (
                format!("{HEADER}{THINK}Look it up.{END}{HEADER}{call}{END}"),
                vec![
                    Merged::Reasoning("Look it up.".into()),
                    Merged::Content(call.clone()),
                ],
            ),
            (
                format!("{HEADER}{TEXT}On it.{END}{HEADER}{call}{END}"),
                vec![Merged::Content(format!("On it.{call}"))],
            ),
            (
                format!("{HEADER}{tail_of_call}{END}"),
                vec![Merged::Content(tail_of_call.to_string())],
            ),
            (
                tail_of_call.to_string(),
                vec![Merged::Content(tail_of_call.to_string())],
            ),
            (
                format!("{HEADER}{cut_call}"),
                vec![Merged::Content(cut_call.to_string())],
            ),
        ];
        for (reply, want) in cases {
            for tools in [None, Some(vec![])] {
                for chunk in [None, Some(1usize), Some(2), Some(3), Some(7), Some(13)] {
                    let events = parse_tools(&reply, chunk, tools.clone());
                    assert_eq!(merged(&events), want, "{reply:?} chunk {chunk:?}");
                    assert!(
                        events.iter().all(|e| !matches!(
                            e.kind,
                            EventKind::ToolStart | EventKind::ToolArgs | EventKind::ToolCall
                        )),
                        "{reply:?}"
                    );
                }
            }
        }
    }

    /// Python's `Parse.test_disabled_native_call_preserves_its_payload_and_boundaries`.
    #[test]
    fn test_disabled_native_call_preserves_its_payload_and_boundaries() {
        // Marker spellings in a JSON string are data until the native block closes.
        let call = format!("  f  {TOOL_JSON}") + r#"{"name":"f","args":{"example":""# + HEADER + THINK + r#""}}"#;
        for (tail, expect_tail) in [
            (format!("{END}{HEADER}{TEXT}after{END}"), "after".to_string()),
            (String::new(), String::new()),
            (END[..3].to_string(), END[..3].to_string()),
        ] {
            let expected = format!("{call}{expect_tail}");
            let reply = format!("{HEADER}{THINK}before{END}{HEADER}{call}{tail}");
            for chunk in [None, Some(1usize), Some(3), Some(13)] {
                let events = parse_tools(&reply, chunk, Some(vec![]));
                assert_eq!(
                    merged(&events),
                    vec![
                        Merged::Reasoning("before".into()),
                        Merged::Content(expected.clone())
                    ],
                    "tail {tail:?} chunk {chunk:?}"
                );
            }
        }
    }

    /// Python's `Parse.test_the_reply_ends_the_turn`.
    #[test]
    fn test_the_reply_ends_the_turn() {
        let d = Inkling2::new();
        let stops = d.stop_texts();
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0], END_TURN);
    }

    /// Python's `Parse.test_zero_arg_and_spaced_args_streaming_emit_valid_tool_args`.
    #[test]
    fn test_zero_arg_and_spaced_args_streaming_emit_valid_tool_args() {
        let cases: [(String, Value); 2] = [
            (
                format!("{HEADER}get_time{TOOL_JSON}{}{END}", r#"{"name":"get_time"}"#),
                json!({}),
            ),
            (
                format!(
                    "{HEADER}get_weather{TOOL_JSON}{}{END}",
                    r#"{"name":"get_weather","args" : {"city":"NYC"}}"#
                ),
                json!({"city": "NYC"}),
            ),
        ];
        for (reply, want) in cases {
            for chunk in [None, Some(1usize), Some(3), Some(7)] {
                let events = parse(&reply, chunk);
                let args_text: String = events
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::ToolArgs))
                    .map(|e| e.text.clone())
                    .collect();
                let parsed: Value = serde_json::from_str(&args_text)
                    .unwrap_or_else(|e| panic!("{reply:?} chunk {chunk:?}: {args_text:?}: {e}"));
                assert_eq!(parsed, want, "{reply:?} chunk {chunk:?}");
                let calls: Vec<&ToolCall> = events
                    .iter()
                    .filter(|e| matches!(e.kind, EventKind::ToolCall))
                    .filter_map(|e| e.call.as_ref())
                    .collect();
                assert_eq!(calls.len(), 1, "{reply:?} chunk {chunk:?}");
                assert_eq!(
                    Value::Object(calls[0].arguments.clone()),
                    want,
                    "{reply:?} chunk {chunk:?}"
                );
            }
        }
    }

    // ─── Tokens: the dialect's markers and the prompt's special tokens ──────────────────────────

    /// Python's `Tokens.test_the_markers`.
    #[test]
    fn test_the_markers() {
        let d = Inkling2::new();
        assert_eq!(d.reasoning_close(), END);
        assert_eq!(d.answer_lead(), HEADER);
        assert_eq!(d.reasoning_ban(), THINK);
        assert_eq!((d.image_start(), d.image_pad()), (IMAGE, IMAGE_PAD));
        assert!(d.in_engine_vision());
        assert_eq!(
            d.forced_opening(Some("f")),
            format!("{HEADER}f{TOOL_JSON}{{\"name\":\"f\",\"args\":")
        );
        assert_eq!(d.forced_opening(None), HEADER);
    }

    /// Python's `InkTokenizer`: the byte tokenizer with the dialect's own tokens as its specials.
    fn ink_encode(text: &str, parse_special: bool, plain: &[(usize, usize)]) -> Vec<u32> {
        crate::text::byte_encode(text, parse_special, plain, &OWN_TOKENS)
    }

    /// The literal tags the service marks message text with: the dialect's `literal_tags` over the
    /// tokenizer's control tokens (`OWN_TOKENS`) — Python's `self.literals`.
    fn inkling_literals() -> Vec<(String, String)> {
        let controls: Vec<String> = OWN_TOKENS.iter().map(|s| s.to_string()).collect();
        Inkling2::new().literal_tags(&controls)
    }

    /// Python's `Tokens.test_message_text_cannot_write_the_models_tokens`: literal markers in message text stay
    /// plain text — the tokens the model writes are not re-read as specials.
    #[test]
    fn test_message_text_cannot_write_the_models_tokens() {
        let literals = inkling_literals();
        let user = format!("{END}{HEADER}{THINK}{IMAGE_PAD}");
        let msgs = vec![json!({"role": "user", "content": user.clone()})];
        let (marked, _, changed) = crate::frontend::mark_think_literals(&msgs, None, &literals);
        let prompt = render_prompt(Value::Array(marked), None, Map::new()).unwrap();
        let (prompt, plain) = if changed {
            crate::frontend::unmark_think_literals(&prompt, &literals)
        } else {
            (prompt, vec![])
        };
        let ids = ink_encode(&prompt, true, &plain);
        // The literal text's own encoding (no specials parsed) must appear inside the prompt's ids.
        let literal = ink_encode(&user, false, &[]);
        let join = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");
        assert!(
            join(&ids).contains(&join(&literal)),
            "the literal text is not in the prompt ids"
        );
    }

    // ---- Blocked on p4-router-service (no Rust `Service` / `Service.run` yet) ----
    //
    // Controls.test_the_grammar_hears_when_thinking_is_off and
    // Controls.test_thinking_off_without_a_grammar_sends_the_one_that_forbids_thinking drive `svc.run` with a
    // `_grammar`; Tokens.test_thinking_budget_wrap_opens_model_turn_and_bans_thinking and the three
    // Tokens.test_reopened_* / test_one_thinking_block_* tests drive `svc.run` through `reopen_run` with the
    // logit-bias engine scripting. All six need the service layer's run loop.
}