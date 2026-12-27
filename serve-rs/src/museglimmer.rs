//! The Muse Glimmer dialect: the model's Jinja chat template, and a reply made of messages to recipients.
//!
//! The prompt ends with `<|start|>assistant`; the model writes each message's header ` to=RECIPIENT<|message|>`, its
//! body, then `<|eom|>` (more messages follow, each opened with `<|start|>assistant`) or `<|eot|>` (the turn is over).
//! Recipient `self` is reasoning, `user` the answer, `commentary` text shown while the model goes on working, and any
//! other name a tool call. This is `serve/models/museglimmer.py`.
//!
//! Python→Rust correspondence:
//! - The framing tokens' marks (`M_*`) are the private-use characters the Detokenizer writes for them; the parser
//!   reads the reply's structure by those marks, so a message that quotes a marker's spelled-out text keeps it. Each
//!   mark is a single `char` but four UTF-8 bytes (U+F2600+ is a supplementary-plane char), so every length compared
//!   against a character count (`BARE_HEADER_MAX`, `_header`'s 512-char guard) is measured in `chars()`, while the
//!   buffer is sliced by the byte offsets the matcher returns.
//! - The bare-header regexes carry a lookbehind (`(?<![A-Za-z0-9_])`) and `\Z`, which the `regex` crate lacks, so
//!   they use `fancy_regex` (as [`crate::mistral5`] does); the rest use the plain `regex` crate.
//! - Python's `json.dumps(x, ensure_ascii=False)` is `serde_json::to_string` (non-ASCII passes through); the compact
//!   `separators=(",", ":")` form is [`json_compact`].
//! - The template's `{% generation %}` block (transformers' training-mask marker) renders its body as-is; minijinja
//!   has no custom block-tag API, so [`crate::chat_template`] re-expresses it as an always-true `if`/`endif`, which
//!   preserves the whitespace-control markers and renders the body unchanged.
//! - `_Renderer.render` hands the template a `strftime_now` lambda; minijinja takes no closures, so the render
//!   defaults `current_date` to today instead — the template only reads the date through it, and the tests pin
//!   `current_date` outright, so the two agree. Python uses the local day; this uses UTC (unobserved: every render
//!   in the tree names `current_date`).
#![allow(dead_code)] // TODO(p5-dialects + p4-router-service): no production caller until the service layer drives it.

use std::sync::LazyLock;

use indexmap::IndexMap;
use serde_json::{Map, Value};

use crate::chat_template::{ChatTemplate, TemplateRequestError};
use crate::dialect::{Caps, Dialect};
use crate::tool_calls::{
    decode_param, hold_back, text_kinds, tool_properties, Event, EventKind, ToolCall,
};

// ─── the dialect's tokens ───────────────────────────────────────────────────────────────────────────────────────

pub const BOS: &str = "<|begin_of_text|>";
pub const START: &str = "<|start|>";
pub const MESSAGE: &str = "<|message|>";
pub const EOM: &str = "<|eom|>";
pub const EOT: &str = "<|eot|>";
pub const END_TEXT: &str = "<|end_of_text|>";
pub const ROLE: &str = "assistant";
pub const CALLS: &str = "<atem:function_calls>";
pub const CALLS_END: &str = "</atem:function_calls>";
pub const INVOKE_END: &str = "</atem:invoke>";
pub const PARAM_END: &str = "</atem:parameter>";
pub const IMAGE_PAD: &str = "<|patch|>";
pub const VIDEO_PAD: &str = "<|video|>";
pub const IMAGE_START: &str = "<|image_start|>";
pub const IMAGE_END: &str = "<|image_end|>";
pub const VID_START: &str = "<|vid_start|>";
pub const VID_END: &str = "<|vid_end|>";
pub const VID_SEP: &str = "<|vid_frame_separator|>";
const INVOKE_START: &str = "<atem:invoke";
const PARAM_START: &str = "<atem:parameter";

/// The dialect's own tokens, in the order their marks are handed out (Python's `OWN_TOKENS`).
pub const OWN_TOKENS: [&str; 8] = [
    BOS, END_TEXT, START, MESSAGE, EOM, EOT, IMAGE_PAD, VIDEO_PAD,
];

/// The marks of the dialect's own tokens while a message is rendered (Python's `MARK0`).
const MARK0: u32 = 0xF2600;

/// The reply's framing tokens, which its parser reads by id (Python's `FRAMING`).
pub const FRAMING: [&str; 4] = [START, MESSAGE, EOM, EOT];

/// Each framing token as the Detokenizer writes it (Python's `MARK`, then `M_START`..`M_EOT`). The marks are
/// U+F2602..U+F2605, four-byte UTF-8 chars held here as their string form for the parser's needle searches.
pub const M_START: &str = "\u{F2602}";
pub const M_MESSAGE: &str = "\u{F2603}";
pub const M_EOM: &str = "\u{F2604}";
pub const M_EOT: &str = "\u{F2605}";

/// The template's reasoning strengths (Python's `EFFORTS`).
const EFFORTS: [(&str, i64); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];

/// The mark of the `index`-th own token, as the Detokenizer writes it (Python's `MARK[tag]`).
fn own_mark(tag: &str) -> char {
    let index = OWN_TOKENS
        .iter()
        .position(|t| *t == tag)
        .unwrap_or_else(|| panic!("control_mark: {tag} is not one of the dialect's own tokens"));
    char::from_u32(MARK0 + index as u32).expect("the marks stay inside the private-use plane")
}

// ─── the reply's regular expressions ─────────────────────────────────────────────────────────────────────────────

const RECIPIENT: &str = r"[A-Za-z_][A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]+)*";
const IDENT: &str = r"[A-Za-z0-9_\-]+";
const CONSTRAINT: &str = " constrain=";
/// A header without `<|eom|><|start|>assistant` before it (Meta's framing makes `<|start|>assistant` optional).
const BARE_HEADER_MAX: usize = 512;

static INVOKE: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"<atem:invoke\b[^>]*?\bname="([^"]+)">"#).unwrap());
// Python compiles `_PARAM` with `re.S`, so `.` crosses newlines: the `(?s)` flag.
static PARAM: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r#"(?s)<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>"#)
        .unwrap()
});
// `^`-anchored, so `captures`/`is_match` give Python's `.match` (match-at-start) semantics.
static INVOKE_HEAD: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<atem:invoke\b[^>]*?\bname="([^"]+)">"#).unwrap());
static PARAM_HEAD: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(r#"^<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>"#).unwrap());
static BARE_RECIP: LazyLock<regex::Regex> =
    LazyLock::new(|| regex::Regex::new(&format!(r"\s?to={RECIPIENT}")).unwrap());
static BARE_IDENT: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(IDENT).unwrap());

// The two bare-header patterns carry a lookbehind / `\Z`, so they use fancy-regex.
static BARE_HEADER: LazyLock<fancy_regex::Regex> = LazyLock::new(|| {
    fancy_regex::Regex::new(&format!(
        r"\s?(?<![A-Za-z0-9_])to={RECIPIENT}(?:{CONSTRAINT}{IDENT})?{M_MESSAGE}",
        M_MESSAGE = "\u{F2603}"
    ))
    .expect("the bare-header pattern compiles")
});
static BARE_START: LazyLock<fancy_regex::Regex> =
    LazyLock::new(|| fancy_regex::Regex::new(r"\s\z|\s?(?<![A-Za-z0-9_])t").expect("compiles"));

// ─── small helpers ───────────────────────────────────────────────────────────────────────────────────────────────

/// Python's `_is_word`: an ASCII letter, digit or underscore.
fn is_word(ch: char) -> bool {
    ch.is_ascii() && (ch.is_alphanumeric() || ch == '_')
}

/// Byte offset of the `n`-th character of `s` (or its length when `n` is past the end).
fn byte_of_char(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map(|(b, _)| b).unwrap_or(s.len())
}

/// Python's `_json`: `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`.
fn json_compact(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(json_compact).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}:{}",
                        serde_json::to_string(k).unwrap_or_else(|_| format!("\"{k}\"")),
                        json_compact(v)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// The escaped interior of `json.dumps(text, ensure_ascii=False)` — its text between the quotes.
fn escaped_inner(text: &str) -> String {
    let encoded = serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""));
    encoded[1..encoded.len() - 1].to_string()
}

/// Python's `_partial_tag`: `s` could still grow into `tag` (a tag prefix of `s`, or `s` a prefix of `tag` without
/// its `>` yet).
fn partial_tag(s: &str, tag: &str) -> bool {
    tag.starts_with(s) || (s.starts_with(tag) && !s.contains('>'))
}

/// Python's `_unattr`: a name as the template's `esc_attr` wrote it, back to its text.
fn unattr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Python's `parse_calls`: the calls of a tool message's body — `[(name, arguments)]`, or `None` when it holds no
/// whole invoke. `tools` is the `{name: tool}` map the parser holds.
fn parse_calls(body: &str, tools: &Map<String, Value>) -> Option<Vec<(String, Map<String, Value>)>> {
    let mut calls: Vec<(String, Map<String, Value>)> = Vec::new();
    for m in INVOKE.captures_iter(body) {
        let invoke_end = m.get(0).unwrap().end();
        let Some(close) = body[invoke_end..].find(INVOKE_END) else {
            break;
        };
        let end = invoke_end + close;
        let name = unattr(m.get(1).unwrap().as_str());
        let props = tool_properties(tools.get(&name));
        let mut args: Map<String, Value> = Map::new();
        for p in PARAM.captures_iter(&body[invoke_end..end]) {
            let key = unattr(p.get(1).unwrap().as_str());
            let schema = props.get(&key);
            args.insert(key, decode_param(p.get(2).unwrap().as_str(), schema));
        }
        calls.push((name, args));
    }
    if calls.is_empty() {
        None
    } else {
        Some(calls)
    }
}

// ─── the bare-header streaming lookback ───────────────────────────────────────────────────────────────────────────

/// Python's `_find_bare_header`: start BYTE index of the earliest bare header at/after `after` whose `to=...<|message|>`
/// core is at most [`BARE_HEADER_MAX`] characters, or `None`. The spelled-out marker is counted even though the
/// detokenizer sends it as one character.
fn find_bare_header(buf: &str, after: usize) -> Option<usize> {
    for m in BARE_HEADER.find_iter(buf) {
        let Ok(m) = m else { break };
        if m.start() < after {
            continue;
        }
        let match_chars = buf[m.start()..m.end()].chars().count() as i64;
        let leading_space = buf[m.start()..].chars().next().is_some_and(char::is_whitespace);
        let core_len = match_chars + MESSAGE.chars().count() as i64 - 1 - i64::from(leading_space);
        if core_len <= BARE_HEADER_MAX as i64 {
            return Some(m.start());
        }
    }
    None
}

/// Python's `_bare_tail`: how many CHARACTERS at the end of `buf` may still grow into a bare header of at most
/// [`BARE_HEADER_MAX`] core characters (held back while they stream; bounded so the buffer never grows past the cap).
fn bare_tail(buf: &str, prev_word: bool) -> usize {
    let len_chars = buf.chars().count();
    let window_byte = byte_of_char(buf, len_chars.saturating_sub(BARE_HEADER_MAX));
    let mut best: Option<usize> = None;
    for m in BARE_START.find_iter(buf) {
        let Ok(m) = m else { break };
        if m.start() < window_byte {
            continue;
        }
        let rest = &buf[m.start()..];
        let rest_chars = rest.chars().count();
        let rest_first_space = rest.chars().next().is_some_and(char::is_whitespace);
        if m.start() == 0 && prev_word && !rest_first_space {
            continue;
        }
        if rest.trim().is_empty() || "to=".starts_with(rest.trim_start()) {
            return rest_chars;
        }
        // Python's `_BARE_RECIP.match(rest)`: an anchored match at the start of `rest`.
        let Some(r) = BARE_RECIP.find(rest).filter(|f| f.start() == 0) else {
            continue;
        };
        let core = rest_chars as i64 - i64::from(rest_first_space);
        let tail = &rest[r.end()..];
        let need: i64;
        if tail == "." {
            need = 1 + MESSAGE.chars().count() as i64;
        } else if tail.is_empty() {
            need = MESSAGE.chars().count() as i64;
        } else if CONSTRAINT.starts_with(tail) {
            need = CONSTRAINT.chars().count() as i64 - tail.chars().count() as i64 + 1
                + MESSAGE.chars().count() as i64;
        } else if let Some(after) = tail.strip_prefix(CONSTRAINT) {
            // Python's `_BARE_IDENT.match(tail, len(_CONSTRAIN))`: the identifier must consume the rest of the tail.
            let Some(c) = BARE_IDENT
                .find(after)
                .filter(|f| f.start() == 0 && f.end() == after.len())
            else {
                continue;
            };
            let _ = c;
            need = MESSAGE.chars().count() as i64;
        } else {
            continue;
        }
        if core + need <= BARE_HEADER_MAX as i64 {
            best = Some(rest_chars);
            break;
        }
    }
    best.unwrap_or(0)
}

// ─── the reply parser ─────────────────────────────────────────────────────────────────────────────────────────────

/// Where the parser is in the reply (Python's `state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Header,
    Reasoning,
    Content,
    Call,
}

/// Where the parser is inside a tool call's body (Python's `sub`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sub {
    Between,
    Invoke,
    Value,
}

impl State {
    fn as_event_kind(self) -> EventKind {
        match self {
            State::Reasoning => EventKind::Reasoning,
            _ => EventKind::Content,
        }
    }
}

/// The reply's messages (Python's `GlimmerParser`). Fed the Detokenizer's marks for the framing tokens
/// ([`FRAMING`]); the same characters written as ordinary text are text, so a message that quotes a marker keeps it.
pub struct GlimmerParser {
    state: State,
    buf: String,
    stream_tools: bool,
    tools: Map<String, Value>,
    recipient: String,
    /// A JSON format: the answer is the value alone, so an update is not part of it.
    json_answer: bool,
    prev_word: bool,
    /// The initial prompt already ends in `<|start|>assistant`.
    header_prefix: String,
    // the in-flight call's sub-state (Python's `_reset_call`)
    sub: Sub,
    call: Option<ToolCall>,
    args: Map<String, Value>,
    first: bool,
    key: String,
    schema: Option<Value>,
    text_value: bool,
    raw: String,
    block_called: bool,
    after_calls: bool,
    started: bool,
}

impl crate::output_parser::ReplyParserState for GlimmerParser {
    fn state(&self) -> &'static str {
        match self.state {
            State::Header => "header",
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }
    fn message_prefix(&self) -> Option<String> {
        Some(self.message_prefix())
    }
}

impl crate::output_parser::Parser for GlimmerParser {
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

impl GlimmerParser {
    /// Python's `GlimmerParser.__init__`. `tools` is the OpenAI tool list (each with a `name`).
    pub fn new(thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> Self {
        let _ = thinking; // the parser's thinking flag does not change its behaviour here (Python keeps it unused)
        let mut map: Map<String, Value> = Map::new();
        if let Some(tools) = tools {
            for t in tools {
                if let Some(name) = t.get("name").and_then(Value::as_str).filter(|s| !s.is_empty()) {
                    map.insert(name.to_string(), t.clone());
                }
            }
        }
        let mut parser = Self {
            state: State::Header,
            buf: String::new(),
            stream_tools,
            tools: map,
            recipient: String::new(),
            json_answer: false,
            prev_word: false,
            header_prefix: String::new(),
            sub: Sub::Between,
            call: None,
            args: Map::new(),
            first: true,
            key: String::new(),
            schema: None,
            text_value: false,
            raw: String::new(),
            block_called: false,
            after_calls: false,
            started: false,
        };
        parser.recipient = String::new();
        parser
    }

    /// Python's `message_prefix`: finish a truncated header before inserting the required tool recipient.
    pub fn message_prefix(&self) -> String {
        if self.buf.is_empty() {
            return self.header_prefix.clone();
        }
        if ROLE.starts_with(&self.buf) {
            return ROLE[self.buf.len()..].to_string();
        }
        // A recipient was already started. Close its empty message and open a fresh one for the call.
        format!("{MESSAGE}{EOM}{START}{ROLE}")
    }

    fn reset_call(&mut self) {
        self.sub = Sub::Between;
        self.call = None;
        self.args = Map::new();
        self.first = true;
        self.key = String::new();
        self.schema = None;
        self.text_value = false;
        self.raw = String::new();
        self.block_called = false;
        self.after_calls = false;
        self.started = false;
    }

    /// Python's `_args`: stream one argument piece (only with `stream_tools`).
    fn args_event(&self, out: &mut Vec<Event>, piece: &str) {
        if !piece.is_empty() && self.stream_tools {
            if let Some(call) = &self.call {
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    piece.to_string(),
                    Some(call.clone()),
                ));
            }
        }
    }

    /// Python's `_emit_call_end`.
    fn emit_call_end(&mut self, out: &mut Vec<Event>) {
        let Some(call) = self.call.clone() else { return };
        if !self.started {
            out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
            self.args_event(out, "{");
        }
        self.args_event(out, "}");
        // The completed call keeps the id the in-flight call was given.
        let done = ToolCall {
            name: call.name.clone(),
            arguments: self.args.clone(),
            id: call.id.clone(),
        };
        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(done)));
        self.call = None;
        self.sub = Sub::Between;
        self.raw = String::new();
        self.started = false;
    }

    /// Python's `_close_cut`.
    fn close_cut(&mut self, out: &mut Vec<Event>, tail: &str) {
        if self.call.is_none() {
            return;
        }
        if !self.started {
            self.call = None;
            self.sub = Sub::Between;
            self.raw = String::new();
            return;
        }
        if self.sub == Sub::Value {
            self.raw.push_str(tail);
            if self.text_value {
                let piece = format!("{}\"", escaped_inner(tail));
                self.args_event(out, &piece);
            } else {
                let value = decode_param(&self.raw, self.schema.as_ref());
                self.args.insert(self.key.clone(), value.clone());
                self.args_event(out, &json_compact(&value));
            }
        }
        self.args_event(out, "}");
        self.call = None;
        self.sub = Sub::Between;
        self.raw = String::new();
    }

    /// Python's `_end`: where the current message ends — `(byte index, marker byte length)`, or `(-1, 0)` while it
    /// goes on.
    fn end(&self) -> (i64, i64) {
        let mut ends: Vec<(i64, i64)> = Vec::new();
        for mark in [M_EOM, M_EOT, M_START] {
            if let Some(i) = self.buf.find(mark) {
                ends.push((i as i64, mark.len() as i64));
            }
        }
        let after: i64 = if self.state == State::Call {
            // A bare header follows the block's end; once that end is consumed (after_calls), the next CALLS_END in
            // buf belongs to a later block, so the search must start at 0.
            if self.after_calls {
                0
            } else {
                match self.buf.find(CALLS_END) {
                    Some(i) => i as i64,
                    None => -1,
                }
            }
        } else if self.prev_word && !self.buf.is_empty() && !self.buf.chars().next().unwrap().is_whitespace() {
            byte_of_char(&self.buf, 1) as i64
        } else {
            0
        };
        if after >= 0 {
            if let Some(h) = find_bare_header(&self.buf, after as usize) {
                ends.push((h as i64, -1)); // a bare header: the message ends here, the header stays for `header`
            }
        }
        if ends.is_empty() {
            return (-1, 0);
        }
        let (i, n) = *ends.iter().min().unwrap();
        let n = if n < 0 || self.buf[i as usize..].starts_with(M_START) {
            0
        } else {
            n
        };
        (i, n)
    }

    /// Python's `_end_message`: ends the in-flight message, reporting whether it found one.
    fn end_message(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        if i < 0 {
            return false;
        }
        let i = i as usize;
        let n = n.max(0) as usize;
        if self.call.is_some() {
            self.close_cut(out, "");
        } else if !self.block_called && !self.buf[..i].is_empty() {
            out.push(Event::content(self.buf[..i].to_string()));
        }
        self.buf = self.buf[i + n..].to_string();
        self.state = State::Header;
        self.reset_call();
        self.header_prefix = format!("{START}{ROLE}");
        true
    }

    /// Python's `_header`: consume one message header.
    fn header(&mut self) -> bool {
        let b = self.buf.clone();
        if b.starts_with(M_START) {
            self.header_prefix = ROLE.to_string();
            self.buf = b[M_START.len()..].to_string();
            return true;
        }
        let Some(at) = b.find(M_MESSAGE) else {
            // a header that cannot be one (an end, or too long): the text is the answer's
            let mut stray: Option<usize> = None;
            for mark in [M_EOM, M_EOT] {
                if let Some(i) = b.find(mark) {
                    stray = Some(stray.map_or(i, |s: usize| s.min(i)));
                }
            }
            if stray.is_some() || b.chars().count() > BARE_HEADER_MAX {
                self.state = State::Content;
                self.recipient = "user".to_string();
                return true;
            }
            return false;
        };
        let head = b[..at].trim().to_string();
        let head = if head.starts_with(ROLE) {
            head[ROLE.len()..].trim().to_string()
        } else {
            head
        };
        let recipient = if let Some(after_to) = head.strip_prefix("to=") {
            after_to.split(CONSTRAINT).next().unwrap_or(after_to).trim().to_string()
        } else {
            head
        };
        self.buf = b[at + M_MESSAGE.len()..].to_string();
        self.recipient = recipient.clone();
        self.prev_word = false;
        if recipient == "self" || (recipient == "commentary" && self.json_answer) {
            self.state = State::Reasoning;
        } else if recipient == "user" || recipient == "commentary" || recipient.is_empty()
            || self.tools.is_empty()
        {
            self.state = State::Content;
        } else {
            self.state = State::Call;
            self.reset_call();
        }
        true
    }

    /// Python's `_text`: a text (reasoning/content) message's body.
    fn text(&mut self, out: &mut Vec<Event>) -> bool {
        let (i, n) = self.end();
        let kind = self.state;
        if i >= 0 {
            let i = i as usize;
            let n = n.max(0) as usize;
            if i > 0 {
                out.push(Event::with_call(
                    kind.as_event_kind(),
                    self.buf[..i].replace(M_MESSAGE, MESSAGE),
                    None,
                ));
            }
            self.buf = self.buf[i + n..].to_string();
            self.state = State::Header;
            self.prev_word = false;
            self.header_prefix = format!("{START}{ROLE}");
            return true;
        }
        let keep = bare_tail(&self.buf, self.prev_word);
        if self.buf.chars().count() > keep {
            let split = byte_of_char(&self.buf, self.buf.chars().count() - keep);
            let chunk = self.buf[..split].to_string();
            out.push(Event::with_call(
                kind.as_event_kind(),
                chunk.replace(M_MESSAGE, MESSAGE),
                None,
            ));
            self.prev_word = chunk.chars().last().is_some_and(is_word);
            self.buf = self.buf[split..].to_string();
        }
        false
    }

    /// Python's `_emit_calls`.
    fn emit_calls(&mut self, out: &mut Vec<Event>, body: &str) {
        let Some(calls) = parse_calls(body, &self.tools) else {
            // a message to a tool with no call in it: text
            if !body.is_empty() {
                out.push(Event::content(body.to_string()));
            }
            return;
        };
        for (name, args) in calls {
            let call = ToolCall::new(name, args);
            if self.stream_tools {
                let piece = json_compact(&Value::Object(call.arguments.clone()));
                out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                out.push(Event::with_call(EventKind::ToolArgs, piece, Some(call.clone())));
            }
            out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
        }
    }

    /// Python's `_call`: a tool message's body.
    fn call(&mut self, out: &mut Vec<Event>) -> bool {
        if !self.stream_tools {
            let (i, n) = self.end();
            if i < 0 {
                return false;
            }
            let i = i as usize;
            let n = n.max(0) as usize;
            let body = self.buf[..i].replace(M_MESSAGE, MESSAGE);
            self.emit_calls(out, &body);
            self.buf = self.buf[i + n..].to_string();
            self.state = State::Header;
            self.reset_call();
            self.header_prefix = format!("{START}{ROLE}");
            return true;
        }

        if self.sub == Sub::Value {
            let Some(end) = self.buf.find(PARAM_END) else {
                let keep = hold_back(&self.buf, &[PARAM_END]);
                let text = self.buf[..self.buf.len() - keep].to_string();
                self.buf = self.buf[self.buf.len() - keep..].to_string();
                self.raw.push_str(&text);
                if self.text_value {
                    self.args_event(out, &escaped_inner(&text));
                }
                return false;
            };
            let chunk = self.buf[..end].to_string();
            self.raw.push_str(&chunk);
            let value = decode_param(&self.raw, self.schema.as_ref());
            self.args.insert(self.key.clone(), value.clone());
            if self.text_value {
                let piece = format!("{}\"", escaped_inner(&chunk));
                self.args_event(out, &piece);
            } else {
                self.args_event(out, &json_compact(&value));
            }
            self.buf = self.buf[end + PARAM_END.len()..].to_string();
            self.sub = Sub::Invoke;
            self.raw = String::new();
            return true;
        }

        if self.after_calls {
            return self.end_message(out);
        }
        let s = self.buf.trim_start().to_string();
        if self.sub == Sub::Between {
            if s.starts_with(CALLS_END) && self.block_called {
                self.buf = s[CALLS_END.len()..].to_string();
                self.after_calls = true;
                return true;
            }
            let mut rest = s.clone();
            let mut m = INVOKE_HEAD.captures(&rest);
            if m.is_none() && rest.starts_with(CALLS) {
                rest = rest[CALLS.len()..].trim_start().to_string();
                m = INVOKE_HEAD.captures(&rest);
            }
            if let Some(m) = m {
                let name = unattr(m.get(1).unwrap().as_str());
                self.call = Some(ToolCall::new(name, Map::new()));
                self.args = Map::new();
                self.first = true;
                self.sub = Sub::Invoke;
                self.block_called = true;
                self.buf = rest[m.get(0).unwrap().end()..].to_string();
                return true;
            }
            return self.end_message(out);
        }

        if s.starts_with(INVOKE_END) {
            self.buf = s[INVOKE_END.len()..].to_string();
            self.emit_call_end(out);
            return true;
        }
        if s.starts_with(CALLS_END) {
            self.close_cut(out, "");
            self.buf = s[CALLS_END.len()..].to_string();
            self.after_calls = true;
            return true;
        }
        if let Some(pm) = PARAM_HEAD.captures(&s) {
            if let Some(call) = self.call.clone() {
                self.key = unattr(pm.get(1).unwrap().as_str());
                let props = tool_properties(self.tools.get(&call.name));
                self.schema = props.get(&self.key).cloned();
                let (text, null) = text_kinds(self.schema.as_ref());
                self.text_value = text && !null;
                self.raw = String::new();
                if !self.started {
                    out.push(Event::with_call(EventKind::ToolStart, String::new(), Some(call.clone())));
                    self.args_event(out, "{");
                    self.started = true;
                }
                let key_json = serde_json::to_string(&self.key).unwrap_or_default();
                self.args_event(out, &format!("{}{}:", if self.first { "" } else { "," }, key_json));
                self.first = false;
                if self.text_value {
                    self.args_event(out, "\"");
                }
                self.buf = s[pm.get(0).unwrap().end()..].to_string();
                self.sub = Sub::Value;
                return true;
            }
        }
        if s.is_empty()
            || INVOKE_END.starts_with(&s)
            || CALLS_END.starts_with(&s)
            || partial_tag(&s, PARAM_START)
        {
            return self.end_message(out);
        }
        if self.call.is_some() && !self.first {
            let mut marks: Vec<(usize, &'static str)> = Vec::new();
            for (tag, needle) in [
                (PARAM_START, PARAM_START),
                (INVOKE_END, INVOKE_END),
                (CALLS_END, CALLS_END),
                (M_EOM, M_EOM),
                (M_EOT, M_EOT),
                (M_START, M_START),
            ] {
                if let Some(i) = self.buf.find(needle) {
                    marks.push((i, tag));
                }
            }
            if !marks.is_empty() {
                let (i, tag) = *marks.iter().min_by_key(|m| m.0).unwrap();
                if tag == M_EOM || tag == M_EOT || tag == M_START {
                    if self.end_message(out) {
                        return true;
                    }
                } else if i > 0 {
                    self.buf = self.buf[i..].to_string();
                    return true;
                }
            }
            let keep = hold_back(
                &self.buf,
                &[PARAM_START, INVOKE_END, CALLS_END, M_EOM, M_EOT, M_START],
            );
            let old = self.buf.clone();
            self.buf = if keep > 0 {
                self.buf[self.buf.len() - keep..].to_string()
            } else {
                String::new()
            };
            return self.buf != old;
        }
        self.close_cut(out, "");
        if INVOKE_HEAD.is_match(&s) || partial_tag(&s, INVOKE_START) {
            self.buf = s;
            self.sub = Sub::Between;
        } else {
            self.buf = String::new();
            self.sub = Sub::Between;
        }
        true
    }

    /// Python's `feed`: one delta of the reply.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        self.buf.push_str(delta);
        let mut out: Vec<Event> = Vec::new();
        loop {
            let more = match self.state {
                State::Header => self.header(),
                State::Call => self.call(&mut out),
                _ => self.text(&mut out),
            };
            if !more {
                return out;
            }
        }
    }

    /// Python's `finish`: end of generation — the message in flight ends here.
    pub fn finish(&mut self) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if self.state == State::Call {
            if !self.stream_tools {
                let body = self.buf.replace(M_MESSAGE, MESSAGE);
                if parse_calls(&body, &self.tools).is_some() {
                    self.emit_calls(&mut out, &body);
                }
            } else if self.call.is_some() {
                let tail = self.buf.clone();
                self.close_cut(&mut out, &tail);
            }
        } else if self.state == State::Reasoning || self.state == State::Content {
            if !self.buf.is_empty() {
                out.push(Event::with_call(self.state.as_event_kind(), self.buf.clone(), None));
            }
        } else if !self.buf.trim().is_empty() && !self.buf.contains(M_MESSAGE) {
            let mut text = self.buf.clone();
            if text.starts_with(M_START) {
                text = text[M_START.len()..].to_string();
            }
            let trimmed = text.trim().to_string();
            if !trimmed.is_empty() && !(trimmed.starts_with("to=") || trimmed.starts_with(ROLE)) {
                out.push(Event::content(text));
            }
        }
        self.buf = String::new();
        out
    }
}

// ─── the template renderer ────────────────────────────────────────────────────────────────────────────────────────

/// The pack's template, with the template's own `bos_token`, each tool result named after its call (the server orders
/// a turn's results by their calls and drops the ids, so the n-th result of a run answers the turn's n-th call), and
/// each call's arguments as an object (the template has no JSON parser). Python's `_Renderer`.
pub struct GlimmerRenderer {
    inner: ChatTemplate,
    #[allow(dead_code)]
    source: String,
}

impl GlimmerRenderer {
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
            let has_name = |map: &Map<String, Value>| {
                map.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty())
            };
            if role == Some("tool") {
                let mut m2 = m.as_object().cloned().unwrap_or_default();
                if !has_name(&m2) && n < calls.len() {
                    let name = calls[n]
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    if let Some(name) = name.filter(|s| !s.is_empty()) {
                        m2.insert("name".to_string(), Value::String(name));
                    }
                }
                if !has_name(&m2) {
                    m2.insert("name".to_string(), Value::String("tool".to_string()));
                }
                out.push(Value::Object(m2));
                n += 1;
            } else if role == Some("assistant")
                && m
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|a| !a.is_empty())
            {
                calls = Vec::new();
                let tool_calls = m.get("tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();
                for c in tool_calls {
                    let mut c2 = c.as_object().cloned().unwrap_or_default();
                    let mut fn2 = c.get("function").and_then(Value::as_object).cloned().unwrap_or_default();
                    if let Some(Value::String(arguments)) = fn2.get("arguments").cloned() {
                        // Python: `json.loads(arguments or "{}")`, keeping the string on a ValueError.
                        match serde_json::from_str::<Value>(if arguments.is_empty() { "{}" } else { &arguments }) {
                            Ok(parsed) => {
                                fn2.insert("arguments".to_string(), parsed);
                            }
                            Err(_) => {}
                        }
                    }
                    c2.insert("function".to_string(), Value::Object(fn2));
                    calls.push(Value::Object(c2));
                }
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
        let mut kw = kwargs.clone();
        // Python hands the template a `strftime_now` lambda; minijinja takes no closures, so default the date here.
        // The template reads the day's date through `current_date` only, so this is equivalent.
        if !kw.get("current_date").is_some_and(|v| !v.is_null()) {
            kw.insert("current_date".to_string(), Value::String(today()));
        }
        kw.insert("bos_token".to_string(), Value::String(BOS.to_string()));
        self.inner
            .render(&Value::Array(out), tools, add_generation_prompt, &kw)
    }
}

/// Today's date as `YYYY-MM-DD` (the template's `strftime_now('%Y-%m-%d')`). Python uses the local day; the tests pin
/// `current_date`, so this UTC day is unobserved.
fn today() -> String {
    let now = time::OffsetDateTime::now_utc();
    format!("{:04}-{:02}-{:02}", now.year(), now.month() as u8, now.day())
}

// ─── the dialect ──────────────────────────────────────────────────────────────────────────────────────────────────

/// The Muse Glimmer dialect.
#[derive(Default)]
pub struct MuseGlimmer;

impl MuseGlimmer {
    pub fn new() -> Self {
        Self
    }

    /// Python's `MuseGlimmer.template`: the model's Jinja chat template.
    pub fn template(&self, source: &str) -> Result<GlimmerRenderer, TemplateRequestError> {
        GlimmerRenderer::new(source)
    }

    /// Python's `MuseGlimmer.parser`.
    pub fn parser(&self, thinking: bool, tools: Option<&[Value]>, stream_tools: bool) -> GlimmerParser {
        GlimmerParser::new(thinking, tools, stream_tools)
    }

    /// Python's `MuseGlimmer.parser_for_prompt`: a parser whose `json_answer` follows the grammar.
    pub fn parser_for_prompt(
        &self,
        prompt: &Value,
        tokenizer: Option<&crate::tokenizer::Tokenizer>,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> GlimmerParser {
        let _ = (prompt, tokenizer);
        let mut parser = self.parser(thinking, tools, stream_tools);
        parser.json_answer = grammar
            .and_then(|g| g.get("kind"))
            .and_then(Value::as_str)
            .is_some_and(|k| k == "json_schema" || k == "json_object");
        parser
    }
}

impl Dialect for MuseGlimmer {
    /// Python's `MuseGlimmer.parser`: the Muse Glimmer reply parser.
    fn parser(
        &self,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
    ) -> Box<dyn crate::output_parser::Parser> {
        Box::new(GlimmerParser::new(thinking, tools, stream_tools))
    }

    /// Python's `MuseGlimmer.parser_for_prompt`: a JSON grammar makes the reply a JSON answer
    /// (`json_answer`), which the parser then reports as such.
    fn parser_for_prompt(
        &self,
        prompt: &crate::prompt::PromptText,
        thinking: bool,
        tools: Option<&[Value]>,
        stream_tools: bool,
        grammar: Option<&Value>,
    ) -> Box<dyn crate::output_parser::Parser> {
        let _ = prompt;
        let mut parser = GlimmerParser::new(thinking, tools, stream_tools);
        parser.json_answer = grammar
            .and_then(|g| g.get("kind"))
            .and_then(Value::as_str)
            .is_some_and(|k| k == "json_schema" || k == "json_object");
        Box::new(parser)
    }

    fn name(&self) -> &'static str {
        "museglimmer"
    }

    fn stop_texts(&self) -> &'static [&'static str] {
        &[EOT, END_TEXT]
    }

    fn reasoning_close(&self) -> &'static str {
        // reasoning that reached its budget ends its message; the next message opens and the model names its recipient
        "<|eom|><|start|>assistant" // EOM + START + ROLE
    }

    fn reasoning_wrap_up(&self) -> &'static str {
        "\n\nI have thought about this long enough; time to give my answer.<|eom|><|start|>assistant"
    }

    fn answer_lead(&self) -> &'static str {
        ""
    }

    fn call_newlines(&self) -> usize {
        0
    }

    fn image_pad(&self) -> &'static str {
        IMAGE_PAD
    }

    fn image_start(&self) -> &'static str {
        ""
    }

    fn video_pad(&self) -> &'static str {
        VIDEO_PAD
    }

    fn video_marker(&self) -> &'static str {
        VIDEO_PAD
    }

    fn in_engine_vision(&self) -> bool {
        true
    }

    fn vision_layers_key(&self) -> &'static str {
        "museglimmer.vision.block_count"
    }

    fn none_effort(&self) -> bool {
        true
    }

    fn closes_message_for_call(&self) -> bool {
        true
    }

    fn marked_controls(&self) -> &'static [&'static str] {
        &[START, MESSAGE, EOM, EOT]
    }

    fn late_system(&self) -> bool {
        true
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
        // The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number
        // is the level of the nearest reasoning strength (8, 32, 256, 512). Python's `isinstance(level, int)` admits
        // a JSON bool too.
        let is_int = level.is_boolean() || level.is_i64() || level.is_u64();
        if is_int {
            let number: i64 = if let Some(b) = level.as_bool() {
                i64::from(b)
            } else {
                level.as_i64().unwrap_or(0)
            };
            let nearest = EFFORTS
                .iter()
                .min_by_key(|(_, strength)| (strength - number).abs())
                .map(|(name, _)| *name)
                .unwrap_or("low");
            return Ok(Value::String(nearest.to_string()));
        }
        if let Value::String(text) = level {
            if text == "max" || text == "xhigh" {
                return Ok(Value::String("xhigh".to_string()));
            }
            if text == "none" || text == "minimal" {
                return Ok(Value::String("low".to_string()));
            }
        }
        Ok(level.clone())
    }

    fn openai_to_messages(&self, req: &Value) -> Result<(Vec<Value>, Option<Vec<Value>>, Value), String> {
        let (messages, tools, mut kwargs) = crate::frontend::openai_to_messages(req, self.late_system())?;
        let current = req
            .get("chat_template_kwargs")
            .and_then(|v| v.get("current_date"));
        if let Some(current) = current.filter(|v| !v.is_null()) {
            // This value goes straight into the system message. Accept only a calendar date.
            let text = current.as_str().ok_or_else(|| {
                "chat_template_kwargs.current_date must be a date in YYYY-MM-DD format".to_string()
            })?;
            if !is_calendar_date(text) {
                return Err(
                    "chat_template_kwargs.current_date must be a date in YYYY-MM-DD format".to_string()
                );
            }
            let obj = kwargs
                .as_object_mut()
                .ok_or_else(|| "template kwargs must be an object".to_string())?;
            obj.insert("current_date".to_string(), Value::String(text.to_string()));
        }
        let tools = tools.map(|v| v.as_array().cloned().unwrap_or_default());
        Ok((messages, tools, kwargs))
    }

    fn template_kwargs(&self, kwargs: &Map<String, Value>) -> Map<String, Value> {
        // The template has no switch that turns the reasoning off: off is its lowest strength.
        let mut out = kwargs.clone();
        let enable = out.shift_remove("enable_thinking").unwrap_or(Value::Bool(true));
        if enable == Value::Bool(false) {
            out.insert("reasoning_effort".to_string(), Value::String("low".to_string()));
        }
        // the template keeps every message's reasoning_content
        out.shift_remove("preserve_reasoning");
        out
    }

    fn format_kwargs(&self, response_format: &Value) -> Map<String, Value> {
        // A json_schema format goes to the template, which states its schema in the system message.
        let kind = response_format.get("type").and_then(Value::as_str);
        if kind == Some("json_schema") {
            let mut out = Map::new();
            out.insert("response_format".to_string(), response_format.clone());
            out
        } else {
            Map::new()
        }
    }

    fn image_ids(&self, tok: &dyn crate::service_core::EncodeView, pad: u32, rows: usize) -> Vec<u32> {
        // One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a
        // <|patch|> per row, <|image_end|>. Python indexes `[0]` of each encode, which raises on an empty encode;
        // a missing boundary is dropped here instead — the encode view yields an empty run for one, too.
        let start = tok.encode(IMAGE_START, true, &[], &[]).into_iter().next();
        let end = tok.encode(IMAGE_END, true, &[], &[]).into_iter().next();
        let mut out: Vec<u32> = Vec::with_capacity(rows + 2);
        if let Some(start) = start {
            out.push(start);
        }
        out.extend(std::iter::repeat(pad).take(rows));
        if let Some(end) = end {
            out.push(end);
        }
        out
    }

    fn video_text(&self, times: &[f64], rows: usize) -> String {
        let mut out = String::from(VID_START);
        for (i, t) in times.iter().enumerate() {
            if i > 0 {
                out.push_str(VID_SEP);
            }
            out.push_str(&format!("Time: {t:.1}s"));
            out.push_str(&VIDEO_PAD.repeat(rows));
        }
        out.push_str(VID_END);
        out
    }

    fn control_mark(&self, tag: &str) -> String {
        own_mark(tag).to_string()
    }

    fn literal_tags(&self, controls: &[String]) -> Vec<(String, String)> {
        // the template breaks "<|", "<image>" and "<video>" in every text ("< |", "< video>") to keep it from reading
        // as a marker; marked, they are encoded as text anyway, and code and HTML arrive as they were written.
        // Python's `{**frontend.literal_tags(controls), **own}` — the own marks win a repeated tag — then longest-first.
        let mut tags: IndexMap<String, String> = IndexMap::new();
        for (tag, mark) in crate::dialect::literal_tags(controls) {
            tags.insert(tag, mark);
        }
        for (k, token) in OWN_TOKENS
            .iter()
            .chain(["<|", "<image>", "<video>"].iter())
            .enumerate()
        {
            let mark = char::from_u32(MARK0 + k as u32)
                .expect("the dialect's marks stay inside the private-use plane")
                .to_string();
            tags.insert(token.to_string(), mark);
        }
        let mut result: Vec<(String, String)> = tags.into_iter().collect();
        result.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        result
    }

    /// Python's `MuseGlimmer.forced_opening`: after the prompt's (or a closed reasoning's) `<|start|>assistant`, the
    /// header of a message to the tool.
    fn forced_opening(&self, name: Option<&str>) -> String {
        match name {
            None => " to=".to_string(),
            Some(name) => format!(" to={name}{MESSAGE}{CALLS}\n<atem:invoke name=\"{name}\">\n"),
        }
    }

    fn answer_lead_for(&self, tools: Option<&[Value]>) -> String {
        // without tools the only answer recipient is user; with tools the model still chooses user, commentary, or a tool
        match tools {
            Some(t) if !t.is_empty() => String::new(),
            _ => format!(" to=user{MESSAGE}"),
        }
    }
}

/// Python's `date.fromisoformat(current).isoformat() == current`: a `YYYY-MM-DD` calendar date that round-trips.
fn is_calendar_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let (Some(y), Some(mo), Some(d)) = (
        text.get(0..4).and_then(|s| s.parse::<i32>().ok()),
        text.get(5..7).and_then(|s| s.parse::<u32>().ok()),
        text.get(8..10).and_then(|s| s.parse::<u32>().ok()),
    ) else {
        return false;
    };
    if !text.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return false;
    }
    if !(1..=12).contains(&mo) || d < 1 || d > days_in_month(y, mo) {
        return false;
    }
    // Re-serialise and compare, as Python's `date.fromisoformat(...).isoformat()` does.
    format!("{y:04}-{mo:02}-{d:02}") == text
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if (y % 4 == 0 && y % 100 != 0) || y % 400 == 0 {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialect::Dialect;
    use serde_json::json;

    /// Python's `TEMPLATE` — the model's official Jinja chat template.
    const TEMPLATE: &str = include_str!("../../serve/tests/fixtures/museglimmer_chat_template.jinja");

    /// Python's `WEATHER`.
    fn weather() -> Vec<Value> {
        vec![json!({
            "name": "get_weather", "description": "w",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}, "n": {"type": "integer"},
                                          "opts": {"type": "object"}},
                           "required": ["city"]}})]
    }

    // ─── shared helpers ─────────────────────────────────────────────────────────────────────────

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

    /// Python's `[x for x in merged(...) if x[0] != "args"]`.
    fn no_args(v: Vec<Merged>) -> Vec<Merged> {
        v.into_iter().filter(|m| !matches!(m, Merged::Args(_))).collect()
    }

    /// Python's `written`: the framing tokens' spellings as the Detokenizer's marks.
    fn written(text: &str) -> String {
        text.replace(START, M_START)
            .replace(MESSAGE, M_MESSAGE)
            .replace(EOM, M_EOM)
            .replace(EOT, M_EOT)
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Chunking {
        Whole,
        Fixed(usize),
    }

    fn chunkings(spec: &[Option<usize>]) -> Vec<Chunking> {
        spec.iter()
            .map(|&c| match c {
                None => Chunking::Whole,
                Some(n) => Chunking::Fixed(n),
            })
            .collect()
    }

    fn feed_written(
        text: &str,
        chunk: Chunking,
        tools: Option<&[Value]>,
        thinking: bool,
        stream_tools: bool,
    ) -> Vec<Event> {
        let mut p = GlimmerParser::new(thinking, tools, stream_tools);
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
        }
        events.extend(p.finish());
        events
    }

    /// Python's `parse(text, chunk, tools, thinking, stream_tools)` (applies `written` first).
    fn parse_with(
        text: &str,
        chunk: Chunking,
        tools: Option<&[Value]>,
        thinking: bool,
        stream_tools: bool,
    ) -> Vec<Event> {
        feed_written(&written(text), chunk, tools, thinking, stream_tools)
    }
    fn parse(text: &str, chunk: Chunking) -> Vec<Event> {
        parse_with(text, chunk, None, true, true)
    }
    fn parse_t(text: &str, chunk: Chunking, tools: Option<&[Value]>) -> Vec<Event> {
        parse_with(text, chunk, tools, true, true)
    }
    fn parse_ts(text: &str, chunk: Chunking, tools: Option<&[Value]>, stream_tools: bool) -> Vec<Event> {
        parse_with(text, chunk, tools, true, stream_tools)
    }
    /// Python's `parse_written(text, chunk, tools, ...)` (the text is already marked).
    fn parse_written(text: &str, chunk: Chunking, tools: Option<&[Value]>) -> Vec<Event> {
        feed_written(text, chunk, tools, true, true)
    }

    /// Python's `state` as the tests name it.
    fn state_name(s: State) -> &'static str {
        match s {
            State::Header => "header",
            State::Reasoning => "reasoning",
            State::Content => "content",
            State::Call => "call",
        }
    }

    /// Python's `Template.render`.
    fn render_full(
        messages: &Value,
        tools: Option<&Value>,
        kwargs: &Map<String, Value>,
    ) -> Result<String, TemplateRequestError> {
        let d = MuseGlimmer::new();
        let mut base: Map<String, Value> = Map::new();
        base.insert("current_date".to_string(), json!("2026-01-02"));
        for (k, v) in kwargs {
            base.insert(k.clone(), v.clone());
        }
        let kw = d.template_kwargs(&base);
        let renderer = d.template(TEMPLATE)?;
        renderer.render(messages, tools, true, &kw)
    }
    fn render(
        messages: &Value,
        tools: Option<&Value>,
        extra: &[(&str, Value)],
    ) -> Result<String, TemplateRequestError> {
        let mut kwargs: Map<String, Value> = Map::new();
        for (k, v) in extra {
            kwargs.insert(k.to_string(), v.clone());
        }
        render_full(messages, tools, &kwargs)
    }

    // ─── Template ───────────────────────────────────────────────────────────────────────────────

    /// Python's `test_effort_levels`.
    #[test]
    fn test_effort_levels() {
        let msgs = json!([{"role": "user", "content": "hi"}]);
        let text = render(&msgs, None, &[]).unwrap();
        assert!(text.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(text.contains("<|start|>user<|message|>hi<|eot|><|start|>assistant"));
        for (level, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
            let t = render(&msgs, None, &[("reasoning_effort", json!(level))]).unwrap();
            assert!(t.contains(&format!("Reasoning strength: {strength}.")), "{level}");
        }
        assert!(text.contains("Reasoning strength: 512."));
        let t = render(&msgs, None, &[("enable_thinking", json!(false))]).unwrap();
        assert!(t.contains("Reasoning strength: 8."));
        assert!(render(&msgs, None, &[("reasoning_effort", json!("none"))]).is_err());
    }

    /// Python's `test_reasoning_and_tool_round`.
    #[test]
    fn test_reasoning_and_tool_round() {
        let w = weather();
        let msgs = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "", "reasoning_content": "think",
             "tool_calls": [{"id": "c1", "function": {"name": "get_weather",
                                                       "arguments": {"city": "Paris", "n": 3}}}]},
            {"role": "tool", "content": "sunny", "tool_call_id": "c1"}]);
        let text = render(&msgs, Some(&Value::Array(w)), &[]).unwrap();
        assert!(text.contains("<|start|>assistant to=self<|message|>think<|eom|>"));
        assert!(text.contains(
            "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls><|eot|>"));
        assert!(text.contains(
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n\
             </tool_output><|eot|><|start|>assistant"));
    }

    /// Python's `test_openai_messages_render_the_tool_round`.
    #[test]
    fn test_openai_messages_render_the_tool_round() {
        let w = weather();
        let body = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"id": "c1", "type": "function",
                                 "function": {"name": "get_weather",
                                              "arguments": "{\"city\": \"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}],
            "tools": [{"type": "function", "function": w[0].clone()}]});
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
        let msgs_val = Value::Array(msgs);
        let kwargs_map = kwargs.as_object().cloned().unwrap_or_default();
        let text = render_full(&msgs_val, tools.as_ref(), &kwargs_map).unwrap();
        assert!(text.contains("<atem:parameter name=\"city\">Paris</atem:parameter>"));
        assert!(text.contains(
            "<|start|>tool get_weather<|message|><tool_output name=\"get_weather\">\nsunny\n</tool_output>"));
    }

    /// Python's `test_openai_unmatched_tool_result_uses_fallback_name`.
    #[test]
    fn test_openai_unmatched_tool_result_uses_fallback_name() {
        let body = json!({"messages": [
            {"role": "user", "content": "turn on the desk lamp"},
            {"role": "assistant", "content": "I checked the room state."},
            {"role": "tool", "tool_call_id": "ctx-1", "content": "light.desk_lamp: off"},
            {"role": "user", "content": "what about now?"}]});
        let (msgs, tools, kwargs) = crate::frontend::openai_to_messages(&body, false).unwrap();
        let msgs_val = Value::Array(msgs);
        let kwargs_map = kwargs.as_object().cloned().unwrap_or_default();
        let text = render_full(&msgs_val, tools.as_ref(), &kwargs_map).unwrap();
        assert!(text.contains("turn on the desk lamp"));
        assert!(text.contains("I checked the room state."));
        assert!(text.contains(
            "<|start|>tool tool<|message|><tool_output name=\"tool\">\nlight.desk_lamp: off\n</tool_output>"));
        assert!(text.contains("what about now?"));
    }

    // ─── Controls ───────────────────────────────────────────────────────────────────────────────

    /// Python's `test_forced_opening_parses_as_a_call`.
    #[test]
    fn test_forced_opening_parses_as_a_call() {
        let w = weather();
        let d = MuseGlimmer::new();
        let opening = d.forced_opening(Some("get_weather"));
        assert!(opening.starts_with(&format!(" to=get_weather{MESSAGE}<atem:function_calls>")));
        let full = format!(
            "{opening}<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
        let events = parse_t(&full, Chunking::Whole, Some(&w));
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
    }

    /// Python's `test_registry_and_vision_placeholders`.
    #[test]
    fn test_registry_and_vision_placeholders() {
        let d = crate::dialect::dialect_for(Some("museglimmer"), None, None).unwrap();
        assert_eq!(d.name(), "museglimmer");
        assert_eq!(d.image_pad(), IMAGE_PAD);
        assert_eq!(d.video_pad(), VIDEO_PAD);
        assert_eq!(d.stop_texts(), [EOT, END_TEXT]);
    }

    // ─── Parse ──────────────────────────────────────────────────────────────────────────────────

    /// Python's `test_reasoning_then_content`.
    #[test]
    fn test_reasoning_then_content() {
        let reply = format!(" to=self{MESSAGE}Let me see.{EOM}{START}assistant to=user{MESSAGE}Four.{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(2), Some(5), Some(11)]) {
            assert_eq!(
                merged(&parse(&reply, chunk)),
                vec![Merged::Reasoning("Let me see.".into()), Merged::Content("Four.".into())],
                "{chunk:?}");
        }
    }

    /// Python's `test_typed_tool_values_and_chunks`.
    #[test]
    fn test_typed_tool_values_and_chunks() {
        let w = weather();
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             <atem:parameter name=\"opts\">{{\"a\": 1}}</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7), Some(13)]) {
            let events = parse_t(&reply, chunk, Some(&w));
            assert_eq!(
                merged(&events).last().unwrap(),
                &Merged::Call("get_weather".to_string(), json!({"city": "Paris", "n": 3, "opts": {"a": 1}})),
                "{chunk:?}");
        }
    }

    /// Python's `test_tool_call_flushed_without_the_turn_end`.
    #[test]
    fn test_tool_call_flushed_without_the_turn_end() {
        let w = weather();
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>");
        let events = parse_t(&reply, Chunking::Whole, Some(&w));
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
    }

    /// Python's `test_a_call_cut_in_the_middle_is_not_text`.
    #[test]
    fn test_a_call_cut_in_the_middle_is_not_text() {
        let w = weather();
        let whole = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                     <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                     </atem:invoke>\n</atem:function_calls>";
        let head = format!(" to=commentary{MESSAGE}Looking.{EOM}{START}assistant to=get_weather{MESSAGE}");
        let paris_idx = whole.find("Paris").unwrap() + 2;
        let invoke_close_idx = whole.find("</atem:invoke>").unwrap();
        for stream_tools in [true, false] {
            for end in [0usize, 10, paris_idx, invoke_close_idx] {
                for chunk in chunkings(&[None, Some(1), Some(7)]) {
                    let piece: String = whole.chars().take(end).collect();
                    let reply = format!("{head}{piece}");
                    let events = parse_ts(&reply, chunk, Some(&w), stream_tools);
                    let content: String = events
                        .iter()
                        .filter(|e| e.kind == EventKind::Content)
                        .map(|e| e.text.as_str())
                        .collect();
                    assert_eq!(content, "Looking.", "{stream_tools} {end} {chunk:?}");
                    assert!(!events.iter().any(|e| e.kind == EventKind::ToolCall), "{stream_tools} {end} {chunk:?}");
                    if !stream_tools {
                        assert!(
                            !events
                                .iter()
                                .any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs)),
                            "{stream_tools} {end} {chunk:?}");
                    }
                }
            }
        }
    }

    /// Python's `test_streams_tool_start_and_arguments_before_the_message_ends`.
    #[test]
    fn test_streams_tool_start_and_arguments_before_the_message_ends() {
        let w = weather();
        let mut p = GlimmerParser::new(true, Some(&w), true);
        let first = p.feed(&written(&format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">")));
        assert!(first.is_empty());
        let events = p.feed("<atem:parameter name=\"city\">Par");
        assert!(events.iter().any(|e| e.kind == EventKind::ToolArgs && e.text.contains("Par")));
    }

    /// Python's `test_streamed_arguments_match_for_every_chunking`.
    #[test]
    fn test_streamed_arguments_match_for_every_chunking() {
        let w = weather();
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             <atem:parameter name=\"opts\">{{\"a\": 1}}</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
        for n in 1..=reply.chars().count() {
            let events = parse_t(&reply, Chunking::Fixed(n), Some(&w));
            let streamed: String = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolArgs)
                .map(|e| e.text.as_str())
                .collect();
            let call = events
                .iter()
                .find(|e| e.kind == EventKind::ToolCall)
                .unwrap()
                .call
                .clone()
                .unwrap();
            let parsed: Value = serde_json::from_str(&streamed).unwrap();
            assert_eq!(parsed, Value::Object(call.arguments.clone()), "{n}");
            assert_eq!(streamed, json_compact(&Value::Object(call.arguments.clone())), "{n}");
        }
    }

    /// Python's `test_first_parameter_close_wins_inside_a_string_value`.
    #[test]
    fn test_first_parameter_close_wins_inside_a_string_value() {
        let tools = vec![json!({"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}}}})];
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls><atem:invoke name=\"get_weather\">\
             <atem:parameter name=\"city\">before</atem:parameter>after</atem:parameter>\
             </atem:invoke></atem:function_calls>{EOT}");
        for chunk in std::iter::once(Chunking::Whole).chain((1..=reply.chars().count()).map(Chunking::Fixed)) {
            let events = parse_t(&reply, chunk, Some(&tools));
            let calls: Vec<&ToolCall> = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .filter_map(|e| e.call.as_ref())
                .collect();
            let args: Vec<Value> = calls.iter().map(|c| Value::Object(c.arguments.clone())).collect();
            assert_eq!(args, vec![json!({"city": "before"})], "{chunk:?}");
            let streamed: String = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolArgs)
                .map(|e| e.text.as_str())
                .collect();
            assert_eq!(streamed, json_compact(&Value::Object(calls[0].arguments.clone())), "{chunk:?}");
            assert!(!events.iter().any(|e| e.kind == EventKind::Content), "{chunk:?}");
        }
    }

    /// Python's `test_multiple_calls_nullable_and_verbatim_strings`.
    #[test]
    fn test_multiple_calls_nullable_and_verbatim_strings() {
        let tools = vec![json!({"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "maybe": {"type": ["string", "null"]},
                           "n": {"type": "integer"}}}})];
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">A \"quoted\" \\ path\nnext</atem:parameter>\n\
             <atem:parameter name=\"maybe\">null</atem:parameter>\n\
             </atem:invoke>\n\
             <atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"n\">3</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
        for chunk in std::iter::once(Chunking::Whole).chain((1..=reply.chars().count()).map(Chunking::Fixed)) {
            let events = parse_t(&reply, chunk, Some(&tools));
            let calls: Vec<&ToolCall> = events
                .iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .filter_map(|e| e.call.as_ref())
                .collect();
            let args: Vec<Value> = calls.iter().map(|c| Value::Object(c.arguments.clone())).collect();
            assert_eq!(
                args,
                vec![
                    json!({"city": "A \"quoted\" \\ path\nnext", "maybe": null}),
                    json!({"n": 3})
                ],
                "{chunk:?}");
            let mut streamed: std::collections::HashMap<String, String> = std::collections::HashMap::new();
            for e in &events {
                if e.kind == EventKind::ToolStart {
                    if let Some(c) = &e.call {
                        streamed.insert(c.id.clone(), String::new());
                    }
                } else if e.kind == EventKind::ToolArgs {
                    if let Some(c) = &e.call {
                        streamed.entry(c.id.clone()).or_default().push_str(&e.text);
                    }
                }
            }
            for c in &calls {
                let s = streamed.get(&c.id).unwrap();
                let parsed: Value = serde_json::from_str(s).unwrap();
                assert_eq!(parsed, Value::Object(c.arguments.clone()), "{chunk:?}");
                assert_eq!(*s, json_compact(&Value::Object(c.arguments.clone())), "{chunk:?}");
            }
        }
    }

    /// Python's `test_non_streaming_keeps_whole_call_events`.
    #[test]
    fn test_non_streaming_keeps_whole_call_events() {
        let w = weather();
        let reply = format!(
            " to=get_weather{MESSAGE}<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>{EOT}");
        let mut p = GlimmerParser::new(true, Some(&w), false);
        let mut events = p.feed(&written(&reply));
        events.extend(p.finish());
        assert!(!events.iter().any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolArgs)));
        assert_eq!(
            merged(&events).last().unwrap(),
            &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})));
    }

    /// Python's `test_no_invoke_is_content`.
    #[test]
    fn test_no_invoke_is_content() {
        let w = weather();
        let events = parse_t(
            &format!(" to=get_weather{MESSAGE}<atem:function_calls>hello</atem:function_calls>{EOT}"),
            Chunking::Whole,
            Some(&w));
        assert_eq!(
            merged(&events),
            vec![Merged::Content("<atem:function_calls>hello</atem:function_calls>".into())]);
    }

    /// Python's `test_plain_text_and_cut_off`.
    #[test]
    fn test_plain_text_and_cut_off() {
        assert_eq!(merged(&parse("plain words", Chunking::Whole)), vec![Merged::Content("plain words".into())]);
        assert_eq!(
            merged(&parse(&format!(" to=user{MESSAGE}cut off"), Chunking::Whole)),
            vec![Merged::Content("cut off".into())]);
    }

    /// Python's `test_without_tools_the_call_body_is_content`.
    #[test]
    fn test_without_tools_the_call_body_is_content() {
        let events = parse(&format!(" to=get_weather{MESSAGE}<atem:function_calls>{EOT}"), Chunking::Whole);
        assert!(!events.iter().any(|e| matches!(e.kind, EventKind::ToolStart | EventKind::ToolCall)));
        assert_eq!(merged(&events), vec![Merged::Content("<atem:function_calls>".into())]);
    }

    /// Python's `test_bare_header_opens_tool_call_after_text_or_reasoning`.
    #[test]
    fn test_bare_header_opens_tool_call_after_text_or_reasoning() {
        let w = weather();
        let call = format!(
            "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
             <atem:parameter name=\"city\">Paris</atem:parameter>\n\
             </atem:invoke>\n</atem:function_calls>{EOT}");
        for (opener, is_reasoning, body) in [(" to=commentary", false, "Checking."), (" to=self", true, "Plan.")] {
            for sep in [" ", ""] {
                let reply = format!("{opener}{MESSAGE}{body}{sep}to=get_weather{MESSAGE}{call}");
                for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                    let m = no_args(merged(&parse_t(&reply, chunk, Some(&w))));
                    let want = vec![
                        if is_reasoning {
                            Merged::Reasoning(body.into())
                        } else {
                            Merged::Content(body.into())
                        },
                        Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                    ];
                    assert_eq!(m, want, "{opener} {sep:?} {chunk:?}");
                }
            }
        }
    }

    /// Python's `test_bare_header_switches_text_and_reasoning_recipients`.
    #[test]
    fn test_bare_header_switches_text_and_reasoning_recipients() {
        let reply = format!(
            " to=self{MESSAGE}Think. to=commentary{MESSAGE}Working.to=self{MESSAGE}More. to=user{MESSAGE}Done.{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse(&reply, chunk)),
                vec![
                    Merged::Reasoning("Think.".into()),
                    Merged::Content("Working.".into()),
                    Merged::Reasoning("More.".into()),
                    Merged::Content("Done.".into())
                ],
                "{chunk:?}");
        }
    }

    /// Python's `test_back_to_back_tool_calls_and_trailing_text_with_bare_header`.
    #[test]
    fn test_back_to_back_tool_calls_and_trailing_text_with_bare_header() {
        let w = weather();
        let c1 = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                  <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let c2 = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                  <atem:parameter name=\"city\">London</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let reply = format!(" to=get_weather{MESSAGE}{c1} to=get_weather{MESSAGE}{c2}{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                no_args(merged(&parse_t(&reply, chunk, Some(&w)))),
                vec![
                    Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                    Merged::Call("get_weather".to_string(), json!({"city": "London"}))
                ],
                "{chunk:?}");
        }
        // First call is emitted as soon as the second bare header finishes, before <|eot|>.
        let mut p = GlimmerParser::new(true, Some(&w), true);
        let early = p.feed(&format!(" to=get_weather{M_MESSAGE}{c1} to=get_weather{M_MESSAGE}"));
        assert_eq!(
            no_args(merged(&early)),
            vec![Merged::Call("get_weather".to_string(), json!({"city": "Paris"}))]);
        assert_eq!(p.recipient, "get_weather");
        let mut more = p.feed(&format!("{c2}{M_EOT}"));
        more.extend(p.finish());
        assert_eq!(
            no_args(merged(&more)),
            vec![Merged::Call("get_weather".to_string(), json!({"city": "London"}))]);
        let reply_with_text = format!(" to=get_weather{MESSAGE}{c1} to=user{MESSAGE}Sunny.{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                no_args(merged(&parse_t(&reply_with_text, chunk, Some(&w)))),
                vec![
                    Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                    Merged::Content("Sunny.".into())
                ],
                "{chunk:?}");
        }
    }

    /// Python's `test_bare_header_with_constrain_routes_and_holds_back_partials`.
    #[test]
    fn test_bare_header_with_constrain_routes_and_holds_back_partials() {
        let w = weather();
        let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let reply = format!(
            " to=commentary{MESSAGE}Checking. to=get_weather constrain=json{MESSAGE}{call}\
             to=self constrain=json{MESSAGE}Think. to=commentary constrain=json{MESSAGE}Almost.\
             to=self constrain=json{MESSAGE}Again. to=user constrain=json{MESSAGE}Done.{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                no_args(merged(&parse_t(&reply, chunk, Some(&w)))),
                vec![
                    Merged::Content("Checking.".into()),
                    Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                    Merged::Reasoning("Think.".into()),
                    Merged::Content("Almost.".into()),
                    Merged::Reasoning("Again.".into()),
                    Merged::Content("Done.".into())
                ],
                "{chunk:?}");
        }
        for (header, want_state, want_recipient) in [
            (format!(" to=get_weather constrain=json{MESSAGE}"), "call", "get_weather"),
            (format!(" to=user constrain=json{MESSAGE}"), "content", "user"),
            (format!(" to=commentary constrain=json{MESSAGE}"), "content", "commentary"),
            (format!(" to=self constrain=json{MESSAGE}"), "reasoning", "self"),
        ] {
            let mut p = GlimmerParser::new(true, Some(&w), true);
            p.feed(&written(&header));
            assert_eq!((state_name(p.state), p.recipient.as_str()), (want_state, want_recipient), "{header}");
        }
        // While streaming 1 char at a time, partial constrain= prefixes stay buffered.
        for partial in [
            " to=get_weather ",
            " to=get_weather c",
            " to=get_weather con",
            " to=get_weather constrain",
            " to=get_weather constrain=",
            " to=get_weather constrain=json",
        ] {
            let mut p = GlimmerParser::new(true, Some(&w), true);
            let mut emitted: Vec<Event> = Vec::new();
            for ch in format!(" to=commentary{M_MESSAGE}Hi.{partial}").chars() {
                emitted.extend(p.feed(&ch.to_string()));
            }
            assert_eq!(merged(&emitted), vec![Merged::Content("Hi.".into())], "{partial}");
            let fin = p.finish();
            assert_eq!(merged(&fin), vec![Merged::Content(partial.to_string())], "{partial}");
        }
    }

    /// Python's `test_quoted_bare_header_stays_in_reasoning`.
    #[test]
    fn test_quoted_bare_header_stays_in_reasoning() {
        let quoted = format!("Literal to=user{MESSAGE} secret");
        let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_written(&reply, chunk, None)),
                vec![Merged::Reasoning(quoted.clone())],
                "{chunk:?}");
        }
    }

    /// Python's `test_bare_header_quoted_tool_stays_in_reasoning`.
    #[test]
    fn test_bare_header_quoted_tool_stays_in_reasoning() {
        let w = weather();
        let quoted = format!(" to=get_weather{MESSAGE}{CALLS}\n<atem:invoke name=\"get_weather\"></atem:invoke>{CALLS_END}");
        let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_written(&reply, chunk, Some(&w))),
                vec![Merged::Reasoning(quoted.clone())],
                "{chunk:?}");
        }
    }

    /// Python's `test_bare_header_negative_plain_text_and_eof_tails`.
    #[test]
    fn test_bare_header_negative_plain_text_and_eof_tails() {
        let w = weather();
        for text in [
            "I want to go to the shop, to=be or not to be.",
            "walk over to",
            "hello to=",
            "hello to=get_weather con",
            "`--set-upstream to=origin`",
            "Photo=Bild und auto=Wagen",
            "x = dict(to=1)",
        ] {
            for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                assert_eq!(
                    merged(&parse_t(text, chunk, Some(&w))),
                    vec![Merged::Content(text.to_string())],
                    "{text} {chunk:?}");
            }
        }
        for tail in ["to", "to=", " to=get_weather con"] {
            let reply = format!(" to=user{MESSAGE}end {tail}");
            for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                assert_eq!(
                    merged(&parse_t(&reply, chunk, Some(&w))),
                    vec![Merged::Content(format!("end {tail}"))],
                    "{tail} {chunk:?}");
            }
        }
        // A bare header stuck onto a word inside a text message stays text.
        let glued = format!("xto=get_weather{MESSAGE}nope");
        let reply = format!(" to=user{MESSAGE}{glued}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(&reply, chunk, Some(&w))),
                vec![Merged::Content(glued.clone())],
                "{chunk:?}");
        }
    }

    /// Python's `test_bare_header_length_limit_matches_full_and_streaming`.
    #[test]
    fn test_bare_header_length_limit_matches_full_and_streaming() {
        let w = weather();
        let prefix = "to=user constrain=";
        let exact_n = BARE_HEADER_MAX - prefix.chars().count() - MESSAGE.chars().count();
        // Exact limit (with and without leading space): recognized identically whole and chunked.
        for lead in ["", " "] {
            let reply = format!(
                " to=self{MESSAGE}plan.{lead}{prefix}{}{MESSAGE}answer{EOT}",
                "a".repeat(exact_n));
            for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                assert_eq!(
                    merged(&parse_t(&reply, chunk, Some(&w))),
                    vec![Merged::Reasoning("plan.".into()), Merged::Content("answer".into())],
                    "{lead:?} {chunk:?}");
            }
        }
        // One character past limit: stays reasoning identically whole and chunked.
        for lead in ["", " "] {
            let over = format!("{lead}{prefix}{}{MESSAGE}answer", "a".repeat(exact_n + 1));
            let reply = format!(" to=self{MESSAGE}plan.{over}{EOT}");
            for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
                assert_eq!(
                    merged(&parse_t(&reply, chunk, Some(&w))),
                    vec![Merged::Reasoning(format!("plan.{over}"))],
                    "{lead:?} {chunk:?}");
            }
        }
        // A 500-char constrain value exceeds the 512-char core cap in both modes.
        let review_reply = format!(" to=self{MESSAGE}plan. to=user constrain={}{}answer{EOT}", "a".repeat(500), MESSAGE);
        assert_eq!(
            merged(&parse_t(&review_reply, Chunking::Fixed(1), Some(&w))),
            merged(&parse_t(&review_reply, Chunking::Whole, Some(&w))));
        // An overlong false bare header does not mask a valid short bare header after it.
        let after = format!(" to=a-{}-to=user{MESSAGE}ok", "b".repeat(500));
        let reply_after = format!(" to=self{MESSAGE}plan.{after}{EOT}");
        for chunk in chunkings(&[None, Some(1), Some(3), Some(7)]) {
            assert_eq!(
                merged(&parse_t(&reply_after, chunk, Some(&w))),
                merged(&parse_t(&reply_after, Chunking::Whole, Some(&w))),
                "{chunk:?}");
        }
        // The streaming holdback buffer stays strictly bounded at BARE_HEADER_MAX.
        let mut p = GlimmerParser::new(true, Some(&w), true);
        for ch in format!(" to=self{M_MESSAGE}plan. to=user constrain={} ", "a".repeat(2000))
            .chars()
        {
            p.feed(&ch.to_string());
            assert!(p.buf.chars().count() <= BARE_HEADER_MAX);
        }
    }

    // ─── JsonAnswer ─────────────────────────────────────────────────────────────────────────────

    /// Python's `test_an_update_is_not_part_of_a_json_answer`.
    #[test]
    fn test_an_update_is_not_part_of_a_json_answer() {
        let reply = format!(
            " to=self{MESSAGE}Add them.{EOM}{START}assistant to=commentary{MESSAGE}Adding.{EOM}\
             {START}assistant to=user{MESSAGE}{{\"n\": 5}}{EOT}");
        for (grammar, want) in [
            (
                Some(json!({"kind": "json_schema", "schema": {}})),
                vec![Merged::Reasoning("Add them.Adding.".into()), Merged::Content("{\"n\": 5}".into())],
            ),
            (
                Some(json!({"kind": "tools"})),
                vec![Merged::Reasoning("Add them.".into()), Merged::Content("Adding.{\"n\": 5}".into())],
            ),
            (
                None,
                vec![Merged::Reasoning("Add them.".into()), Merged::Content("Adding.{\"n\": 5}".into())],
            ),
        ] {
            let mut parser = MuseGlimmer::new().parser_for_prompt(&json!([]), None, true, None, true, grammar.as_ref());
            let mut events = parser.feed(&written(&reply));
            events.extend(parser.finish());
            assert_eq!(merged(&events), want, "{grammar:?}");
        }
    }

    // ─── QuotedMarkers ──────────────────────────────────────────────────────────────────────────

    fn text_of(events: &[Event]) -> (String, String) {
        let reasoning: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Reasoning)
            .map(|e| e.text.as_str())
            .collect();
        let content: String = events
            .iter()
            .filter(|e| e.kind == EventKind::Content)
            .map(|e| e.text.as_str())
            .collect();
        (reasoning, content)
    }

    const Q_CHUNKS: [Option<usize>; 5] = [None, Some(1), Some(2), Some(5), Some(11)];

    /// Python's `test_quoted_markers_stay_in_the_reasoning`.
    #[test]
    fn test_quoted_markers_stay_in_the_reasoning() {
        let quoted = "format: `<|eom|><|start|>assistant` suffix";
        let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=user{M_MESSAGE}OK{M_EOT}");
        for chunk in chunkings(&Q_CHUNKS) {
            assert_eq!(text_of(&parse_written(&reply, chunk, None)), (quoted.to_string(), "OK".to_string()), "{chunk:?}");
        }
    }

    /// Python's `test_a_quoted_message_marker_stays_in_the_reasoning`.
    #[test]
    fn test_a_quoted_message_marker_stays_in_the_reasoning() {
        let quoted = "the header ends at `<|message|>`";
        let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=user{M_MESSAGE}OK{M_EOT}");
        for chunk in chunkings(&Q_CHUNKS) {
            assert_eq!(text_of(&parse_written(&reply, chunk, None)), (quoted.to_string(), "OK".to_string()), "{chunk:?}");
        }
    }

    /// Python's `test_reasoning_that_quotes_markers_before_a_call`.
    #[test]
    fn test_reasoning_that_quotes_markers_before_a_call() {
        let w = weather();
        let quoted = "Key: reasoning_close = EOM + START + ROLE  i.e. `<|eom|><|start|>assistant` . That should work?";
        let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">Paris</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let reply = format!(" to=self{M_MESSAGE}{quoted}{M_EOM}{M_START}assistant to=get_weather{M_MESSAGE}{call}{M_EOT}");
        for chunk in chunkings(&Q_CHUNKS) {
            let events = parse_written(&reply, chunk, Some(&w));
            assert_eq!(text_of(&events), (quoted.to_string(), String::new()), "{chunk:?}");
            assert_eq!(
                merged(&events).last().unwrap(),
                &Merged::Call("get_weather".to_string(), json!({"city": "Paris"})),
                "{chunk:?}");
        }
    }

    /// Python's `test_quoted_markers_stay_in_the_answer_and_in_a_call`.
    #[test]
    fn test_quoted_markers_stay_in_the_answer_and_in_a_call() {
        let w = weather();
        let answer = "End the turn with `<|eot|>`, not `<|eom|>`.";
        let call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                    <atem:parameter name=\"city\">a<|eom|><|start|>b</atem:parameter>\n\
                    </atem:invoke>\n</atem:function_calls>";
        let reply = format!(" to=user{M_MESSAGE}{answer}{M_EOM}{M_START}assistant to=get_weather{M_MESSAGE}{call}{M_EOT}");
        for chunk in chunkings(&Q_CHUNKS) {
            let events = parse_written(&reply, chunk, Some(&w));
            assert_eq!(text_of(&events), (String::new(), answer.to_string()), "{chunk:?}");
            assert_eq!(
                merged(&events).last().unwrap(),
                &Merged::Call("get_weather".to_string(), json!({"city": "a<|eom|><|start|>b"})),
                "{chunk:?}");
        }
    }
}