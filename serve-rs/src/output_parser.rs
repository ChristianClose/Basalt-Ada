//! The streaming output parser: code tracking, the quote check and the incremental
//! [`OutputParser`].
//!
//! Faithful Rust port of `serve/output_parser.py` (minus `JsonPrefix`, which only the
//! Inkling2 dialect uses and which lands with that dialect). Feed the model's text deltas
//! to [`OutputParser::feed`]; get back [`Event`]s (reasoning text, content text, tool calls)
//! as they become unambiguous. A tag split across deltas is held until it is complete.
//!
//! Everything here is pure logic (no I/O), so it is unit-testable without the engine. The
//! text indices are byte offsets: every tag is ASCII, so a byte offset into the buffer is
//! also a valid character boundary, and the tool-call helpers already return byte offsets.
#![allow(dead_code)] // staged module: wired into the OpenAI handler as tool-call streaming lands.
#![allow(unused_imports)]

use crate::tool_calls::{
    dquote_count, strip_word_apostrophes, QUOTE_OPENERS, CALL_END, CALL_START, FUNC_END, FUNC_START,
    PARAM_END, PARAM_START, THINK_END, THINK_QUOTE_WINDOW, CLOSE_NONE, CLOSE_PENDING, call_end,
    decode_param, hold_back, may_reopen, param_end_info, parse_tool_call, tail, text_kinds,
    tool_properties, Event, EventKind, ToolCall,
};
use serde_json::{Map, Value};
use std::collections::HashMap;

// ─── Parser states ───────────────────────────────────────────────────────────

/// The channel the parser is reading: thinking, the answer, or inside a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParserState {
    Reasoning,
    Content,
    Call,
}

/// The parser state [`ServiceThink`'s continuation](crate::service_think) reads (Python's
/// `parser.state`): the channel the reply parser is in, named as Python names it. Only the parsers
/// of dialects whose `thinks_in_blocks` or `closes_message_for_call` is set are ever read there;
/// [`ReplyParserState::message_prefix`] defaults to `None` for the others. The remaining dialect
/// parsers (mistral5/gemma4/ernie55/hy4flash/glm5next/deepseek41) implement this when the Service
/// port needs them uniformly; none of their dialects sets either flag, so the continuation never
/// reads them.
pub trait ReplyParserState {
    /// The parser's state, named as Python names it: "reasoning", "content", "call", "header",
    /// "between", "name", "literal_call".
    fn state(&self) -> &'static str;
    /// Python's `parser.message_prefix()`: the prefix that finishes a truncated message header
    /// (museglimmer's message structure). `None` for a parser without messages.
    fn message_prefix(&self) -> Option<String> {
        None
    }
}

impl ReplyParserState for OutputParser {
    fn state(&self) -> &'static str {
        match self.state {
            ParserState::Reasoning => "reasoning",
            ParserState::Content => "content",
            ParserState::Call => "call",
        }
    }
}

/// The incremental reply parser a [`Dialect`](crate::dialect::Dialect) produces and
/// [`ServiceCore::run`](crate::service_core::ServiceCore) drives: `feed` and `finish` return the
/// events, and `buf` + [`ReplyParserState::state`] say where the stream is. This is the common
/// type behind [`Dialect::parser`](crate::dialect::Dialect::parser) — the Rust counterpart of
/// Python's `dialect.parser(...)`, which every model dialect implements, so a `Box<dyn Dialect>`
/// can hand back a parser without knowing its concrete type.
///
/// Python has ONE parser class family (`OutputParser` plus its `Qwen4Parser` subclass, alongside
/// the standalone `GlmParser`/`DeepseekParser`/…). Their Rust counterparts are separate structs
/// with slightly different `feed`/`finish` signatures (some take a `final_`/`capped` flag, some
/// do not). This trait is that common shape: each parser implements it by delegating to its own
/// inherent method, so `run` stays type-agnostic.
///
/// [`is_base`] is Python's `isinstance(parser, OutputParser)` — true for the base parser and its
/// subclasses (Qwen4's), false for the standalone parsers.
pub trait Parser: ReplyParserState {
    /// Python's `parser.feed(text)`: feed one piece of text, returning the events it completes.
    fn feed(&mut self, delta: &str) -> Vec<Event>;
    /// Python's `parser.finish()` / `parser.finish(capped=True)`: the parser's last events.
    fn finish(&mut self, capped: bool) -> Vec<Event>;
    /// Python's `parser.buf`: the text held back from the latest feed (an unfinished tag).
    fn buf(&self) -> &str;
    /// Python's `isinstance(parser, OutputParser)`: the base parser or a subclass of it.
    fn is_base(&self) -> bool;
    /// Python's `ends_in_a_quote(parser)`: whether the stream ends inside an open quote. Only the
    /// parsers that carry a [`CodeTracker`] (OutputParser and its subclasses) answer anything else;
    /// the default `false` keeps the standalone parsers behaviour-identical.
    fn ends_in_quote(&self) -> bool {
        false
    }
}

impl Parser for OutputParser {
    fn feed(&mut self, delta: &str) -> Vec<Event> {
        // The inherent `feed`'s `final_` flag: a live stream feed is never final. Inherent methods
        // shadow trait methods of the same name, so this is the inherent two-argument `feed`.
        self.feed(delta, false)
    }
    fn finish(&mut self, capped: bool) -> Vec<Event> {
        self.finish(capped)
    }
    fn buf(&self) -> &str {
        &self.buf
    }
    fn is_base(&self) -> bool {
        true
    }
    fn ends_in_quote(&self) -> bool {
        ends_in_a_quote(&self.tracker)
    }
}

/// Where a streamed tool call's body scan has reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanState {
    /// Reading the `<function=NAME>` open.
    Name,
    /// Between parameters, reading a `<parameter=` open or the `</function>` close.
    Between,
    /// Inside a string-typed parameter's value.
    Str,
    /// Inside a raw (non-string) parameter's value.
    Raw,
    /// The call is complete.
    Done,
}

/// A snapshot of the [`CodeTracker`]'s state, for speculative tracking that is rolled back.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Snap {
    fence: String,
    line: String,
    par_runs: usize,
    par_open: bool,
    prev_blank: bool,
    indented: bool,
    fence_inherited: bool,
    block_cont: bool,
    dquotes: usize,
}

// ─── CodeTracker ─────────────────────────────────────────────────────────────

/// How many backtick runs a line holds: "a `b` c" has two, "``x``" has two, "``x" has one.
fn backtick_runs(line: &str) -> usize {
    if !line.contains('`') {
        return 0;
    }
    let mut count = 0;
    let mut in_run = false;
    for c in line.chars() {
        if c == '`' {
            if !in_run {
                count += 1;
                in_run = true;
            }
        } else {
            in_run = false;
        }
    }
    count
}

/// Count the leading `c` characters of `s` (Python's `len(s) - len(s.lstrip(c))`).
fn count_leading(s: &[char], c: char) -> usize {
    s.iter().take_while(|&&x| x == c).count()
}

/// What the answer text that has gone out leaves open: a code fence, the current line, the
/// backtick runs of the current paragraph, whether the current line is inside an indented
/// code block, and the double quotes of the finished lines. A tag opening inside code is a
/// quoted example, text.
#[derive(Debug, Clone)]
pub struct CodeTracker {
    /// The open code fence (``` or ~~~), empty when none is open.
    pub fence: String,
    /// The runs of backticks the current paragraph holds.
    pub par_runs: usize,
    /// The run that opened the last backtick span ended its line (an open inline span).
    pub par_open: bool,
    /// The pieces of the current (unfinished) line.
    line_parts: Vec<String>,
    /// The previous finished line was blank.
    prev_blank: bool,
    /// The current line is inside an indented code block.
    indented: bool,
    /// The fence is the thinking's, still open where the answer began.
    pub fence_inherited: bool,
    /// The answer wrote a line of that (indented) block since the thinking ended.
    pub block_cont: bool,
    /// Unescaped double quotes on the lines the text has finished.
    pub dquotes: usize,
}

impl CodeTracker {
    /// A tracker with nothing open.
    pub fn new() -> Self {
        Self {
            fence: String::new(),
            par_runs: 0,
            par_open: false,
            line_parts: Vec::new(),
            prev_blank: false,
            indented: false,
            fence_inherited: false,
            block_cont: false,
            dquotes: 0,
        }
    }

    /// The current (unfinished) line: the accumulated pieces joined.
    pub fn line(&self) -> String {
        if self.line_parts.is_empty() {
            String::new()
        } else {
            self.line_parts.concat()
        }
    }

    /// Replace the current line with `value` (Python's `line` setter).
    fn set_line(&mut self, value: &str) {
        self.line_parts.clear();
        if !value.is_empty() {
            self.line_parts.push(value.to_string());
        }
    }

    /// Forget the current line and the open spans. `keep_fence`: the fence the text is inside
    /// still holds, so the answer's fence lines pair up as the model wrote them. Such a fence is
    /// the thinking's and never hides a call.
    pub fn reset_track(&mut self, keep_fence: bool) {
        if !keep_fence {
            self.fence = String::new();
        }
        self.fence_inherited = !self.fence.is_empty();
        self.line_parts = Vec::new();
        self.par_runs = 0;
        self.par_open = false;
        self.prev_blank = false;
        self.indented = false;
        self.block_cont = false;
        self.dquotes = 0;
    }

    /// Capture the current state for a speculative [`restore`](Self::restore).
    pub(crate) fn snap(&self) -> Snap {
        Snap {
            fence: self.fence.clone(),
            line: self.line(),
            par_runs: self.par_runs,
            par_open: self.par_open,
            prev_blank: self.prev_blank,
            indented: self.indented,
            fence_inherited: self.fence_inherited,
            block_cont: self.block_cont,
            dquotes: self.dquotes,
        }
    }

    /// Roll the state back to a [`snap`](Self::snap).
    pub(crate) fn restore(&mut self, snap: &Snap) {
        self.fence = snap.fence.clone();
        self.set_line(&snap.line);
        self.par_runs = snap.par_runs;
        self.par_open = snap.par_open;
        self.prev_blank = snap.prev_blank;
        self.indented = snap.indented;
        self.fence_inherited = snap.fence_inherited;
        self.block_cont = snap.block_cont;
        self.dquotes = snap.dquotes;
    }

    /// Follow the answer text that has gone out: the open code fence (``` or ~~~), the current
    /// line, the runs of backticks the current paragraph holds, whether the run that opened the
    /// last one ended its line, and the unescaped double quotes of the finished lines.
    pub fn track(&mut self, text: &str) {
        if !text.contains('\n') {
            if !text.is_empty() {
                self.line_parts.push(text.to_string());
            }
            return;
        }
        let parts: Vec<&str> = text.split('\n').collect();
        let last = parts.len() - 1;
        for k in 0..last {
            let part = parts[k];
            let line: String = if !self.line_parts.is_empty() {
                if !part.is_empty() {
                    self.line_parts.push(part.to_string());
                }
                let joined = self.line_parts.concat();
                self.line_parts.clear();
                joined
            } else {
                part.to_string()
            };
            self.track_line(&line);
        }
        let tail = parts[last];
        if !tail.is_empty() {
            self.line_parts.push(tail.to_string());
        }
    }

    /// Fold one finished line into the tracking state (the body of [`track`](Self::track)).
    fn track_line(&mut self, line: &str) {
        if line.contains('"') {
            self.dquotes += dquote_count(line);
        }
        let s: Vec<char> = line.chars().collect();
        // lstrip: drop leading whitespace.
        let ws = s.iter().take_while(|c| c.is_whitespace()).count();
        let s = &s[ws..];
        let was_fenced = !self.fence.is_empty();

        if !self.fence.is_empty() {
            let fence_char = self.fence.chars().next().unwrap_or('`');
            let run = count_leading(s, fence_char);
            let fence_len = self.fence.chars().count();
            let rest: String = s[run..].iter().collect();
            let closes = run >= fence_len && rest.trim().is_empty();
            if closes && (!self.fence_inherited || self.block_cont) {
                // The thinking's block, picked up by the answer and closed where it wrote it.
                self.fence = String::new();
                self.fence_inherited = false;
            } else if s.len() >= 3 && ((s[0] == '`' && s[1] == '`' && s[2] == '`')
                || (s[0] == '~' && s[1] == '~' && s[2] == '~'))
            {
                // The answer opens a block of its own: another character, or a marker behind
                // which the thinking's abandoned fence was.
                let first = s[0];
                let opener = count_leading(s, first);
                let triple: String = std::iter::repeat(first).take(3).collect();
                let after_opener: String = s[opener..].iter().collect();
                if !after_opener.contains(&triple) {
                    self.fence = std::iter::repeat(first).take(opener).collect();
                    self.fence_inherited = false;
                }
            }
        } else if s.len() >= 3 && ((s[0] == '`' && s[1] == '`' && s[2] == '`')
            || (s[0] == '~' && s[1] == '~' && s[2] == '~'))
        {
            let first = s[0];
            let run = count_leading(s, first);
            let triple: String = std::iter::repeat(first).take(3).collect();
            let after_run: String = s[run..].iter().collect();
            if !after_run.contains(&triple) {
                self.fence = std::iter::repeat(first).take(run).collect();
                self.fence_inherited = false;
            }
        } else if s.is_empty() {
            // A paragraph ends here.
            self.par_runs = 0;
            self.par_open = false;
        } else if line.contains('`') {
            let runs = backtick_runs(line);
            self.par_runs += runs;
            if runs > 0 {
                self.par_open = line.ends_with('`');
            }
        }

        if self.fence_inherited && !s.is_empty() {
            // A line of the block the answer picked up, or of the answer's own prose: only the
            // first lets a bare marker behind it close the thinking's block.
            self.block_cont = s[0].is_whitespace();
        }

        // An indented (four spaces or a tab) code block starts after a blank line and runs
        // until a line that is not indented; a call written in one is an example, not a call.
        let indented_line = line.starts_with("    ") || line.starts_with('\t');
        if was_fenced || !self.fence.is_empty() {
            self.prev_blank = false;
            self.indented = false;
        } else if s.is_empty() {
            self.prev_blank = true;
        } else if indented_line {
            self.indented = self.prev_blank || self.indented;
            self.prev_blank = false;
        } else {
            self.prev_blank = false;
            self.indented = false;
        }
    }

    /// The current line is part of an indented code block: four spaces or a tab, after a blank
    /// line or another such line.
    fn in_indented_block(&self) -> bool {
        (self.prev_blank || self.indented)
            && {
                let line = self.line();
                line.starts_with("    ") || line.starts_with('\t')
            }
    }

    /// The text so far leaves the next character inside a code fence, an indented code block, or
    /// inline code. A fence the thinking left open does not count: that one is for pairing the
    /// answer's fence lines, and a call after it is the model's own.
    pub fn in_code(&self, fences: bool) -> bool {
        if (fences && !self.fence.is_empty() && !self.fence_inherited) || self.in_indented_block()
        {
            return true;
        }
        let line = self.line();
        let line_runs = backtick_runs(&line);
        if self.par_runs % 2 == 1 && self.par_open {
            return line_runs % 2 == 0;
        }
        line_runs % 2 == 1
    }
}

// ─── ends_in_a_quote ─────────────────────────────────────────────────────────

/// The answer so far ends just inside a quote the model opened: one quote character whose count
/// on its line is odd. A quote that closes one, as at the end of an answer wrapped in quotes,
/// opens nothing. An apostrophe inside a word is no quote at all.
pub fn ends_in_a_quote(tracker: &CodeTracker) -> bool {
    let line = tracker.line();
    if line.is_empty() {
        return false;
    }
    let chars: Vec<char> = line.chars().collect();
    let last = *chars.last().unwrap();
    if last != '"' && last != '\'' && last != '`' {
        return false;
    }
    let quote = last;
    // ``` or "" is no opening quote: exactly one trailing quote character.
    let trailing = chars.iter().rev().take_while(|&&c| c == quote).count();
    if trailing != 1 {
        return false;
    }
    // The character before the quote (line[-2:-1]); empty when the line is just the quote.
    let before: Option<char> = if chars.len() >= 2 {
        Some(chars[chars.len() - 2])
    } else {
        None
    };
    if quote != '`' && matches!(before, Some('.' | '!' | '?')) {
        return false; // it closes the sentence's quote
    }
    if quote == '"' {
        let before_is_opener = matches!(before, Some(c) if QUOTE_OPENERS.contains(&c) || c == '=' || c == ',');
        if !before_is_opener {
            let total = tracker.dquotes + dquote_count(&line);
            if total % 2 == 0 {
                return false; // it closes a quote an earlier line opened
            }
        }
    }
    let counted: String = if quote == '\'' {
        strip_word_apostrophes(&line)
    } else {
        line.clone()
    };
    counted.chars().filter(|&c| c == quote).count() % 2 == 1
}
// ─── Python-compatible JSON string escaping ──────────────────────────────────

/// Python's `json.dumps(s)[1:-1]`: the JSON-escaped content of `s` without the surrounding
/// quotes. Non-ASCII is escaped as `\uXXXX` (Python's `ensure_ascii` default), matching the
/// streamed `tool_args` the Python parser emits.
pub(crate) fn json_str_inner(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c if (c as u32) < 0x7f => out.push(c),
            c if (c as u32) <= 0xFFFF => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => {
                let cp = c as u32;
                let hi = 0xD800 + ((cp - 0x10000) >> 10);
                let lo = 0xDC00 + ((cp - 0x10000) & 0x3FF);
                out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
            }
        }
    }
    out
}

// ─── OutputParser ────────────────────────────────────────────────────────────

/// Incremental parser of model text: feed deltas, get events; a split tag is held until it is
/// complete.
pub struct OutputParser {
    pub(crate) tracker: CodeTracker,
    pub(crate) state: ParserState,
    pub(crate) buf: String,
    lead: bool,
    /// A call ended the thinking before its `</think>` (Qwen's own parsers take one).
    pub(crate) think_open: bool,
    /// The last reasoning characters sent (the mention check's context).
    rtail: String,
    pub(crate) schemas: HashMap<String, Value>,
    /// Also report a call while it is written (tool_start / tool_args) before tool_call.
    stream_tools: bool,
    // The tags as the fed text spells them; a dialect may replace them with control-token marks.
    pub(crate) think_close: String,
    pub(crate) call_open: String,
    pub(crate) call_close: String,
    /// Newlines after `</think>` and before a call are not the answer's text.
    pub(crate) trim_newlines: bool,
    /// The tags are the Detokenizer's marks of control tokens, so each one is the model's token.
    pub(crate) by_id: bool,
    /// Deltas held back from `buf` (Python's `_call_parts`): the Qwen4 parser appends a held
    /// call's text here across feeds; `flush_call_parts` joins it into `buf` on the next read,
    /// exactly as Python's `buf` property getter does. The base itself appends call-state deltas
    /// straight to `buf`, so only a subclass ever fills this.
    pub(crate) call_parts: Vec<String>,
    /// Python's `_hold` is a virtual method; `Qwen4Parser` overrides it (its orphan-close hold).
    /// The base's hold sites call `hold`, which consults this hook when a subclass installs one.
    /// `+ Send`: the parser is held across an await in the streaming handler's spawned task.
    pub(crate) hold_hook: Option<Box<dyn Fn(&OutputParser, &str, &[&str]) -> usize + Send>>,
    // Streaming tool-call scan state.
    sp: usize,
    ss: ScanState,
    pub(crate) scall: Option<ToolCall>,
    sfirst: bool,
    sval_started: bool,
    sdeclared: Map<String, Value>,
    spname: String,
    svstart: usize,
    call_has_end: bool,
    call_check: bool,
    call_tail: String,
    call_open_tail: String,
    scan_tail: Option<String>,
    param_has_end: bool,
    param_wait_tags: bool,
    param_tail: String,
}

impl OutputParser {
    /// A parser for a reply. `thinking`: the reply opens in the reasoning channel. `tools`: the
    /// offered tool schemas (each carrying its `name`). `stream_tools`: report a call's pieces
    /// as they are written.
    pub fn new(thinking: bool, tools: &[Value], stream_tools: bool) -> Self {
        let mut schemas = HashMap::new();
        for tool in tools {
            if let Some(name) = tool.get("name").and_then(|v| v.as_str()) {
                schemas.insert(name.to_string(), tool.clone());
            }
        }
        let mut parser = Self {
            tracker: CodeTracker::new(),
            state: if thinking { ParserState::Reasoning } else { ParserState::Content },
            buf: String::new(),
            lead: false,
            think_open: false,
            rtail: String::new(),
            schemas,
            stream_tools,
            think_close: THINK_END.to_string(),
            call_open: CALL_START.to_string(),
            call_close: CALL_END.to_string(),
            trim_newlines: true,
            by_id: false,
            call_parts: Vec::new(),
            hold_hook: None,
            sp: 0,
            ss: ScanState::Name,
            scall: None,
            sfirst: true,
            sval_started: false,
            sdeclared: Map::new(),
            spname: String::new(),
            svstart: 0,
            call_has_end: false,
            call_check: false,
            call_tail: String::new(),
            call_open_tail: String::new(),
            scan_tail: None,
            param_has_end: false,
            param_wait_tags: false,
            param_tail: String::new(),
        };
        parser.tracker.reset_track(false);
        parser.reset_scan();
        parser
    }

    /// Reset the streaming tool-call scan state.
    fn reset_scan(&mut self) {
        self.sp = 0;
        self.ss = ScanState::Name;
        self.scall = None;
        self.sfirst = true;
        self.sval_started = false;
        self.sdeclared = Map::new();
        self.spname = String::new();
        self.svstart = 0;
        self.call_parts.clear();
        self.call_has_end = false;
        self.call_check = false;
        self.call_tail = String::new();
        self.call_open_tail = String::new();
        self.scan_tail = None;
        self.param_has_end = false;
        self.param_wait_tags = false;
        self.param_tail = String::new();
    }

    /// A reasoning event for text going out; remembers its last characters for the mention check,
    /// and tracks its fences and inline spans.
    pub(crate) fn reasoning(&mut self, text: &str) -> Event {
        if !text.is_empty() {
            let mut combined = std::mem::take(&mut self.rtail);
            combined.push_str(text);
            let chars: Vec<char> = combined.chars().collect();
            let skip = chars.len().saturating_sub(THINK_QUOTE_WINDOW);
            self.rtail = chars[skip..].iter().collect();
            self.tracker.track(text);
        }
        Event::reasoning(text.to_string())
    }

    /// Whether the `</think>` at `self.buf[i]` is the model mentioning the tag while it thinks:
    /// inside a pair of quotes, right after a quote that opens a quotation, or after a typed
    /// `\n` with a quote just before it. `None` while the character after it has not arrived.
    fn quoted_think_end(&self, i: usize) -> Option<bool> {
        let buf_head = &self.buf[..i];
        let context: String = if i >= 2 {
            buf_head.to_string()
        } else {
            let mut c = self.rtail.clone();
            c.push_str(buf_head);
            c
        };
        let line_full = {
            let mut s = self.tracker.line();
            s.push_str(buf_head);
            s
        };
        let line: String = line_full.rsplit('\n').next().unwrap_or("").to_string();
        if !line.trim_matches(|c| c == ' ' || c == '\t').is_empty()
            && self.tracker.fence.is_empty()
            && (line.matches('"').count() % 2 == 1 || line.matches('\'').count() % 2 == 1)
        {
            let after_here = &self.buf[i + self.think_close.len()..];
            if after_here.is_empty() || r"\n".starts_with(after_here) {
                return None;
            }
            if after_here.starts_with(r"\n") {
                return Some(true);
            }
        }
        let context_chars: Vec<char> = context.chars().collect();
        let before: Option<char> = context_chars.last().copied();
        if !matches!(before, Some('"') | Some('\'') | Some('`')) {
            let last2: String = context_chars.iter().rev().take(2).copied().collect::<Vec<_>>().into_iter().rev().collect();
            let has_quote_in_window = context_chars
                .iter()
                .rev()
                .take(THINK_QUOTE_WINDOW)
                .any(|&c| c == '"' || c == '\'' || c == '`');
            if last2 == r"\n" && has_quote_in_window {
                let after = &self.buf[i + self.think_close.len()..];
                if after.is_empty() {
                    return None;
                }
                let first = after.chars().next().unwrap();
                return Some(first != '\r' && first != '\n');
            }
            return Some(false);
        }
        let before = before.unwrap();
        let after = &self.buf[i + self.think_close.len()..];
        if after.is_empty() {
            return None;
        }
        let after_first = after.chars().next().unwrap();
        if after_first == before {
            if before == '`' {
                let after_chars: Vec<char> = after.chars().collect();
                let run = after_chars.iter().take_while(|&&c| c == '`').count();
                if run == after_chars.len() && run < 3 {
                    return None;
                }
                if run >= 3 {
                    return Some(false);
                }
            }
            return Some(true);
        }
        // opens = context[-2:-1] in ("", "\n", *_QUOTE_OPENERS)
        let second_last: Option<char> = if context_chars.len() >= 2 {
            Some(context_chars[context_chars.len() - 2])
        } else {
            None
        };
        let opens = match second_last {
            None => true,
            Some(c) => c == '\n' || QUOTE_OPENERS.contains(&c),
        };
        Some(opens && after_first != '\r' && after_first != '\n')
    }

    /// The length to hold back from `text` so a split tag is not mistaken for text. Python's
    /// `_hold` is a virtual method; `Qwen4Parser` overrides it (its orphan-close hold), so the
    /// base consults the hook a subclass installs in `hold_hook` when there is one.
    fn hold(&self, text: &str, tags: &[&str]) -> usize {
        if let Some(hook) = &self.hold_hook {
            return hook(self, text, tags);
        }
        hold_back(text, tags)
    }

    /// Python's `buf` getter flush: the deltas a subclass held in `call_parts` join `buf` here.
    /// The base appends call-state deltas straight to `buf`, so only a subclass ever fills
    /// `call_parts`; this is the single place its held text becomes visible.
    pub(crate) fn flush_call_parts(&mut self) {
        if !self.call_parts.is_empty() {
            let held: String = self.call_parts.concat();
            self.buf.push_str(&held);
            self.call_parts.clear();
        }
    }

    /// Where the open call's body ends in `self.buf` (at its close tag); `None`: not yet.
    fn call_end_at(&self, final_: bool) -> Option<usize> {
        if self.by_id {
            self.buf.find(&self.call_close)
        } else {
            call_end(&self.buf, final_)
        }
    }

    /// Enter the call whose opening tag is at `self.buf[i]`.
    fn open_call(&mut self, i: usize) {
        let open_len = self.call_open.len();
        self.buf = self.buf[i + open_len..].to_string();
        self.state = ParserState::Call;
        self.call_has_end = self.buf.contains(&self.call_close);
        self.call_check = self.call_has_end;
        self.call_tail = tail(&self.buf, &self.call_close).to_string();
        self.call_open_tail = tail(&self.buf, &self.call_open).to_string();
        self.scan_tail = Some(self.buf.clone());
    }

    /// Close the JSON of a streamed call that ended without a clean `</function>`.
    fn close_scan(&mut self) -> Vec<Event> {
        let mut out = Vec::new();
        let scall = match &self.scall {
            Some(c) => c.clone(),
            None => return out,
        };
        if self.ss == ScanState::Done {
            return out;
        }
        let mut tail = String::new();
        if self.ss == ScanState::Str {
            tail.push('"');
        } else if self.ss == ScanState::Raw {
            let rest = self.buf[self.sp..].trim_matches('\n').to_string();
            tail.push_str(&serde_json::to_string(&rest).unwrap_or_default());
        }
        tail.push('}');
        out.push(Event::with_call(EventKind::ToolArgs, tail, Some(scall)));
        self.ss = ScanState::Done;
        out
    }

    /// Advance the streaming view of the call body, emitting `tool_start` / `tool_args` pieces.
    fn scan(&mut self, final_: bool) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        if !final_ && self.param_wait_tags {
            return out;
        }
        loop {
            if self.ss == ScanState::Done {
                return out;
            }
            if self.ss == ScanState::Name {
                let rest: String = self
                    .scan_tail
                    .clone()
                    .unwrap_or_else(|| self.buf[self.sp..].to_string());
                let a = match rest.find(FUNC_START) {
                    Some(p) => p,
                    None => return out,
                };
                let b = match rest[a + FUNC_START.len()..].find('>') {
                    Some(p) => a + FUNC_START.len() + p,
                    None => return out,
                };
                let name = rest[a + FUNC_START.len()..b].to_string();
                let had_tail = self.scan_tail.is_some();
                let new_tail = rest[b + 1..].to_string();

                self.scall = Some(ToolCall::new(name.clone(), Map::new()));
                self.sdeclared = tool_properties(self.schemas.get(&name));
                let call = self.scall.clone();
                out.push(Event::with_call(EventKind::ToolStart, String::new(), call));
                let call = self.scall.clone();
                out.push(Event::with_call(EventKind::ToolArgs, "{".to_string(), call));
                self.sp += b + 1;
                self.ss = ScanState::Between;
                if had_tail {
                    self.scan_tail = Some(new_tail);
                }
            } else if self.ss == ScanState::Between {
                let rest: String = self
                    .scan_tail
                    .clone()
                    .unwrap_or_else(|| self.buf[self.sp..].to_string());
                let stripped = rest.trim_start().to_string();
                self.sp += rest.len() - stripped.len();
                if self.scan_tail.is_some() {
                    self.scan_tail = Some(stripped.clone());
                }
                if stripped.starts_with(PARAM_START) {
                    let b = match stripped.find('>') {
                        Some(p) => p,
                        None => return out,
                    };
                    let pname = stripped[PARAM_START.len()..b].to_string();
                    let separator = if self.sfirst { "" } else { "," };
                    let piece = format!("{}{}:", separator, serde_json::to_string(&pname).unwrap_or_default());
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, piece, call));
                    self.sfirst = false;
                    self.sp += b + 1;
                    self.spname = pname.clone();
                    let after_hdr = stripped[b + 1..].to_string();
                    let (text, null) = text_kinds(self.sdeclared.get(&pname));
                    if text && !null {
                        let call = self.scall.clone();
                        out.push(Event::with_call(EventKind::ToolArgs, "\"".to_string(), call));
                        self.ss = ScanState::Str;
                        self.sval_started = false;
                        self.param_has_end = false;
                        self.param_wait_tags = false;
                        self.scan_tail = Some(after_hdr);
                    } else {
                        self.ss = ScanState::Raw;
                        self.scan_tail = None;
                        self.param_has_end = after_hdr.contains(PARAM_END);
                        self.param_wait_tags = false;
                        self.param_tail = tail(&after_hdr, PARAM_END).to_string();
                    }
                } else if stripped.starts_with(FUNC_END) {
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, "}".to_string(), call));
                    self.sp += FUNC_END.len();
                    self.ss = ScanState::Done;
                    self.scan_tail = None;
                    self.param_has_end = false;
                    self.param_wait_tags = false;
                    self.param_tail = String::new();
                } else {
                    return out; // a tag still arriving: wait
                }
            } else if self.ss == ScanState::Str {
                if !final_ && self.scan_tail.is_some() && !self.param_has_end {
                    let mut rest = self.scan_tail.clone().unwrap_or_default();
                    if !self.sval_started {
                        if rest.is_empty() {
                            return out;
                        }
                        if rest.starts_with('\n') {
                            self.sp += 1;
                            rest = rest[1..].to_string();
                        }
                        self.sval_started = true;
                        self.svstart = self.sp;
                    }
                    if !rest.contains(PARAM_END) {
                        let mut safe = rest.len() - self.hold(&rest, &[PARAM_END]);
                        if safe > 0 && rest[..safe].chars().next_back() == Some('\n') {
                            safe -= 1;
                        }
                        if safe > 0 {
                            let call = self.scall.clone();
                            out.push(Event::with_call(EventKind::ToolArgs, json_str_inner(&rest[..safe]), call));
                            self.sp += safe;
                            rest = rest[safe..].to_string();
                        }
                        self.scan_tail = Some(rest);
                        return out;
                    }
                }
                let buf = self.buf.clone();
                let mut rest: String = buf[self.sp..].to_string();
                if !self.sval_started {
                    if rest.is_empty() {
                        return out;
                    }
                    if rest.starts_with('\n') {
                        self.sp += 1;
                        rest = rest[1..].to_string();
                    }
                    self.sval_started = true;
                    self.svstart = self.sp;
                }
                let (mut end, wait_tags) = if rest.contains(PARAM_END) {
                    let name = self.spname.as_str();
                    let close = self.call_close.as_str();
                    let opener = self.call_open.as_str();
                    param_end_info(&buf[self.svstart..], final_, Some(name), close, opener)
                } else {
                    (CLOSE_NONE, false)
                };
                if end >= 0 {
                    end -= (self.sp - self.svstart) as i64;
                }
                if end >= 0 {
                    let end_usize = end as usize;
                    let mut value = &rest[..end_usize];
                    if let Some(v) = value.strip_suffix('\n') {
                        value = v;
                    }
                    let call = self.scall.clone();
                    out.push(Event::with_call(
                        EventKind::ToolArgs,
                        format!("{}\"", json_str_inner(value)),
                        call,
                    ));
                    self.sp += end_usize + PARAM_END.len();
                    self.ss = ScanState::Between;
                    self.param_has_end = false;
                    self.param_wait_tags = false;
                    self.scan_tail = Some(self.buf[self.sp..].to_string());
                    continue;
                }
                // an undecided </parameter> is held from its start
                let mut safe: usize = if end == CLOSE_PENDING {
                    rest.find(PARAM_END).unwrap_or(0)
                } else {
                    rest.len() - self.hold(&rest, &[PARAM_END])
                };
                if safe > 0 && rest[..safe].chars().next_back() == Some('\n') {
                    safe -= 1;
                }
                if safe > 0 {
                    let call = self.scall.clone();
                    out.push(Event::with_call(EventKind::ToolArgs, json_str_inner(&rest[..safe]), call));
                    self.sp += safe;
                }
                let rem = buf[self.sp..].to_string();
                self.param_has_end = rem.contains(PARAM_END);
                self.param_wait_tags = !final_ && end == CLOSE_PENDING && wait_tags;
                self.param_tail = tail(&rem, PARAM_END).to_string();
                self.scan_tail = if self.param_has_end { None } else { Some(rem) };
                return out;
            } else if self.ss == ScanState::Raw {
                if !final_ && !self.param_has_end {
                    return out;
                }
                let buf = self.buf.clone();
                let rest: String = buf[self.sp..].to_string();
                let keep_reopen = may_reopen(self.sdeclared.get(&self.spname), &rest);
                let (end, wait_tags) = {
                    let name: Option<&str> = if keep_reopen {
                        Some(self.spname.as_str())
                    } else {
                        None
                    };
                    if rest.contains(PARAM_END) {
                        param_end_info(&rest, final_, name, &self.call_close, &self.call_open)
                    } else {
                        (CLOSE_NONE, false)
                    }
                };
                if end < 0 {
                    if !final_ {
                        if end == CLOSE_NONE {
                            self.param_has_end = false;
                            self.param_wait_tags = false;
                            self.param_tail = tail(&rest, PARAM_END).to_string();
                        } else if wait_tags {
                            self.param_wait_tags = true;
                            self.param_tail = tail(&rest, PARAM_END).to_string();
                        }
                    }
                    return out;
                }
                let end_usize = end as usize;
                let mut value = &rest[..end_usize];
                if let Some(v) = value.strip_prefix('\n') {
                    value = v;
                }
                if let Some(v) = value.strip_suffix('\n') {
                    value = v;
                }
                let decoded = decode_param(value, self.sdeclared.get(&self.spname));
                let call = self.scall.clone();
                out.push(Event::with_call(
                    EventKind::ToolArgs,
                    serde_json::to_string(&decoded).unwrap_or_default(),
                    call,
                ));
                self.sp += end_usize + PARAM_END.len();
                self.ss = ScanState::Between;
                self.param_has_end = false;
                self.param_wait_tags = false;
                self.scan_tail = Some(self.buf[self.sp..].to_string());
            } else {
                return out;
            }
        }
    }

    /// Feed the model's text delta; return the events it completes. `final_: true` on the last
    /// delta resolves every held tag.
    pub fn feed(&mut self, delta: &str, final_: bool) -> Vec<Event> {
        // ── Phase 1: absorb the delta, holding a call body until its close is known ──
        if self.state == ParserState::Call {
            if !delta.is_empty() {
                let chunk_end = format!("{}{}", self.call_tail, delta);
                let got_call_end = chunk_end.contains(&self.call_close);
                if got_call_end {
                    self.call_has_end = true;
                    self.call_check = true;
                }
                self.call_tail = tail(&chunk_end, &self.call_close).to_string();
                let chunk_open = format!("{}{}", self.call_open_tail, delta);
                let got_call_start = chunk_open.contains(&self.call_open);
                if self.call_has_end && got_call_start {
                    self.call_check = true;
                }
                self.call_open_tail = tail(&chunk_open, &self.call_open).to_string();
                self.buf.push_str(delta);
                if self.stream_tools {
                    if self.param_wait_tags {
                        let pchunk = format!("{}{}", self.param_tail, delta);
                        let got_param_end = pchunk.contains(PARAM_END);
                        self.param_tail = tail(&pchunk, PARAM_END).to_string();
                        if got_param_end || got_call_end || got_call_start {
                            self.param_wait_tags = false;
                        }
                    } else if self.ss == ScanState::Raw {
                        if !self.param_has_end {
                            let pchunk = format!("{}{}", self.param_tail, delta);
                            if pchunk.contains(PARAM_END) {
                                self.param_has_end = true;
                            }
                            self.param_tail = tail(&pchunk, PARAM_END).to_string();
                        }
                    } else if self.scan_tail.is_some() {
                        let st = self.scan_tail.take().unwrap_or_default();
                        self.scan_tail = Some(format!("{}{}", st, delta));
                    }
                }
                if !self.stream_tools && !final_ && !self.call_check {
                    return Vec::new();
                }
            } else if !self.stream_tools && !final_ && !self.call_check {
                return Vec::new();
            }
        } else {
            // Python's non-call branch merges any call parts the subclass held first.
            self.flush_call_parts();
            self.buf.push_str(delta);
        }

        // ── Phase 2: resolve tags into events ──
        let mut out: Vec<Event> = Vec::new();
        loop {
            if self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open) {
                if self.lead {
                    let stripped = self.buf.trim_start_matches('\n').to_string();
                    if stripped.is_empty() {
                        self.buf = String::new();
                        return out;
                    }
                    self.buf = stripped;
                    self.lead = false;
                }
                let i = self.buf.find(&self.think_close);
                let c = self.buf.find(&self.call_open);
                if let Some(c_idx) = c {
                    let call_first = match i {
                        None => true,
                        Some(i_val) => c_idx < i_val,
                    };
                    if call_first {
                        // A call the model wrote inside its thinking ends the thinking, as Qwen's
                        // own parsers take one: at the start of a line, outside code, with the
                        // `<function=` behind it.
                        let snap = self.tracker.snap();
                        let head = self.buf[..c_idx].to_string();
                        self.tracker.track(&head);
                        let opens = !self.tracker.in_code(true) && self.tracker.line().trim().is_empty();
                        self.tracker.restore(&snap);
                        let rest: String = if opens {
                            self.buf[c_idx + self.call_open.len()..].trim_start().to_string()
                        } else {
                            String::new()
                        };
                        if opens
                            && rest.chars().count() < FUNC_START.chars().count()
                            && FUNC_START.starts_with(&rest)
                        {
                            return out; // the name has not arrived: hold until it does
                        }
                        if !(opens && rest.starts_with(FUNC_START)) {
                            let cut = c_idx + self.call_open.len();
                            let head = self.buf[..cut].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                            self.buf = self.buf[cut..].to_string();
                            continue;
                        }
                        if c_idx > 0 {
                            let head = self.buf[..c_idx].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                        }
                        self.state = ParserState::Content;
                        self.lead = false;
                        self.think_open = true;
                        self.tracker.reset_track(false);
                        self.open_call(c_idx);
                        continue;
                    }
                }
                let i_idx = match i {
                    None => {
                        let keep = self.hold(&self.buf, &[&self.think_close, &self.call_open]);
                        if self.buf.len() > keep {
                            let cut = self.buf.len() - keep;
                            let head = self.buf[..cut].to_string();
                            let evt = self.reasoning(&head);
                            out.push(evt);
                            self.buf = self.buf[cut..].to_string();
                        }
                        return out;
                    }
                    Some(v) => v,
                };
                let quoted: Option<bool> = if self.by_id {
                    Some(false)
                } else {
                    self.quoted_think_end(i_idx)
                };
                if quoted.is_none() {
                    if i_idx > 0 {
                        let head = self.buf[..i_idx].to_string();
                        let evt = self.reasoning(&head);
                        out.push(evt);
                        self.buf = self.buf[i_idx..].to_string();
                    }
                    return out;
                }
                if quoted == Some(true) {
                    let cut = i_idx + self.think_close.len();
                    let head = self.buf[..cut].to_string();
                    let evt = self.reasoning(&head);
                    out.push(evt);
                    self.buf = self.buf[cut..].to_string();
                    continue;
                }
                // A real `</think>`: the thinking ends here.
                if i_idx > 0 {
                    let head = self.buf[..i_idx].to_string();
                    let evt = self.reasoning(&head);
                    out.push(evt);
                }
                let cut = i_idx + self.think_close.len();
                self.buf = self.buf[cut..].to_string();
                self.state = ParserState::Content;
                self.lead = self.trim_newlines;
                self.think_open = false;
                self.tracker.track("\n");
                self.tracker.reset_track(true);
            } else if self.state == ParserState::Content {
                if self.lead {
                    let stripped = self.buf.trim_start_matches('\n').to_string();
                    if stripped.is_empty() {
                        self.buf = String::new();
                        return out;
                    }
                    self.buf = stripped;
                    self.lead = false;
                }
                let i_idx = match self.buf.find(&self.call_open) {
                    None => {
                        // Hold a partial tag and the newlines before it: a following call drops them.
                        let mut j = self.buf.len() - self.hold(&self.buf, &[&self.call_open]);
                        while self.trim_newlines && j > 0 && self.buf[..j].chars().next_back() == Some('\n') {
                            j -= 1;
                        }
                        if j > 0 {
                            let head = self.buf[..j].to_string();
                            self.tracker.track(&head);
                            out.push(Event::content(head));
                            self.buf = self.buf[j..].to_string();
                        }
                        return out;
                    }
                    Some(v) => v,
                };
                if !self.by_id {
                    // An opener inside a code fence or inline code is a quoted example: text.
                    let snap = self.tracker.snap();
                    let head = self.buf[..i_idx].to_string();
                    self.tracker.track(&head);
                    let in_code = self.tracker.in_code(true);
                    self.tracker.restore(&snap);
                    if in_code {
                        let cut = i_idx + self.call_open.len();
                        let head = self.buf[..cut].to_string();
                        self.tracker.track(&head);
                        out.push(Event::content(head));
                        self.buf = self.buf[cut..].to_string();
                        continue;
                    }
                    let rest = self.buf[i_idx + self.call_open.len()..].trim_start().to_string();
                    if rest.chars().count() < FUNC_START.chars().count() && FUNC_START.starts_with(&rest) {
                        return out; // the name has not arrived: hold until it does
                    }
                    if !rest.starts_with(FUNC_START) {
                        // A tag the answer names but no call follows: the text it writes.
                        let cut = i_idx + self.call_open.len();
                        let head = self.buf[..cut].to_string();
                        self.tracker.track(&head);
                        out.push(Event::content(head));
                        self.buf = self.buf[cut..].to_string();
                        continue;
                    }
                }
                if i_idx > 0 && (!self.buf[..i_idx].trim().is_empty() || !self.trim_newlines) {
                    let head = if self.trim_newlines {
                        self.buf[..i_idx].trim_end_matches('\n').to_string()
                    } else {
                        self.buf[..i_idx].to_string()
                    };
                    self.tracker.track(&head);
                    out.push(Event::content(head));
                }
                self.open_call(i_idx);
            } else {
                // Inside a call: wait for its close, then parse the body.
                let i: Option<usize> = if self.call_has_end && (final_ || self.call_check) {
                    self.call_end_at(final_)
                } else {
                    None
                };
                if i.is_none() && !final_ {
                    self.call_check = false;
                }
                if self.stream_tools {
                    if let Some(i_idx) = i {
                        let whole = self.buf.clone();
                        let cut = i_idx + self.call_close.len();
                        self.buf = whole[..cut].to_string();
                        self.scan_tail = None;
                        self.param_has_end = true;
                        self.param_wait_tags = false;
                        out.extend(self.scan(true));
                        out.extend(self.close_scan());
                        self.buf = whole;
                    } else {
                        out.extend(self.scan(final_));
                    }
                }
                let i_idx = match i {
                    None => return out,
                    Some(v) => v,
                };
                let body = self.buf[..i_idx].to_string();
                let cut = i_idx + self.call_close.len();
                self.buf = self.buf[cut..].to_string();
                let body_trimmed = body.trim().to_string();
                let after_prefix: String = body_trimmed.chars().skip(FUNC_START.chars().count()).collect();
                let name = match after_prefix.split_once('>') {
                    Some((before, _)) => before.to_string(),
                    None => after_prefix,
                };
                match parse_tool_call(&body, self.schemas.get(&name)) {
                    Ok(mut call) => {
                        if let Some(scall) = &self.scall {
                            call.id = scall.id.clone();
                        }
                        out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
                        self.reset_scan();
                        self.state = ParserState::Content;
                        self.lead = true;
                    }
                    Err(_) => {
                        // A call that does not parse is the text the model wrote about.
                        let text = format!("{}{}{}", self.call_open, body, self.call_close);
                        let evt = if self.think_open {
                            Event::reasoning(text)
                        } else {
                            Event::content(text)
                        };
                        out.push(evt);
                        self.reset_scan();
                        self.state = ParserState::Content;
                        self.lead = true;
                    }
                }
            }
        }
    }

    /// End of generation: flush what is held. An unterminated call becomes content; an announced
    /// one is left unfinished with no `tool_call`. `capped`: the token cap ended the output, so an
    /// unterminated call is cut, not text, and is dropped.
    pub fn finish(&mut self, capped: bool) -> Vec<Event> {
        let mut out = self.feed("", true);
        if self.state == ParserState::Call && self.stream_tools {
            if let Some(scall) = self.scall.clone() {
                if self.ss == ScanState::Done {
                    // Only the `</tool_call>` is missing: the body is whole.
                    let call = match parse_tool_call(&self.buf, self.schemas.get(&scall.name)) {
                        Ok(mut c) => {
                            c.id = scall.id.clone();
                            c
                        }
                        Err(_) => scall.clone(),
                    };
                    out.push(Event::with_call(EventKind::ToolCall, String::new(), Some(call)));
                }
                self.buf = String::new();
                self.reset_scan();
                return out;
            }
        }
        if self.state == ParserState::Call && capped {
            self.buf = String::new();
            self.state = ParserState::Content;
            self.reset_scan();
            return out;
        }
        let thinks =
            self.state == ParserState::Reasoning || (self.state == ParserState::Content && self.think_open);
        if thinks && self.buf == self.think_close {
            // The output ends on a held tag: the thinking's end.
            self.buf = String::new();
            self.state = ParserState::Content;
            self.think_open = false;
        }
        if !self.buf.is_empty() {
            let text = if self.state != ParserState::Call {
                self.buf.clone()
            } else {
                format!("{}{}", self.call_open, self.buf)
            };
            let evt = if thinks { Event::reasoning(text) } else { Event::content(text) };
            out.push(evt);
            self.buf = String::new();
        }
        out
    }
}

// ─── Tests ────────────────────────────────────────────────────────────────────
//
// Ported from the Python suite: `serve/tests/test_quoted_think_end.py` (the quote / mention
// detection frozen expectations) and `serve/tests/test_streaming_pipeline_parity.py`
// (CodeTracker and whole-vs-chunked parity). Each asserts the same frozen strings the Python
// tests pin, at the same feed widths, so a port defect shows up as a mismatch.
#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `text` to a thinking parser in `width`-character chunks, then finish it.
    fn run(text: &str, width: usize) -> Vec<Event> {
        let mut p = OutputParser::new(true, &[], false);
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + width).min(chars.len());
            let chunk: String = chars[i..end].iter().collect();
            out.extend(p.feed(&chunk, false));
            i = end;
        }
        out.extend(p.finish(false));
        out
    }

    /// The text of a run's events of one kind, concatenated.
    fn joined(evs: &[Event], kind: EventKind) -> String {
        evs.iter().filter(|e| e.kind == kind).map(|e| e.text.as_str()).collect()
    }

    /// Assert a run splits into the expected reasoning and content at every feed width.
    fn assert_split(text: &str, reasoning: &str, content: &str) {
        for &width in &[1usize, 2, 3, 7, 100_000] {
            let evs = run(text, width);
            assert_eq!(joined(&evs, EventKind::Reasoning), reasoning, "reasoning @ width {width}");
            assert_eq!(joined(&evs, EventKind::Content), content, "content @ width {width}");
        }
    }

    fn bash_tools() -> Vec<Value> {
        vec![serde_json::json!({
            "name": "bash",
            "parameters": {"properties": {"command": {"type": "string"}}}
        })]
    }

    fn call_text() -> String {
        format!(
            "{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\necho hi\n</parameter>\n{FUNC_END}\n{CALL_END}"
        )
    }

    // ── CodeTracker ───────────────────────────────────────────────────────────

    #[test]
    fn tracker_line_snap_and_restore() {
        let mut c = CodeTracker::new();
        assert_eq!(c.line(), "");
        c.track("abc");
        assert_eq!(c.line(), "abc");
        c.track("def");
        assert_eq!(c.line(), "abcdef");
        let snap = c.snap();
        c.track("ghi\njkl");
        assert_eq!(c.line(), "jkl");
        c.restore(&snap);
        assert_eq!(c.line(), "abcdef");
        c.set_line("");
        assert_eq!(c.line(), "");
        c.set_line("xyz");
        assert_eq!(c.line(), "xyz");
    }

    #[test]
    fn backtick_runs_edge_cases() {
        let cases = [
            ("", 0),
            ("plain text", 0),
            ("`", 1),
            ("```", 1),
            ("a `b` c", 2),
            ("``x``", 2),
            ("``x", 1),
            ("`a` ``b`` ```c```", 6),
        ];
        for (s, want) in cases {
            assert_eq!(backtick_runs(s), want, "backtick_runs({s:?})");
        }
    }

    // ── quoted `</think>` (test_quoted_think_end.py) ─────────────────────────

    #[test]
    fn a_quoted_tag_stays_reasoning() {
        for quote in [
            "a `</think>` could arrive here",
            r#"the engine returns "</think>\n\n2", no call"#,
            "split it on '</think>' first",
        ] {
            let text = format!("plan\n{quote}\ndone\n{THINK_END}\n\nanswer");
            let reasoning = format!("plan\n{quote}\ndone\n");
            assert_split(&text, &reasoning, "answer");
        }
    }

    #[test]
    fn the_end_after_a_quote_still_ends_the_thinking() {
        for thought in [r#"she said "yes""#, "it is `x`", "it is 'x'"] {
            let text = format!("{thought}{THINK_END}\n\nanswer");
            assert_split(&text, thought, "answer");
        }
    }

    #[test]
    fn an_output_that_ends_on_the_tag() {
        assert_split(r#"say "</think>"#, r#"say ""#, "");
    }

    #[test]
    fn an_unquoted_tag_ends_the_thinking() {
        assert_split(&format!("plan{THINK_END}answer"), "plan", "answer");
    }

    #[test]
    fn a_typed_escape_before_the_tag_is_a_mention() {
        let mention = format!("the marker `\\n{}\\n\\n` appears once", THINK_END);
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_real_end_after_a_typed_escape_and_a_line_break() {
        let text = format!("the flag `\\n{}\n\nanswer", THINK_END);
        assert_split(&text, "the flag `\\n", "answer");
    }

    #[test]
    fn a_quoted_string_holds_the_tag_as_a_mention() {
        let thought = format!(
            "Test B2b earlier: \"plan\\n<tool_call>\\nand then write the name\\n{THINK_END}\\n\\n\
             answer\" -> in Strata, output resumed at the close, so yes, held.\n\n",
        );
        let text = format!("{thought}the real end follows\n{THINK_END}\n\nanswer");
        let reasoning = format!("{thought}the real end follows\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_closing_quote_before_the_tag_is_a_real_end() {
        let thought = "The user said \"only.\"";
        let text = format!("{thought}{THINK_END}2");
        assert_split(&text, thought, "2");
    }

    #[test]
    fn an_opening_quote_before_the_tag_quotes_it() {
        let mention = format!("and he wrote \"{}\" in the log", THINK_END);
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_fence_behind_the_tag_starts_the_answer() {
        let cases: [(&str, &str); 3] = [
            (
                "We need crontab line: `30 2 * * 0 /opt/backup.sh`",
                "```\n30 2 * * 0 /opt/backup.sh\n```",
            ),
            (
                "Commands:\n```\nadb shell pm uninstall --user 0 x\n```",
                "```\nadb shell pm list packages -3\n```",
            ),
            ("That's it.\n```", "```bash\nadb shell pm list packages -3\n```"),
        ];
        for (thought, answer) in cases {
            let text = format!("{thought}{THINK_END}{answer}");
            assert_split(&text, thought, answer);
        }
    }

    #[test]
    fn a_pair_of_backticks_around_the_tag_is_still_a_mention() {
        let bt = "`";
        let mention = format!("the marker {bt}{THINK_END}{bt} appears once");
        let text = format!("plan\n{mention}\ndone\n{THINK_END}\n\nanswer");
        let reasoning = format!("plan\n{mention}\ndone\n");
        assert_split(&text, &reasoning, "answer");
    }

    #[test]
    fn a_single_backtick_behind_the_tag_holds_until_the_rest_arrives() {
        let text = format!("plan\n```{}```\ncode\n```", THINK_END);
        assert_split(&text, "plan\n```", "```\ncode\n```");
    }

    // ── streaming pipeline parity (test_streaming_pipeline_parity.py) ────────

    #[test]
    fn large_single_line_stream() {
        let mut p = OutputParser::new(false, &bash_tools(), false);
        let tok = "abcd";
        let n = 40_000;
        let mut out_len = 0;
        for _ in 0..n {
            for ev in p.feed(tok, false) {
                if ev.kind == EventKind::Content {
                    out_len += ev.text.chars().count();
                }
            }
        }
        for ev in p.finish(false) {
            if ev.kind == EventKind::Content {
                out_len += ev.text.chars().count();
            }
        }
        assert_eq!(out_len, n * tok.chars().count());
        assert_eq!(p.tracker.line().chars().count(), n * tok.chars().count());
        assert!(!ends_in_a_quote(&p.tracker));
        p.feed("\"", false);
        assert!(ends_in_a_quote(&p.tracker));
    }

    #[test]
    fn large_multiline_code_fences_quotes_and_backticks() {
        let call = call_text();
        let call_first_line = call.lines().next().unwrap().to_string();
        let unit = format!(
            "Regular prose with \"quoted text\" and `inline` spans.\n\
             Another line with escaped \\\"quote\\\" and plain words.\n\
             ```python\n\
             {call}\n\
             ```\n\
             \n\
                 {call_first_line}\n\
             \n\
             Stray `backtick in prose line.\n"
        );
        let text = unit.repeat(200) + &call;

        let calls_of = |evs: &[Event]| -> Vec<(String, Map<String, Value>)> {
            evs.iter()
                .filter(|e| e.kind == EventKind::ToolCall)
                .map(|e| {
                    let c = e.call.as_ref().unwrap();
                    (c.name.clone(), c.arguments.clone())
                })
                .collect()
        };

        // Whole text in one feed.
        let mut whole = OutputParser::new(false, &bash_tools(), false);
        let mut whole_evs = whole.feed(&text, false);
        whole_evs.extend(whole.finish(false));
        let whole_content = joined(&whole_evs, EventKind::Content);
        let whole_calls = calls_of(&whole_evs);
        let mut want_args = Map::new();
        want_args.insert("command".to_string(), Value::String("echo hi".to_string()));
        assert_eq!(whole_calls, vec![("bash".to_string(), want_args)]);

        // The same text in 4-character chunks must agree, snapshot included.
        let mut chunked = OutputParser::new(false, &bash_tools(), false);
        let mut chunked_evs: Vec<Event> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            let end = (i + 4).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            chunked_evs.extend(chunked.feed(&piece, false));
            i = end;
        }
        chunked_evs.extend(chunked.finish(false));
        assert_eq!(joined(&chunked_evs, EventKind::Content), whole_content);
        assert_eq!(calls_of(&chunked_evs), whole_calls);
        assert_eq!(chunked.tracker.snap(), whole.tracker.snap());
    }

    // ── tool-call parsing ─────────────────────────────────────────────────────

    #[test]
    fn parses_a_plain_tool_call() {
        let mut p = OutputParser::new(false, &bash_tools(), false);
        let call = call_text();
        let mut evs = p.feed(&call, false);
        evs.extend(p.finish(false));
        let calls: Vec<_> = evs.iter().filter(|e| e.kind == EventKind::ToolCall).collect();
        assert_eq!(calls.len(), 1);
        let c = calls[0].call.as_ref().unwrap();
        assert_eq!(c.name, "bash");
        assert_eq!(c.arguments.get("command").and_then(|v| v.as_str()), Some("echo hi"));
    }

    #[test]
    fn streaming_tool_call_emits_pieces_and_a_call() {
        let mut p = OutputParser::new(false, &bash_tools(), true);
        let call = call_text();
        let mut evs: Vec<Event> = Vec::new();
        let chars: Vec<char> = call.chars().collect();
        for w in [3usize] {
            let mut i = 0;
            while i < chars.len() {
                let end = (i + w).min(chars.len());
                let piece: String = chars[i..end].iter().collect();
                evs.extend(p.feed(&piece, false));
                i = end;
            }
        }
        evs.extend(p.finish(false));
        let kinds: Vec<EventKind> = evs.iter().map(|e| e.kind).collect();
        assert!(kinds.contains(&EventKind::ToolStart), "no tool_start in {kinds:?}");
        assert!(kinds.contains(&EventKind::ToolArgs), "no tool_args in {kinds:?}");
        assert!(kinds.contains(&EventKind::ToolCall), "no tool_call in {kinds:?}");
        let call_evt = evs.iter().rev().find(|e| e.kind == EventKind::ToolCall).unwrap();
        let c = call_evt.call.as_ref().unwrap();
        assert_eq!(c.name, "bash");
        assert_eq!(c.arguments.get("command").and_then(|v| v.as_str()), Some("echo hi"));
    }
}

#[cfg(test)]
mod debug_probe {
    use super::*;
    #[test]
    fn one_unit_events() {
        let call = format!(
            "{CALL_START}\n{FUNC_START}bash>\n<parameter=command>\necho hi\n</parameter>\n{FUNC_END}\n{CALL_END}"
        );
        let call_first_line = call.lines().next().unwrap().to_string();
        let unit = format!(
            "Regular prose with \"quoted text\" and `inline` spans.\n\
             Another line with escaped \\\"quote\\\" and plain words.\n\
             ```python\n\
             {call}\n\
             ```\n\
             \n\
             {call_first_line}\n\
             \n\
             Stray `backtick in prose line.\n"
        );
        let tools = vec![serde_json::json!({
            "name": "bash",
            "parameters": {"properties": {"command": {"type": "string"}}}
        })];
        let mut p = OutputParser::new(false, &tools, false);
        let chars: Vec<char> = unit.chars().collect();
        let mut last_fence = String::new();
        for i in (0..chars.len()).step_by(1) {
            let end = (i + 4).min(chars.len());
            let piece: String = chars[i..end].iter().collect();
            p.feed(&piece, false);
            if p.tracker.fence != last_fence {
                println!("fence -> {:?} after feeding {:?}", p.tracker.fence, piece);
                last_fence = p.tracker.fence.clone();
            }
        }
        let evs = p.finish(false);
        let n_calls = evs.iter().filter(|e| e.kind == EventKind::ToolCall).count();
        println!("END fence={:?} par_runs={} calls_in_finish={}", p.tracker.fence, p.tracker.par_runs, n_calls);
    }
}
