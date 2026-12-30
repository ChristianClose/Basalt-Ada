#[allow(unused_imports)]
use super::*;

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
pub(super) enum ScanState {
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
    pub(super) fence: String,
    pub(super) line: String,
    pub(super) par_runs: usize,
    pub(super) par_open: bool,
    pub(super) prev_blank: bool,
    pub(super) indented: bool,
    pub(super) fence_inherited: bool,
    pub(super) block_cont: bool,
    pub(super) dquotes: usize,
}

// ─── CodeTracker ─────────────────────────────────────────────────────────────

/// How many backtick runs a line holds: "a `b` c" has two, "``x``" has two, "``x" has one.
pub(super) fn backtick_runs(line: &str) -> usize {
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
pub(super) fn count_leading(s: &[char], c: char) -> usize {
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
    pub(super) line_parts: Vec<String>,
    /// The previous finished line was blank.
    pub(super) prev_blank: bool,
    /// The current line is inside an indented code block.
    pub(super) indented: bool,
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
    pub(super) fn set_line(&mut self, value: &str) {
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
    pub(super) fn track_line(&mut self, line: &str) {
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
    pub(super) fn in_indented_block(&self) -> bool {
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
