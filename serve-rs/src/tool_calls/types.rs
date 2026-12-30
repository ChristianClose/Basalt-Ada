#[allow(unused_imports)]
use super::*;

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
    pub id: String,
}

/// The kind of a parsed output event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Reasoning,
    Content,
    ToolCall,
    /// A streamed tool call's argument text piece (only with `stream_tools`).
    ToolArgs,
    /// A streamed tool call's opening (only with `stream_tools`).
    ToolStart,
}

/// A parsed output event: reasoning text, content text, or a tool call.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub kind: EventKind,
    pub text: String,
    pub call: Option<ToolCall>,
}

impl Event {
    /// A reasoning-text event.
    pub fn reasoning(text: String) -> Self {
        Self { kind: EventKind::Reasoning, text, call: None }
    }
    /// A content-text event.
    pub fn content(text: String) -> Self {
        Self { kind: EventKind::Content, text, call: None }
    }
    /// An event carrying a tool call (tool_call / tool_start / tool_args).
    pub fn with_call(kind: EventKind, text: String, call: Option<ToolCall>) -> Self {
        Self { kind, text, call }
    }
}

/// Number of hex characters in a tool-call id suffix (matches Python's `uuid4().hex[:24]`).
pub(super) const CALL_ID_HEX_LEN: usize = 24;

impl ToolCall {
    /// Build a tool call with the Python-compatible id: `call_` + 24 hex chars.
    pub fn new(name: String, arguments: Map<String, Value>) -> Self {
        Self {
            name,
            arguments,
            id: generate_call_id(),
        }
    }
}

/// Generate a tool-call id matching Python's `"call_" + uuid.uuid4().hex[:24]`.
pub fn generate_call_id() -> String {
    let uuid = uuid::Uuid::new_v4();
    let hex = uuid.simple().to_string();
    format!("call_{}", &hex[..CALL_ID_HEX_LEN])
}

// ─── Tag constants (mirrors of the Python module) ────────────────────────────

pub const THINK_END: &str = "</think>";
/// How far back the quote of an escaped mention can sit from the tag.
pub const THINK_QUOTE_WINDOW: usize = 4;
pub const CALL_START: &str = "<tool_call>";
pub const CALL_END: &str = "</tool_call>";
pub const PARAM_END: &str = "</parameter>";
/// Whitespace the raw tool grammar tolerates between a parameter close and the next tag.
pub const PARAM_GAP: &str = " \t\r\n\u{b}\u{c}";
pub const FUNC_END: &str = "</function>";
pub const PARAM_START: &str = "<parameter=";
pub const FUNC_START: &str = "<function=";
/// A quote right after one of these opens a quotation (Python's `_QUOTE_OPENERS`).
pub const QUOTE_OPENERS: [char; 6] = [' ', '\t', '(', '[', '{', ':'];

/// `param_end` result: no structural close found yet.
pub const CLOSE_NONE: i64 = -1;
/// `param_end` result: a candidate close that only resolves on future output.
pub const CLOSE_PENDING: i64 = -2;

/// Maximum number of characters in the "malformed tool call" error preview.
pub(super) const MALFORMED_PREVIEW_LEN: usize = 80;

// ─── Helper: whitespace stripping that mirrors Python's str.lstrip ───────────

/// Strip leading characters contained in `chars` (Python's `str.lstrip(chars)`).
pub(super) fn lstrip_chars<'a>(text: &'a str, chars: &str) -> &'a str {
    let end = text
        .char_indices()
        .take_while(|(_, c)| chars.contains(*c))
        .last()
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    &text[end..]
}

/// Python's `str.startswith` semantics for a possibly-empty prefix (empty prefix matches).
pub(super) fn starts_with(prefix: &str, text: &str) -> bool {
    prefix.is_empty() || text.starts_with(prefix)
}

/// The end of `text` that may still be the start of `tag`: its last `len(tag) - 1` characters
/// (Python's `_tail`).
pub fn tail<'a>(text: &'a str, tag: &str) -> &'a str {
    let tag_len = tag.chars().count();
    if tag_len <= 1 {
        return "";
    }
    let keep = tag_len - 1;
    let skip = text.chars().count().saturating_sub(keep);
    text.char_indices()
        .nth(skip)
        .map(|(i, _)| &text[i..])
        .unwrap_or("")
}

/// Count the double quotes in `text` that are not escaped by an odd run of backslashes
/// (Python's `_DQUOTE.findall`, hand-rolled because Rust's regex has no lookbehind).
pub fn dquote_count(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'"' {
            let mut backslashes = 0;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                backslashes += 1;
                j -= 1;
            }
            if backslashes % 2 == 0 {
                count += 1;
            }
        }
    }
    count
}

/// `text` with the apostrophes INSIDE words removed ("it's" -> "its"), the `_APOSTROPHE.sub`
/// of the output parser (hand-rolled: no lookahead in Rust's regex).
pub fn strip_word_apostrophes(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == '\'' {
            let prev_word = i > 0 && (chars[i - 1].is_alphanumeric() || chars[i - 1] == '_');
            let next_word = i + 1 < chars.len() && (chars[i + 1].is_alphanumeric() || chars[i + 1] == '_');
            if prev_word && next_word {
                continue;
            }
        }
        out.push(c);
    }
    out
}

// ─── _full_close_end ─────────────────────────────────────────────────────────

/// For the `</parameter>` at `at`: the index just past the `</function>` and the `close`
/// tag (`</tool_call>`) that follow it (gap whitespace aside), or `None` when the three
/// are not all there.
pub(super) fn full_close_end(text: &str, at: usize, close: &str) -> Option<usize> {
    let after = lstrip_chars(&text[at + PARAM_END.len()..], PARAM_GAP);
    if !after.starts_with(FUNC_END) {
        return None;
    }
    let after = after[FUNC_END.len()..].trim_start();
    if after.starts_with(close) {
        // `after` is a suffix of `text`, so its offset is text.len() - after.len().
        Some(text.len() - after.len() + close.len())
    } else {
        None
    }
}

// ─── _closes_again ───────────────────────────────────────────────────────────

/// Whether the output after a whole `</parameter></function/></tool_call>` reaches another
/// whole close before any call opener — in which case the first close was text inside the
/// value, not the real end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClosesAgain {
    /// Another whole close comes first: the first close was value text.
    Yes,
    /// A real end (output ends, or a next call opens first).
    No,
    /// The output so far cannot tell; wait for more.
    Undecided,
}

pub(super) fn closes_again(rest: &str, final_: bool, close: &str, opener: &str) -> ClosesAgain {
    if rest.trim().is_empty() {
        return if final_ { ClosesAgain::No } else { ClosesAgain::Undecided };
    }
    let opens = rest.find(opener);
    let mut at = rest.find(PARAM_END);
    while let Some(at_idx) = at {
        if opens.is_some_and(|o| at_idx >= o) {
            break;
        }
        if full_close_end(rest, at_idx, close).is_some() {
            return ClosesAgain::Yes;
        }
        at = rest[at_idx + 1..].find(PARAM_END).map(|p| at_idx + 1 + p);
    }
    if final_ || opens.is_some() {
        ClosesAgain::No
    } else {
        ClosesAgain::Undecided
    }
}

// ─── _param_end_info / param_end / call_end ──────────────────────────────────

use regex::Regex;
use std::sync::OnceLock;

pub(super) fn quoted_open_regex() -> &'static Regex {
    pub(super) static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)").unwrap()
    })
}

/// Count the `<function=NAME>` opens that the raw tool grammar would treat as literal text
/// (a quoted mention) rather than a real call.
pub(super) fn count_quoted_open(text: &str) -> usize {
    quoted_open_regex().find_iter(text).count()
}

pub fn param_end_info(
    text: &str,
    final_: bool,
    name: Option<&str>,
    close: &str,
    opener: &str,
) -> (i64, bool) {
    let mut fallback: i64 = CLOSE_NONE;
    let mut at = text.find(PARAM_END);

    while let Some(at_idx) = at {
        let after = lstrip_chars(&text[at_idx + PARAM_END.len()..], PARAM_GAP);
        let mut candidate: i64 = CLOSE_NONE;
        let mut wait_tags = false;

        if after.starts_with(PARAM_START) {
            // A reopened parameter: the close only counts if it names a different parameter.
            match after[PARAM_START.len()..].find('>') {
                None => {
                    candidate = if final_ { at_idx as i64 } else { CLOSE_PENDING };
                }
                Some(gt) => {
                    let inner = &after[PARAM_START.len()..PARAM_START.len() + gt];
                    if name.is_none_or(|n| inner.trim() != n) {
                        candidate = at_idx as i64;
                    }
                }
            }
        } else if after.starts_with(FUNC_END) {
            match full_close_end(text, at_idx, close) {
                Some(end) => match closes_again(&text[end..], final_, close, opener) {
                    ClosesAgain::Yes => candidate = CLOSE_NONE,
                    ClosesAgain::No => candidate = at_idx as i64,
                    ClosesAgain::Undecided => {
                        candidate = CLOSE_PENDING;
                        wait_tags = true;
                    }
                },
                None => {
                    let tail = after[FUNC_END.len()..].trim_start();
                    candidate = if !final_ && (tail.is_empty() || close.starts_with(tail)) {
                        CLOSE_PENDING
                    } else {
                        at_idx as i64
                    };
                }
            }
        } else if after.is_empty() || starts_with(after, PARAM_START) || starts_with(after, FUNC_END) {
            // `after` is an unfinished tag still arriving: Python's `PARAM_START.startswith(after)` /
            // `FUNC_END.startswith(after)` — `after` is the PREFIX here, so it is the helper's first arg.
            candidate = if final_ { at_idx as i64 } else { CLOSE_PENDING };
        }

        if candidate != CLOSE_NONE {
            let before = &text[..at_idx];
            let structural = count_quoted_open(before) <= before.matches(FUNC_END).count();
            if structural {
                return (candidate, wait_tags);
            }
            if fallback < 0 {
                fallback = at_idx as i64;
            }
        }
        at = text[at_idx + 1..].find(PARAM_END).map(|p| at_idx + 1 + p);
    }

    if final_ {
        return (fallback, false);
    }
    if fallback >= 0 {
        (CLOSE_PENDING, true)
    } else {
        (CLOSE_NONE, false)
    }
}

/// Find a structural parameter close, keeping quoted calls, a reopened parameter and a
/// quoted whole-call close inside its value. `CLOSE_NONE`: none yet. `CLOSE_PENDING`: a
/// candidate awaiting more output. `final` falls back to the plain structural close.
pub fn param_end(text: &str, final_: bool, name: Option<&str>) -> i64 {
    param_end_info(text, final_, name, CALL_END, CALL_START).0
}

/// Where a call body ends: the `</tool_call>` after its own `</function>` (found via
/// param_end). `None` while incomplete. A body not in the call format ends at the first
/// `</tool_call>`.
pub fn call_end(text: &str, final_: bool) -> Option<usize> {
    let s = text.trim_start();
    let pos = text.len() - s.len();
    if !s.starts_with(FUNC_START) {
        return if starts_with(s, FUNC_START) {
            // Python: `not "<function=".startswith(s)` — s is an unfinished opener, the call is
            // incomplete (None), not a plain body ending at the first call close.
            None
        } else {
            text.find(CALL_END)
        };
    }
    let gt = pos + text[pos..].find('>')?;
    let mut pos = gt + 1;

    loop {
        let rest = &text[pos..];
        let s = rest.trim_start();
        pos += rest.len() - s.len();
        if s.starts_with(PARAM_START) {
            let gt = pos + text[pos..].find('>')?;
            let name = text[pos..gt].split_once('=').map(|(_, r)| r.trim()).unwrap_or("");
            let end = param_end(&text[gt + 1..], final_, Some(name));
            if end == CLOSE_NONE || end == CLOSE_PENDING {
                return None;
            }
            pos = gt + 1 + end as usize + PARAM_END.len();
        } else if s.starts_with(FUNC_END) {
            let after = &text[pos + FUNC_END.len()..];
            let s = after.trim_start();
            if s.starts_with(CALL_END) {
                return Some(pos + FUNC_END.len() + after.len() - s.len());
            }
            return if starts_with(s, CALL_END) {
                // Python: `-1 if CALL_END.startswith(s)` — the close tag is still arriving.
                None
            } else {
                text[pos..].find(CALL_END).map(|p| pos + p)
            };
        } else if s.is_empty() || starts_with(s, PARAM_START) || starts_with(s, FUNC_END) {
            // Python: `not s or "<parameter=".startswith(s) or FUNC_END.startswith(s)` — an
            // unfinished tag; the call body is incomplete, not a plain body.
            return None;
        } else {
            return text[pos..].find(CALL_END).map(|p| pos + p);
        }
    }
}

// ─── tool_choice ─────────────────────────────────────────────────────────────
