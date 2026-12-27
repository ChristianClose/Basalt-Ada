//! Tool-call markup in the answer that never became a call: detected, reported, and written once more.
//!
//! Faithful Rust port of `serve/markup.py`. A reply can end in `<tool_call>` markup the parser read as text: a name
//! that is no tool, a block cut off, or a block inside a code fence the reply left open. The client then gets markup
//! where it expected a call, and an agent loop stops there. The hold below keeps the answer's text from such an
//! opener until the reply shows whether it was a call, so the reply's end can be written again in place of it
//! (`tool_retry_note`), and the tail is named in the request's done line when it cannot be.
//!
//! Python's tests are the authority: `serve/tests/test_tool_markup_retry.py`'s `Tail` and `Hold` classes are mirrored
//! below; its `Retry` class needs `Service` (p4-router-service) and is not ported yet.
//!
//! Deviations from Python, all documented at the site:
//! - Python indexes strings by character, Rust by byte. Every window is converted through `char_byte_offset` /
//!   `last_n_chars` so cut positions match Python's character semantics.
//! - Python's `str.rstrip()`/`str.strip()` count `\x1c`-`\x1f` as whitespace; Rust's `is_whitespace` does not.
//!   `py_is_space` closes that gap.
//! - The `text` property getter's in-place join-collapse is a Python-internal optimization with no observable
//!   effect; `text()` joins on demand instead.
#![allow(dead_code)] // staged module: the Service that drives ToolMarkupHold is not ported yet.

use std::sync::LazyLock;

use regex::Regex;

use crate::tool_calls::{Event, EventKind, CALL_END, CALL_START, FUNC_END, FUNC_START, PARAM_END};

/// Output tokens the retry needs after its note.
pub const TOOL_RETRY_MIN_ROOM: usize = 64;

/// How far back the held text's close-tag tail reaches: `max(len(CALL_END), len(FUNC_END)) - 1` characters.
const CLOSE_TAIL: usize =
    if CALL_END.len() > FUNC_END.len() { CALL_END.len() } else { FUNC_END.len() } - 1;

/// The last characters sent (a line start at the reply's start): `(prev + text)[-16:]`.
const PREV_WINDOW: usize = 16;

/// A fence mark: an odd count means the reply left a code fence open.
const FENCE_MARK: &str = "```";
/// The fence-count parity modulus (Python's `% 2`).
const FENCE_MODULUS: usize = 2;
/// The parity remainder that means "a code fence is open".
const FENCE_OPEN: usize = 1;

/// The number of declared tools the retry note lists before it says "and N more".
const LISTED_TOOLS: usize = 40;

/// A tool-call opener: `<tool_call>` or a bare `<function=`.
static OPENER: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<tool_call>|<function=").expect("the opener regex compiles"));

/// The tool names written in `<function=NAME>` openers.
static FUNCTION_NAME: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<function=([^<>\n]+?)>").expect("the function-name regex compiles"));

// ─── Python string semantics helpers ─────────────────────────────────────────

/// Python's `str.isspace`: `char::is_whitespace` plus the file/group/record separators Python counts.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{1f}')
}

/// Python's `str.strip()` (both ends, the whitespace set).
fn strip_py(s: &str) -> &str {
    s.trim_matches(|c: char| py_is_space(c))
}

/// Python's `str.rstrip()`.
fn rstrip_py(s: &str) -> &str {
    // The index the trailing whitespace run starts at; the whole string when there is none.
    let cut = s
        .char_indices()
        .rev()
        .take_while(|(_, c)| py_is_space(*c))
        .last()
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    &s[..cut]
}

/// The byte offset of the `n`-th character of `s` — Python slices by character, Rust slices by byte.
fn char_byte_offset(s: &str, n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    s.char_indices()
        .nth(n - 1)
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(s.len())
}

/// Python's `s[-n:]`: the last `n` characters of `s`.
fn last_n_chars(s: &str, n: usize) -> &str {
    if n == 0 {
        return s; // Python's `s[-0:]` is the whole string.
    }
    let count = s.chars().count();
    if count <= n {
        return s;
    }
    let start = char_byte_offset(s, count - n);
    &s[start..]
}

/// Python's `s.find(needle, start, end)`: the first occurrence in `[start, end)`, `None` when absent.
fn find_window(s: &str, needle: &str, start: usize, end: usize) -> Option<usize> {
    let end = end.min(s.len());
    let start = start.min(end);
    if start >= end {
        return None;
    }
    s[start..end].find(needle).map(|i| i + start)
}

/// Python's `s.rfind(needle, start, end)`: the last occurrence in `[start, end)`, `None` when absent.
fn rfind_window(s: &str, needle: &str, start: usize, end: usize) -> Option<usize> {
    let end = end.min(s.len());
    let start = start.min(end);
    if start >= end {
        return None;
    }
    s[start..end].rfind(needle).map(|i| i + start)
}

/// Python's `s.endswith(suffix, start, end)`.
fn ends_with_window(s: &str, suffix: &str, start: usize, end: usize) -> bool {
    s.get(start..end).map_or(false, |w| w.ends_with(suffix))
}

/// Whether the index `at` in `text` sits at the start of a line (Python's `_line_start`).
fn line_start(text: &str, at: usize) -> bool {
    let at = at.min(text.len());
    if at == 0 {
        return true;
    }
    let prev = text[..at].chars().next_back().expect("at > 0 means a character before it");
    if prev == '\n' {
        return true;
    }
    if prev != ' ' && prev != '\t' {
        return false;
    }
    // Indented: the line must hold nothing but spaces/tabs before `at`.
    let nl = text[..at].rfind('\n');
    let start = nl.map(|i| i + 1).unwrap_or(0);
    let c = text[start..].chars().next().expect("the line start is inside the text");
    if c != ' ' && c != '\t' {
        return false;
    }
    text[start..at].trim_matches([' ', '\t']).is_empty()
}

/// The rightmost index in `[start, end)` where `needle` starts at a line start (`-1`: none) —
/// Python's `_last_line_start`.
fn last_line_start(text: &str, needle: &str, start: usize, end: usize) -> i64 {
    let mut pos = rfind_window(text, needle, start, end);
    while let Some(p) = pos {
        if line_start(text, p) {
            return p as i64;
        }
        pos = rfind_window(text, needle, start, p);
    }
    -1
}

// ─── The pure markup readers ─────────────────────────────────────────────────

/// The tool names written in `<function=NAME>` openers of a piece of text (Python's `markup_names`).
pub fn markup_names(text: &str) -> Vec<String> {
    FUNCTION_NAME
        .captures_iter(text)
        .map(|caps| caps[1].trim().to_string())
        .collect()
}

/// The tool-call markup a reply's text ends in: `(where the run of blocks at the end starts, why it is no call)`,
/// or `None` when the text does not end in one (Python's `dead_markup_tail`).
///
/// A block opens with `<tool_call>` (or a bare `<function=`) at the start of a line; the reason is `"cut_off"`
/// (no closer), `"unreadable"` (it closed and the parser read no call), or `"fence"` (a code fence the reply left
/// open around it, so the parser took it for an example). Text after a block's closer means the reply went on: None.
pub fn dead_markup_tail(text: &str) -> Option<(usize, &'static str)> {
    let s = rstrip_py(text);
    let mut start: Option<usize> = None;
    let mut reason: Option<&'static str> = None;
    let mut end = s.len();
    loop {
        // A second block only extends the run when the first one's closer is still the reply's end.
        if reason.is_some() && !ends_with_window(s, CALL_END, 0, end) && !ends_with_window(s, FUNC_END, 0, end) {
            break;
        }
        let iw = last_line_start(s, CALL_START, 0, end);
        let ib = last_line_start(s, FUNC_START, (iw + 1).max(0) as usize, end);
        // A bare `<function=` opener: no `<tool_call>` around it, or one already closed before it.
        let bare = ib >= 0 && (iw < 0 || find_window(s, CALL_END, iw as usize, ib as usize).is_some());
        let i = if bare { ib } else { iw };
        if i < 0 {
            break;
        }
        let closer = if bare { FUNC_END } else { CALL_END };
        let k = find_window(s, closer, i as usize, end);
        if let Some(k) = k {
            if k + closer.len() < end {
                break; // the block closed and text follows it: not the reply's end
            }
        }
        let closed = k.is_some();
        if reason.is_none() {
            reason = Some(if closed || ends_with_window(s, FUNC_END, i as usize, end) {
                "unreadable"
            } else {
                "cut_off"
            });
        } else if !closed {
            break; // an unclosed block before the last one: the run starts after it
        }
        start = Some(i as usize);
        end = i as usize;
        while end > 0 {
            let c = s[..end].chars().next_back().expect("non-empty slice");
            if !py_is_space(c) {
                break;
            }
            end -= c.len_utf8();
        }
    }
    let start = start?;
    if s[..start].matches(FENCE_MARK).count() % FENCE_MODULUS == FENCE_OPEN {
        return Some((start, "fence")); // the reply left a code fence open: the block is inside it
    }
    Some((start, reason.expect("a block was found, so a reason was set")))
}

/// The user turn the one retry reads: why the call was not run, the tools that exist, and the form to write
/// (Python's `tool_retry_note`).
pub fn tool_retry_note(reason: &str, names: &[String], declared: &[String]) -> String {
    let quoted: Vec<String> = names.iter().map(|x| format!("`{x}`")).collect();
    let what: String = match reason {
        "rejected" => format!(
            "it names {}, which is not one of the tools you can call",
            quoted.join(", ")
        ),
        "fence" => "it was written inside a code fence that was never closed, so it was read as an example".to_string(),
        "cut_off" => "it was cut off before its end".to_string(),
        _ => "it is not in a form that can be read".to_string(),
    };
    let listed = if declared.len() > LISTED_TOOLS {
        format!(
            "{} and {} more",
            declared[..LISTED_TOOLS].join(", "),
            declared.len() - LISTED_TOOLS
        )
    } else {
        declared.join(", ")
    };
    let example = format!(
        "{CALL_START}\n{FUNC_START}TOOL_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n{PARAM_END}\n{FUNC_END}\n{CALL_END}\n"
    );
    format!(
        "[Basalt server] Your last reply ended with a tool call that was not run: {what}. The tools you can call \
         are: {listed}. Write the call again, on a line of its own and outside any code fence, in this form:\n\
         {example}\
         or answer in plain text if no tool is needed."
    )
}

// ─── The hold ────────────────────────────────────────────────────────────────

/// The answer's text from a tool-call opener at the start of a line is held back until the reply goes on past the
/// block (then it goes out as it is) or ends in it (then the server may write the reply's end again, once, in place
/// of it). Disarmed it holds nothing; it always keeps the text it sent, for the done line's report
/// (Python's `ToolMarkupHold`).
pub struct ToolMarkupHold {
    pub armed: bool,
    pub held: Vec<Event>,
    text_parts: Vec<String>,
    close_tail: String,
    /// A closer is in the held text.
    pub closed: bool,
    pub sent: Vec<String>,
    /// The last characters sent (a line start at the reply's start).
    prev: String,
    /// ``` marks sent so far.
    pub fences: usize,
    /// A tool call came out: the reply does not end in dead markup.
    pub calls: bool,
}

impl ToolMarkupHold {
    pub fn new(armed: bool) -> Self {
        Self {
            armed,
            held: Vec::new(),
            text_parts: Vec::new(),
            close_tail: String::new(),
            closed: false,
            sent: Vec::new(),
            prev: String::new(),
            fences: 0,
            calls: false,
        }
    }

    /// The held text (Python's `text` property getter; its join-collapse is not observable).
    pub fn text(&self) -> String {
        self.text_parts.join("")
    }

    /// Python's `text` property setter.
    pub fn set_text(&mut self, value: &str) {
        if !value.is_empty() {
            self.text_parts = vec![value.to_string()];
            self.close_tail = last_n_chars(value, CLOSE_TAIL).to_string();
        } else {
            self.text_parts.clear();
            self.close_tail.clear();
        }
    }

    fn send(&mut self, mut ev: Event) -> Event {
        if !ev.text.is_empty() {
            self.sent.push(ev.text.clone());
            let joined = format!("{}{}", self.prev, ev.text);
            self.prev = last_n_chars(&joined, PREV_WINDOW).to_string();
            self.fences += ev.text.matches(FENCE_MARK).count();
        }
        ev
    }

    /// Where a call opener at the start of a line, outside a fence, begins in `text` (`None`: none).
    fn opener(&self, text: &str) -> Option<usize> {
        if !text.contains('<') {
            return None;
        }
        for m in OPENER.find_iter(text) {
            let at = m.start();
            let seen: String = if at > 0 {
                format!("{}{}", self.prev, &text[..at])
            } else {
                self.prev.clone()
            };
            let fences = self.fences + text[..at].matches(FENCE_MARK).count();
            if line_start(&seen, seen.len()) && fences % FENCE_MODULUS == 0 {
                return Some(at);
            }
        }
        None
    }

    /// Push the reply's events through the hold, returning the ones that go out now (Python's `push`).
    pub fn push(&mut self, evs: Vec<Event>) -> Vec<Event> {
        let mut out: Vec<Event> = Vec::new();
        for ev in evs {
            if ev.kind != EventKind::Content {
                if matches!(ev.kind, EventKind::ToolStart | EventKind::ToolCall) {
                    self.calls = true;
                }
                out.append(&mut self.release());
                out.push(ev);
                continue;
            }
            let mut text = ev.text;
            if self.held.is_empty() {
                let at = if self.armed && !text.is_empty() { self.opener(&text) } else { None };
                match at {
                    None => {
                        out.push(self.send(Event::content(text)));
                        continue;
                    }
                    Some(at) => {
                        if at > 0 {
                            out.push(self.send(Event::content(text[..at].to_string())));
                        }
                        text = text[at..].to_string();
                    }
                }
            }
            self.held.push(Event::content(text.clone()));
            if !text.is_empty() {
                self.text_parts.push(text.clone());
            }
            if !self.closed {
                // Until a closer arrives the block is open: held, no scan.
                let near = format!("{}{}", self.close_tail, text);
                self.closed = near.contains(CALL_END) || near.contains(FUNC_END);
                self.close_tail = last_n_chars(&near, CLOSE_TAIL).to_string();
            }
            if self.closed && !strip_py(&text).is_empty() && dead_markup_tail(&self.text()).is_none() {
                out.append(&mut self.release()); // text after the block: the reply goes on
            }
        }
        out
    }

    /// Release the held text up to `at` characters (the answer's own prose before the markup that is no call) and
    /// keep the rest held, for the retry that writes the reply's end again (Python's `split`).
    pub fn split(&mut self, at: usize) -> Vec<Event> {
        let held = std::mem::take(&mut self.held);
        let mut out: Vec<Event> = Vec::new();
        let mut taken = 0usize; // characters sent so far
        let mut rest: Vec<Event> = Vec::new();
        for (i, ev) in held.iter().enumerate() {
            let text = &ev.text;
            let text_len = text.chars().count();
            if taken + text_len <= at {
                out.push(self.send(ev.clone()));
                taken += text_len;
                continue;
            }
            let split_at = char_byte_offset(text, at - taken);
            let head = &text[..split_at];
            let tail = &text[split_at..];
            if !head.is_empty() {
                out.push(self.send(Event::content(head.to_string())));
            }
            if !tail.is_empty() {
                rest.push(Event::content(tail.to_string()));
            }
            rest.extend(held[i + 1..].iter().cloned());
            break;
        }
        self.held = rest;
        let full = self.text();
        let full_at = char_byte_offset(&full, at);
        self.set_text(&full[full_at..]);
        self.closed = self.text().contains(CALL_END) || self.text().contains(FUNC_END);
        out
    }

    /// Release everything held (Python's `release`).
    pub fn release(&mut self) -> Vec<Event> {
        let held = std::mem::take(&mut self.held);
        self.closed = false;
        self.text_parts.clear();
        self.close_tail.clear();
        held.into_iter().map(|ev| self.send(ev)).collect()
    }

    /// The held text, dropped: the reply's end is written again in its place (Python's `drop`).
    pub fn drop(&mut self) -> String {
        let text = self.text();
        self.held.clear();
        self.closed = false;
        self.text_parts.clear();
        self.close_tail.clear();
        text
    }

    /// Everything the hold has sent, joined (Python's `reply_text`).
    pub fn reply_text(&self) -> String {
        self.sent.join("")
    }
}

#[cfg(test)]
mod tests {
    // Mirrors serve/tests/test_tool_markup_retry.py — the `Tail` and `Hold` classes. The `Retry` class needs
    // Service (p4-router-service) and is not ported yet.
    use super::*;

    /// A complete `<tool_call>` block the parser read as text (Python's `CALL`).
    const CALL: &str = "<tool_call>\n<function=bash>\n<parameter=command>\ncd /tmp && ls -la\n</parameter>\n</function>\n</tool_call>";
    /// The live stray-markup shape: a bare fence, a nested ```python block, its closer, one more fence, then a real
    /// call at the start of a line (Python's `STRAY`, minus the `CALL` it ends with).
    const STRAY_HEAD: &str =
        "the reply text is:\n```\n```python\ncode\n```\n<tool_call>...\n```\nso the call is read.\n\n";

    fn stray() -> String {
        format!("{STRAY_HEAD}{CALL}")
    }

    #[test]
    fn what_a_text_ends_in() {
        let cases: Vec<(String, Option<(usize, &'static str)>)> = vec![
            (CALL.to_string(), Some((0, "unreadable"))),
            (format!("answer\n\n{CALL}"), Some((8, "unreadable"))),
            (format!("answer\n\n{CALL}\nmore"), None),
            ("answer\n\n<tool_call>\n<function=bash>\n".to_string(), Some((8, "cut_off"))),
            (stray(), Some((83, "unreadable"))), // four fence marks: even, so not "fence"
            (format!("x\n```\n{CALL}"), Some((6, "fence"))), // one fence mark: the reply left a fence open
        ];
        for (text, want) in &cases {
            assert_eq!(&dead_markup_tail(text), want, "text: {:?}", &text[..text.len().min(34)]);
        }
        assert_eq!(markup_names(&stray()), vec!["bash".to_string()]);
    }

    #[test]
    fn the_note_says_why() {
        let names: Vec<String> = ["nosuch"].iter().map(|s| s.to_string()).collect();
        let declared: Vec<String> = ["bash", "read"].iter().map(|s| s.to_string()).collect();
        for reason in ["rejected", "fence", "cut_off", "unreadable"] {
            let note = tool_retry_note(reason, &names, &declared);
            assert!(note.contains("bash, read"), "{reason}");
            assert!(note.contains("<function=TOOL_NAME>"), "{reason}");
        }
        assert!(tool_retry_note("rejected", &names, &["bash".to_string()]).contains("`nosuch`"));
    }

    #[test]
    fn an_opener_at_a_line_start_is_held_until_the_reply_goes_on() {
        let mut hold = ToolMarkupHold::new(true);
        assert_eq!(
            hold.push(vec![Event::content("a `x` b\n".to_string())]),
            vec![Event::content("a `x` b\n".to_string())]
        );
        assert_eq!(hold.push(vec![Event::content(CALL.to_string())]), Vec::new()); // held: the reply may be writing a call
        assert_eq!(hold.text(), CALL);
    }

    #[test]
    fn a_fenced_example_is_not_held() {
        let mut hold = ToolMarkupHold::new(true);
        let out = hold.push(vec![Event::content(format!("example:\n```xml\n{CALL}\n```\nDone."))]);
        assert!(hold.held.is_empty());
        let joined: String = out.iter().map(|e| e.text.clone()).collect();
        assert!(joined.contains(CALL));
    }

    #[test]
    fn an_unarmed_hold_sends_everything() {
        let mut hold = ToolMarkupHold::new(false);
        assert_eq!(hold.push(vec![Event::content(CALL.to_string())]).len(), 1);
        assert!(hold.held.is_empty());
    }
}
