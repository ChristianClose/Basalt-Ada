//! The `--config` file as text — a port of `serve/config_text.py`.
//!
//! `config_text.py` is the config editor's server side: its problems by line, an edit put on a file
//! that changed meanwhile, and the write. The pure text helpers:
//!
//! * [`DOTS`] / `dots` (`_dots`) — the dots that stand for a secret's value, an HMAC-SHA256 over a
//!   per-process random salt, so the dots say nothing about the value and are stable within a run;
//! * `hides` (`_hides`) — whether a key may hold a secret;
//! * `hide` / `unhide` — a text's secret values as dots, and the dots back under their key;
//! * `bare` — a text without its comments, and without the lines that held nothing else;
//! * `commas` — a comma between two members of a block and none after the last;
//! * `reads` (`_reads`) — whether a text is a JSON object.
//!
//! The rest of the module — `merge`, `_hunks`, `_same`, `_applied`, `_settled`, `_Lines`, `unknown`,
//! `_by_hand`, the `ConfigText` class and its `json.JSONDecodeError` reporting — is ported below.
//! What stays with later slices: the `Frames`/`Routes` test classes of `test_config_text.py` (the
//! state stream and the routes), which need the handler.
//!
//! The tests mirror `serve/tests/test_config_text.py` case for case: the pure-function tests in
//! `mod tests`, the `ConfigText` tests (the `Text` class) in `mod text_tests`.
//!
//! # Deviations from the Python
//!
//! * `SALT` is a per-process `OnceLock<[u8; 16]>` filled by `getrandom`, mirroring
//!   `os.urandom(16)`. It is random per run, so the exact dot values differ from any Python run;
//!   the tests only assert the round-trip, the `DOTS` prefix and the length, never a fixed digest.
//! * `_hides` re-checks `ENGINE_FLAGS`, which `secret_name` already folds in, so `hides` is
//!   exactly `secret_name` (the Python's extra `and` is idempotent).
//! * `commas` computes match offsets in characters, not bytes: `without_comments` blanks each
//!   comment code point with one space, so character positions survive but byte positions do not
//!   when a comment holds a multi-byte code point. Python slices by character throughout.
//! * The `json.JSONDecodeError` branch of `_problems` needs the reader's message and position,
//!   which `serde_json` does not report Python's way. `json_error` scans the text the way CPython's
//!   JSON scanner does and reports the same messages and character positions; its `Invalid \escape`
//!   wording follows the pure-Python scanner (an edge no test reaches). A text `serde_json` rejects
//!   where CPython's `json.loads` accepts it (a `NaN` literal, say) is reported as an error here.
//! * `ConfigText`'s `_settings` is an injectable seam (`settings`), the counterpart of the test's
//!   `self.tab._settings = ...` monkeypatch; `test_no_file_and_read_only`'s
//!   `mock.patch.object(ConfigEditor, "writable")` becomes a `chmod` of the fixture file (the tests
//!   run unprivileged, so `access(2)` honours the mode).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, OnceLock};
use std::time::UNIX_EPOCH;

use hmac::{Hmac, Mac};
use indexmap::IndexMap;
use regex::Regex;
use serde_json::{json, Value};
use sha2::Sha256;

use crate::config::{build_parser, config_name, engine_flags_of_bin, model_settings, problems, read_config};
use crate::config_edit::{block_of, BY_HAND, ConfigEditor, EditError, ENGINE_KEYS, ENTRY_KEYS, SERVER_KEYS};
use crate::difflib::{get_close_matches, Op, SequenceMatcher};
use crate::flag_table;
use crate::start_checks::{check_start, model_file_problems};

use crate::config::secret_name;

/// The dots that stand for a secret's value (`config_text.DOTS`): eight bullets, saying nothing.
pub const DOTS: &str = "••••••••";

type HmacSha256 = Hmac<Sha256>;

/// The per-process salt the dots are keyed with (`config_text.SALT = os.urandom(16)`).
static SALT: OnceLock<[u8; 16]> = OnceLock::new();

fn salt() -> &'static [u8; 16] {
    SALT.get_or_init(|| {
        let mut bytes = [0u8; 16];
        getrandom::getrandom(&mut bytes).expect("random bytes for the config-text salt");
        bytes
    })
}

/// `_dots` in `serve/config_text.py`: the dots that stand for a value — always the same ones for a
/// value, which say nothing about it. `DOTS` plus the first six hex digits of an HMAC-SHA256.
fn dots(value: &str) -> String {
    let mut mac = <HmacSha256 as Mac>::new_from_slice(salt()).expect("HMAC takes a key of any size");
    mac.update(value.as_bytes());
    let digest = mac.finalize().into_bytes();
    let hex: String = digest.iter().copied().take(3).map(|byte| format!("{byte:02x}")).collect();
    format!("{DOTS}{hex}")
}

/// `_hides` in `serve/config_text.py`: whether a key may hold a secret. The Python is
/// `secret_name(key) and config_name(key) not in ENGINE_FLAGS`; `secret_name` already exempts the
/// engine's flags, so the second clause is redundant and this is exactly `secret_name`.
fn hides(key: &str) -> bool {
    secret_name(key)
}

/// A key and its value — a string, a list or a bare word (`config_text.PAIR`). Group 1 is the
/// `"key": ` prefix, group 2 the key's inner text, group 3 the value.
static PAIR: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"("((?:[^"\\\n]|\\.)*)"\s*:\s*)("(?:[^"\\\n]|\\.)+"|\[[^\]]*\]|[^\s,"\[\]{}/]+)"#).unwrap()
});

/// `hide` in `serve/config_text.py`: `text` with its secret values as dots, and the values as
/// written. A value under another key stays as the dots (a check refuses them there).
pub fn hide(text: &str) -> (String, Vec<String>) {
    let mut values: Vec<String> = Vec::new();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0usize;
    for caps in PAIR.captures_iter(text) {
        let whole = caps.get(0).expect("a PAIR match has a whole match");
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let key = caps.get(2).map_or("", |m| m.as_str());
        let value = caps.get(3).map_or("", |m| m.as_str());
        out.push_str(&text[copied..whole.start()]);
        if hides(key) {
            values.push(value.to_string());
            out.push_str(&format!("{prefix}\"{}\"", dots(value)));
        } else {
            out.push_str(whole.as_str());
        }
        copied = whole.end();
    }
    out.push_str(&text[copied..]);
    (out, values)
}

/// `unhide` in `serve/config_text.py`: `text` with the values of `values` in place of their dots.
/// Only under a key that hides its value — anywhere else the dots stay, and a check refuses them,
/// or a move to another key would show the value.
pub fn unhide(text: &str, values: &[String]) -> String {
    let mut of: HashMap<String, String> = HashMap::with_capacity(values.len());
    for value in values {
        of.insert(format!("\"{}\"", dots(value)), value.clone());
    }
    let mut out = String::with_capacity(text.len());
    let mut copied = 0usize;
    for caps in PAIR.captures_iter(text) {
        let whole = caps.get(0).expect("a PAIR match has a whole match");
        let prefix = caps.get(1).map_or("", |m| m.as_str());
        let key = caps.get(2).map_or("", |m| m.as_str());
        let value = caps.get(3).map_or("", |m| m.as_str());
        out.push_str(&text[copied..whole.start()]);
        match of.get(value) {
            Some(original) if hides(key) => {
                out.push_str(prefix);
                out.push_str(original);
            }
            _ => out.push_str(whole.as_str()),
        }
        copied = whole.end();
    }
    out.push_str(&text[copied..]);
    out
}

/// `bare` in `serve/config_text.py`: `text` without its comments, and without the lines that held
/// nothing else.
pub fn bare(text: &str) -> String {
    let stripped = crate::config_json::without_comments(text);
    text.split('\n')
        .zip(stripped.split('\n'))
        .filter(|(a, b)| !b.trim().is_empty() || a.trim().is_empty())
        .map(|(_a, b)| b.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The tokens `commas` looks at: a quoted string, one structural punctuation, or a bare word.
static COMMA_TOKEN: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#""(?:[^"\\\n]|\\.)*"|[{}\[\]:,]|[^\s"{}\[\]:,]+"#).unwrap()
});

/// A token after which no comma belongs: an opener, a colon, or a comma already there.
fn is_left_separator(token: &str) -> bool {
    matches!(token, "{" | "[" | ":" | ",")
}

/// A token before which no comma belongs: a closer, a colon, or a comma already there.
fn is_right_separator(token: &str) -> bool {
    matches!(token, "}" | "]" | ":" | ",")
}

/// `commas` in `serve/config_text.py`: `text` with a comma between two members of a block and none
/// after the last — lines of two versions beside each other bring one too many or too few.
pub fn commas(text: &str) -> String {
    let stripped = crate::config_json::without_comments(text);
    // (character offset of the match's start, of its end, the token) of the previous match.
    let mut before: Option<(usize, usize, String)> = None;
    let mut fixes: Vec<(usize, usize, &'static str)> = Vec::new();
    for m in COMMA_TOKEN.find_iter(&stripped) {
        let token = m.as_str().to_string();
        let start = stripped[..m.start()].chars().count();
        let end = stripped[..m.end()].chars().count();
        if let Some((b_start, b_end, before_token)) = &before {
            if before_token == "," && (token == "}" || token == "]") {
                // A comma right before a closer is one too many: drop it.
                fixes.push((*b_start, *b_end, ""));
            } else if !is_left_separator(before_token) && !is_right_separator(&token) {
                // Two members beside each other with no comma between: put one.
                fixes.push((*b_end, *b_end, ","));
            }
        }
        before = Some((start, end, token));
    }
    let mut chars: Vec<char> = text.chars().collect();
    for (start, stop, replacement) in fixes.into_iter().rev() {
        chars.splice(start..stop, replacement.chars());
    }
    chars.into_iter().collect()
}

/// `_reads` in `serve/config_text.py`: whether `text` is a JSON object (comments aside).
pub fn reads(text: &str) -> bool {
    let stripped = crate::config_json::without_comments(text);
    matches!(serde_json::from_str::<Value>(&stripped), Ok(Value::Object(_)))
}

// ---- an edit and a file that changed under it ----

/// `COMMA` in `serve/config_text.py`: the comma at a line's end, with the whitespace and comment
/// after it.
static COMMA_TRAIL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r",(\s*(?://.*)?)$").unwrap());

/// `_same` in `serve/config_text.py`: lines without the comma after them, which comes and goes
/// with the line below.
fn same(lines: &[String]) -> Vec<String> {
    lines
        .iter()
        .map(|line| COMMA_TRAIL.replace(line, "$1").into_owned())
        .collect()
}

/// `KEY` in `serve/config_text.py`: the quoted key a line sets, if it sets one.
static KEY: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"^\s*("(?:[^"\\\n]|\\.)*")\s*:"#).unwrap()
});

/// A key a line sets: the quoted key itself, or a sentinel for a keyless line that is never equal
/// to another (Python's `object()`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum KeyTok {
    /// The quoted key the line sets.
    Key(String),
    /// A keyless line: a unique id, never pairing with another sentinel.
    Unique(u64),
}

/// The ids the keyless sentinels carry, unique across every [`keys`] call, as `object()` is.
static UNIQUE: AtomicU64 = AtomicU64::new(0);

/// `keys` in `_hunks`: the keys a set of lines sets, a unique sentinel for the keyless ones.
fn keys(lines: &[String]) -> Vec<KeyTok> {
    lines
        .iter()
        .map(|line| match KEY.captures(line) {
            Some(caps) => KeyTok::Key(caps.get(1).expect("a KEY match has a key").as_str().to_string()),
            None => KeyTok::Unique(UNIQUE.fetch_add(1, Ordering::Relaxed)),
        })
        .collect()
}

/// One hunk of [`hunks`]: `base[start..stop]` became `lines` on `side`.
#[derive(Debug, Clone)]
struct Hunk {
    /// The first line of the run in `base`.
    start: usize,
    /// The line after the run in `base`.
    stop: usize,
    /// 0 for the disk's text, 1 for the edit's.
    side: usize,
    /// The lines `new` has for that run.
    lines: Vec<String>,
}

/// One stretch of changed lines as hunks: where both sides have as many, a hunk of its own per
/// line; otherwise one hunk for the whole stretch.
fn differ(out: &mut Vec<Hunk>, new: &[String], side: usize, i: usize, i2: usize, j: usize, j2: usize) {
    if i2 - i == j2 - j {
        for k in 0..(i2 - i) {
            out.push(Hunk {
                start: i + k,
                stop: i + k + 1,
                side,
                lines: vec![new[j + k].clone()],
            });
        }
    } else if i < i2 || j < j2 {
        out.push(Hunk {
            start: i,
            stop: i2,
            side,
            lines: new[j..j2].to_vec(),
        });
    }
}

/// `_hunks` in `serve/config_text.py`: what `new` changes in `base` — (from, to, side, lines), the
/// lines base[from:to] became. In a run of changed lines one that sets the same key on both sides
/// is a hunk of its own, and so is each line where both sides have as many.
fn hunks(base: &[String], new: &[String], side: usize) -> Vec<Hunk> {
    let mut out: Vec<Hunk> = Vec::new();
    let mut sm = SequenceMatcher::new(same(base), same(new), false);
    for (op, i, i2, j, j2) in sm.get_opcodes() {
        if op == Op::Equal {
            continue;
        }
        let (mut a, mut b) = (i, j);
        let mut sm2 = SequenceMatcher::new(keys(&base[i..i2]), keys(&new[j..j2]), false);
        for m in sm2.get_matching_blocks() {
            differ(&mut out, new, side, a, i + m.a0, b, j + m.b0);
            differ(&mut out, new, side, i + m.a0, i + m.a0 + m.size, j + m.b0, j + m.b0 + m.size);
            a = i + m.a0 + m.size;
            b = j + m.b0 + m.size;
        }
    }
    out
}

/// `_applied` in `serve/config_text.py`: the lines of `base` with one side's hunks put in.
fn applied(base: &[String], hunks: &[Hunk], start: usize, stop: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut at = start;
    for h in hunks {
        out.extend_from_slice(&base[at..h.start]);
        out.extend_from_slice(&h.lines);
        at = h.stop;
    }
    out.extend_from_slice(&base[at..stop]);
    out
}

/// One part of [`merge`]: settled lines, or the two versions of a place both texts changed.
#[derive(Debug, Clone)]
pub enum Part {
    /// Lines that stand in the merged text: ("" in Python).
    Same(Vec<String>),
    /// A place both texts changed: the disk's lines, then the edit's ("?" in Python).
    Both(Vec<String>, Vec<String>),
}

impl Part {
    /// The marker: "" for settled lines, "?" for a place both texts changed.
    pub fn marker(&self) -> &str {
        match self {
            Part::Same(_) => "",
            Part::Both(..) => "?",
        }
    }

    /// The lines of a settled part (and the disk's of an open place).
    #[allow(dead_code)] // staged: the config editor's diff view reads a part's lines once it is wired.
    pub fn lines(&self) -> &[String] {
        match self {
            Part::Same(lines) => lines,
            Part::Both(theirs, _) => theirs,
        }
    }
}

/// `merge` in `serve/config_text.py`: the lines of `base` with the changes of both texts —
/// a settled part, or a `?` part where both changed the same ones. What both add at one place
/// stays, the disk's first.
pub fn merge(base: &str, mine: &str, disk: &str) -> Vec<Part> {
    let a: Vec<String> = base.split('\n').map(str::to_string).collect();
    let mut hs: Vec<Hunk> = hunks(&a, &disk.split('\n').map(str::to_string).collect::<Vec<_>>(), 0);
    hs.extend(hunks(&a, &mine.split('\n').map(str::to_string).collect::<Vec<_>>(), 1));
    // Python sorts the hunks by (from, to, side) with a stable sort, so same-key hunks keep the
    // disk's before the edit's.
    hs.sort_by(|x, y| (x.start, x.stop, x.side).cmp(&(y.start, y.stop, y.side)));
    let mut out: Vec<Part> = Vec::new();
    let mut at = 0usize;
    let mut qi = 0usize;
    while qi < hs.len() {
        let start = hs[qi].start;
        let mut stop = hs[qi].stop;
        let mut group: Vec<Hunk> = vec![hs[qi].clone()];
        qi += 1;
        while qi < hs.len() && (hs[qi].start < stop || (hs[qi].start == start && hs[qi].stop == stop)) {
            stop = stop.max(hs[qi].stop);
            group.push(hs[qi].clone());
            qi += 1;
        }
        out.push(Part::Same(a[at..start].to_vec()));
        let theirs = applied(
            &a,
            &group.iter().filter(|h| h.side == 0).cloned().collect::<Vec<_>>(),
            start,
            stop,
        );
        let ours = applied(
            &a,
            &group.iter().filter(|h| h.side == 1).cloned().collect::<Vec<_>>(),
            start,
            stop,
        );
        let sides: HashSet<usize> = group.iter().map(|h| h.side).collect();
        if sides.len() == 1 {
            out.push(Part::Same(if sides.contains(&1) { ours } else { theirs }));
        } else if same(&ours) == same(&theirs) {
            out.push(Part::Same(theirs));
        } else if start == stop {
            let mut both = theirs;
            both.extend(ours);
            out.push(Part::Same(both));
        } else {
            out.push(Part::Both(theirs, ours));
        }
        at = stop;
    }
    out.push(Part::Same(a[at..].to_vec()));
    out
}

/// `_settled` in `serve/config_text.py`: (the text, None) once `picks` (True: mine) answer every
/// "?" of [`merge`]'s parts in order, else ("", the lines to show: [" ", line], both versions of an
/// open place as "-" the disk's and "+" mine, and ["?", its number] after them).
pub fn settled(parts: &[Part], picks: &[bool]) -> (String, Option<Vec<Vec<String>>>) {
    let mut left: Vec<bool> = picks.to_vec();
    let mut lines: Vec<String> = Vec::new();
    let mut view: Vec<Vec<String>> = Vec::new();
    let mut open = 0usize;
    for part in parts {
        match part {
            Part::Both(theirs, ours) => {
                if left.is_empty() {
                    for x in theirs {
                        view.push(vec!["-".to_string(), x.clone()]);
                    }
                    for x in ours {
                        view.push(vec!["+".to_string(), x.clone()]);
                    }
                    view.push(vec!["?".to_string(), open.to_string()]);
                    open += 1;
                    continue;
                }
                let got = if left.remove(0) { ours } else { theirs };
                lines.extend(got.iter().cloned());
                for x in got {
                    view.push(vec![" ".to_string(), x.clone()]);
                }
            }
            Part::Same(settled_lines) => {
                lines.extend(settled_lines.iter().cloned());
                for x in settled_lines {
                    view.push(vec![" ".to_string(), x.clone()]);
                }
            }
        }
    }
    if open > 0 {
        (String::new(), Some(view))
    } else {
        (commas(&lines.join("\n")), None)
    }
}

// ---- what is wrong, and where ----

/// `SYNTAX` in `serve/config_text.py`: the JSON reader's words, for a person.
fn syntax_msg(msg: &str) -> &str {
    match msg {
        "Expecting ',' delimiter" => "a comma is missing after this",
        "Expecting ':' delimiter" => "a colon is missing after the key",
        "Expecting value" => "a value is missing here",
        "Extra data" => "the file already ended before this",
        "Expecting property name enclosed in double quotes" => "a key in double quotes belongs here",
        "Unterminated string starting at" | "Invalid control character at" => "this text has no closing quote",
        "Illegal trailing comma before end of object" | "Illegal trailing comma before end of array" => {
            "this comma is one too many"
        }
        other => other,
    }
}

/// The number of line ends `text` has before character `stop`.
fn count_nl(text: &str, stop: usize) -> usize {
    text.chars().take(stop).filter(|c| *c == '\n').count()
}

fn is_json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

fn skip_json_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && is_json_space(chars[i]) {
        i += 1;
    }
    i
}

/// The string opening at `at`, as CPython's scanner reads it: the index after its closing quote,
/// or its error.
fn scan_json_string(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
    let start = at;
    let mut i = at + 1;
    loop {
        if i >= chars.len() {
            return Err(("Unterminated string starting at".to_string(), start));
        }
        let c = chars[i];
        if c == '"' {
            return Ok(i + 1);
        }
        if c == '\\' {
            i += 1;
            if i >= chars.len() {
                return Err(("Unterminated string starting at".to_string(), start));
            }
            match chars[i] {
                '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => {}
                'u' => {
                    if i + 4 >= chars.len() || !chars[i + 1..i + 5].iter().all(|c| c.is_ascii_hexdigit()) {
                        return Err(("Invalid \\uXXXX escape".to_string(), i));
                    }
                    i += 4;
                }
                other => return Err((format!("Invalid \\escape: '{other}'"), i - 1)),
            }
        } else if (c as u32) < 0x20 {
            return Err(("Invalid control character at".to_string(), i));
        }
        i += 1;
    }
}

/// The number opening at `at`, as CPython's number regex reads it: the index after it, or its
/// error. An exponent only when it is well formed, so `1e}` leaves the `e` for the container to
/// trip on, as CPython does.
fn scan_json_number(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
    let mut i = at;
    if chars.get(i) == Some(&'-') {
        i += 1;
    }
    match chars.get(i) {
        Some('0') => {
            i += 1;
        }
        Some(c) if c.is_ascii_digit() => {
            while chars.get(i).is_some_and(|c| c.is_ascii_digit()) {
                i += 1;
            }
        }
        _ => return Err(("Expecting value".to_string(), at)),
    }
    if chars.get(i) == Some(&'.') {
        i += 1;
        if !chars.get(i).is_some_and(|c| c.is_ascii_digit()) {
            return Err(("Expecting value".to_string(), at));
        }
        while chars.get(i).is_some_and(|c| c.is_ascii_digit()) {
            i += 1;
        }
    }
    if matches!(chars.get(i), Some('e') | Some('E')) {
        let mut j = i + 1;
        if matches!(chars.get(j), Some('+') | Some('-')) {
            j += 1;
        }
        if chars.get(j).is_some_and(|c| c.is_ascii_digit()) {
            while chars.get(j).is_some_and(|c| c.is_ascii_digit()) {
                j += 1;
            }
            i = j;
        }
    }
    Ok(i)
}

/// The literal `word` at `at`, as CPython's scanner reads it.
fn scan_json_literal(chars: &[char], at: usize, word: &str) -> Result<usize, (String, usize)> {
    let len = word.chars().count();
    if chars.iter().skip(at).take(len).copied().eq(word.chars()) {
        Ok(at + len)
    } else {
        Err(("Expecting value".to_string(), at))
    }
}

fn scan_json_value(chars: &[char], mut i: usize) -> Result<usize, (String, usize)> {
    i = skip_json_ws(chars, i);
    match chars.get(i) {
        Some('"') => scan_json_string(chars, i),
        Some('{') => scan_json_object(chars, i),
        Some('[') => scan_json_array(chars, i),
        Some('t') => scan_json_literal(chars, i, "true"),
        Some('f') => scan_json_literal(chars, i, "false"),
        Some('n') => scan_json_literal(chars, i, "null"),
        Some(c) if *c == '-' || c.is_ascii_digit() => scan_json_number(chars, i),
        _ => Err(("Expecting value".to_string(), i)),
    }
}

fn scan_json_object(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
    let mut i = skip_json_ws(chars, at + 1);
    if chars.get(i) == Some(&'}') {
        return Ok(i + 1);
    }
    loop {
        if chars.get(i) != Some(&'"') {
            return Err(("Expecting property name enclosed in double quotes".to_string(), i));
        }
        i = scan_json_string(chars, i)?;
        i = skip_json_ws(chars, i);
        if chars.get(i) != Some(&':') {
            return Err(("Expecting ':' delimiter".to_string(), i));
        }
        i = scan_json_value(chars, i + 1)?;
        i = skip_json_ws(chars, i);
        match chars.get(i) {
            Some('}') => return Ok(i + 1),
            Some(',') => {
                i = skip_json_ws(chars, i + 1);
            }
            _ => return Err(("Expecting ',' delimiter".to_string(), i)),
        }
    }
}

fn scan_json_array(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
    let mut i = skip_json_ws(chars, at + 1);
    if chars.get(i) == Some(&']') {
        return Ok(i + 1);
    }
    loop {
        i = scan_json_value(chars, i)?;
        i = skip_json_ws(chars, i);
        match chars.get(i) {
            Some(']') => return Ok(i + 1),
            Some(',') => {
                i = skip_json_ws(chars, i + 1);
            }
            _ => return Err(("Expecting ',' delimiter".to_string(), i)),
        }
    }
}

/// The first error `json.loads` would make of `blank`, as CPython reports it: the message and the
/// character position (`config_text._problems`'s `json.JSONDecodeError` branch).
fn json_error(blank: &str) -> (String, usize) {
    let chars: Vec<char> = blank.chars().collect();
    match scan_json_value(&chars, 0) {
        Err(err) => err,
        Ok(end) => {
            let after = skip_json_ws(&chars, end);
            // A text serde_json rejects where CPython's reader accepts it (a NaN literal, say):
            // report the position at the end rather than fail.
            ("Extra data".to_string(), after)
        }
    }
}

/// `_Lines` in `serve/config_text.py`: where the settings of a config text stand — line numbers
/// from 1.
pub struct Lines {
    /// (line, key) of a key its block already sets.
    twice: Vec<(usize, String)>,
    /// "server", "engine", "models[0]" -> (its line, {key as written: line}).
    blocks: IndexMap<String, (usize, IndexMap<String, usize>)>,
}

/// `_Lines.line`: the line `at` stands on, from 1.
fn line_at(blank: &str, at: usize) -> usize {
    blank.chars().take(at).filter(|c| *c == '\n').count() + 1
}

/// `_Lines._add`: one block's line and the line of each key it sets, and the keys a block already
/// sets.
fn add_block(
    blank: &str,
    twice: &mut Vec<(usize, String)>,
    blocks: &mut IndexMap<String, (usize, IndexMap<String, usize>)>,
    name: &str,
    at: usize,
    start: usize,
) {
    let chars: Vec<char> = blank.chars().collect();
    let mut keys: IndexMap<String, usize> = IndexMap::new();
    if chars.get(start) == Some(&'{') {
        for member in &block_of(&chars, start).members {
            if let Some(key) = &member.name {
                let line = line_at(blank, member.start);
                if keys.contains_key(key) {
                    twice.push((line, key.clone()));
                }
                keys.insert(key.clone(), line);
            }
        }
    }
    blocks.insert(name.to_string(), (line_at(blank, at), keys));
}

/// The words a problem's path and message name, as [`Lines::find`] looks for them.
static WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z][\w-]+").unwrap());

impl Lines {
    fn new(text: &str) -> Self {
        let blank = crate::config_json::without_comments(text);
        let chars: Vec<char> = blank.chars().collect();
        let mut twice: Vec<(usize, String)> = Vec::new();
        let mut blocks: IndexMap<String, (usize, IndexMap<String, usize>)> = IndexMap::new();
        if let Some(open_at) = chars.iter().position(|c| *c == '{') {
            for member in &block_of(&chars, open_at).members {
                let name = member.name.clone().unwrap_or_default();
                if name == "models" && chars.get(member.value_start) == Some(&'[') {
                    for (i, entry) in block_of(&chars, member.value_start).members.iter().enumerate() {
                        add_block(&blank, &mut twice, &mut blocks, &format!("models[{i}]"), entry.start, entry.start);
                    }
                } else {
                    add_block(&blank, &mut twice, &mut blocks, &name, member.start, member.value_start);
                }
            }
        }
        Self { twice, blocks }
    }

    /// `find` in `serve/config_text.py`: the line a problem is about, 0 when nothing says: its
    /// path, else the one place that sets a key its words name.
    fn find(&self, path: Option<&str>, message: &str) -> usize {
        let path = path.unwrap_or("");
        let (block, key) = match path.split_once('.') {
            Some((b, k)) => (b, k),
            None => (path, ""),
        };
        if let Some(&(line, ref keys)) = self.blocks.get(block) {
            return keys.get(key).copied().unwrap_or(line);
        }
        for word in WORDS.find_iter(&format!("{path} {message}")) {
            let word = word.as_str();
            let at: Vec<usize> = self
                .blocks
                .values()
                .flat_map(|(_, keys)| keys.iter())
                .filter(|(name, _)| config_name(name) == word)
                .map(|(_, line)| *line)
                .collect();
            if at.len() == 1 {
                return at[0];
            }
        }
        0
    }
}

/// `KEYS` in `serve/config_text.py`: what the config may hold in each block, for the page to
/// complete.
fn keys_for(block: &str) -> Vec<String> {
    let set = match block {
        "server" => &SERVER_KEYS,
        "engine" => &ENGINE_KEYS,
        "entry" => &ENTRY_KEYS,
        _ => return Vec::new(),
    };
    let mut out: Vec<String> = set.iter().cloned().collect();
    out.sort();
    out
}

fn in_server_flags(name: &str) -> bool {
    flag_table::load().get("server").is_some_and(|table| table.contains_key(name))
}

fn in_engine_flags(name: &str) -> bool {
    flag_table::load().get("engine").is_some_and(|table| table.contains_key(name))
}

/// `unknown` in `serve/config_text.py`: {place: words} of every key that no flag has, with the
/// closest one its block takes.
fn unknown(lines: &Lines) -> IndexMap<String, String> {
    let mut out: IndexMap<String, String> = IndexMap::new();
    for (block, (_, keys)) in &lines.blocks {
        let known: Vec<String> = if block == "server" || block == "engine" || block.contains('[') {
            keys_for(if block.starts_with("models[") { "entry" } else { block })
        } else {
            Vec::new()
        };
        if known.is_empty() {
            continue;
        }
        for (key, _) in keys {
            let name = config_name(key);
            let apikey = name.replace('-', "").starts_with("apikey");
            if !in_server_flags(&name) && !in_engine_flags(&name) && !apikey {
                let near = get_close_matches(&name, &known, 1, 0.6);
                let mut message = String::from("not a setting");
                if let Some(close) = near.first() {
                    message.push_str(&format!("; did you mean {close}?"));
                }
                out.insert(format!("{block}.{key}"), message);
            }
        }
    }
    out
}

/// A [`by_hand`] counter: ((config name, kind of block, its value as JSON), count).
type ByHand = IndexMap<(String, String, String), usize>;

/// `json.dumps` as Python's does, for the counter keys: the same separators and the same escaping.
fn py_dumps(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => py_number(n),
        Value::String(s) => py_json_string(s),
        Value::Array(items) => format!("[{}]", items.iter().map(py_dumps).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", py_json_string(k), py_dumps(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        py_float(n.as_f64().unwrap_or(0.0))
    }
}

fn py_json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        let cp = c as u32;
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if cp < 0x20 => out.push_str(&format!("\\u{cp:04x}")),
            _ if cp < 0x7f => out.push(c),
            _ if cp <= 0xffff => out.push_str(&format!("\\u{cp:04x}")),
            _ => {
                let v = cp - 0x10000;
                out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff)));
            }
        }
    }
    out.push('"');
    out
}

fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".to_string();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let mut out = format!("{f}");
    if !out.contains('.') && !out.contains('e') && !out.contains('E') {
        out.push_str(".0");
    }
    out
}

/// Counter subtraction: the entries of `a` above `b`'s, as Python's `Counter - Counter`.
fn counter_over(a: &ByHand, b: &ByHand) -> ByHand {
    let mut out: ByHand = IndexMap::new();
    for (key, count) in a {
        let over = count.saturating_sub(b.get(key).copied().unwrap_or(0));
        if over > 0 {
            out.insert(key.clone(), over);
        }
    }
    out
}

/// `_by_hand` in `serve/config_text.py`: what a config's blocks set of the flags marked `by_hand`
/// (who may use the server, programs, files written over, diagnostics): each key with the kind of
/// block it is in and its value.
fn by_hand(text: &str) -> ByHand {
    let mut out: ByHand = IndexMap::new();
    if !reads(text) {
        return out;
    }
    let Ok(cfg) = serde_json::from_str::<Value>(&crate::config_json::without_comments(text)) else {
        return out;
    };
    let models: Vec<Value> = match cfg.get("models") {
        Some(Value::Array(items)) => items.clone(),
        _ => Vec::new(),
    };
    let mut blocks: Vec<(&str, Option<&Value>)> =
        vec![("server", cfg.get("server")), ("engine", cfg.get("engine"))];
    for entry in &models {
        blocks.push(("entry", Some(entry)));
    }
    for (kind, block) in blocks {
        let Some(Value::Object(entries)) = block else { continue };
        for (key, value) in entries {
            let name = config_name(key);
            if BY_HAND.contains(&name) {
                *out.entry((name, kind.to_string(), py_dumps(value))).or_insert(0) += 1;
            }
        }
    }
    out
}

// ---- the config file as text for the console ----

/// The per-process boot tag (`config_text.BOOT = os.urandom(4).hex()`): revisions of an earlier
/// run of the server are not this one's.
static BOOT: OnceLock<String> = OnceLock::new();

fn boot() -> &'static str {
    BOOT.get_or_init(|| {
        let mut bytes = [0u8; 4];
        getrandom::getrandom(&mut bytes).expect("random bytes for the config-text boot tag");
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    })
}

/// (mtime ns, size, inode) of a file, as `os.stat` reports it; None when it cannot be stat'ed.
type StatKey = (i64, u64, u64);

#[allow(dead_code)] // staged: the config editor's file-change detection calls this.
fn stat_key(path: &Path) -> Option<StatKey> {
    let md = std::fs::metadata(path).ok()?;
    let nanos = md
        .modified()
        .ok()?
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0);
    Some((nanos, md.len(), md.ino()))
}

/// The config file as text for the console's config editor (`config_text.ConfigText`).
pub struct ConfigText {
    /// The editor the page edits through.
    pub editor: ConfigEditor,
    /// What the file on disk sets, comments aside; None when it can't be read.
    started: Option<Value>,
    /// What [`pending`] last read: (the file's stat, its answer).
    #[allow(dead_code)] // staged: `pending`'s stat cache rides the config editor's wiring.
    seen: Option<(Option<StatKey>, bool)>,
    /// The `_settings` seam: what the file on disk sets now. The test replaces it the way it
    /// replaces the bound method.
    pub(crate) settings: Arc<dyn Fn() -> Option<Value> + Send + Sync>,
}

impl ConfigText {
    pub fn new(editor: ConfigEditor) -> Self {
        let settings: Arc<dyn Fn() -> Option<Value> + Send + Sync> = {
            let path = editor.path.clone();
            Arc::new(move || {
                let path = path.as_ref()?;
                read_config(&path.to_string_lossy(), None).ok()
            })
        };
        let started = settings();
        Self {
            editor,
            started,
            seen: None,
            settings,
        }
    }

    /// `pending` in `serve/config_text.py`: whether the file sets other things than the server
    /// started with, so a restart would change them. Asked with every state frame: the file is
    /// read only when its stat is another one.
    #[allow(dead_code)] // staged: the state frame that asks this rides the config editor's wiring.
    pub fn pending(&mut self) -> bool {
        if self.started.is_none() {
            return false;
        }
        let path = match self.editor.path.as_ref() {
            Some(p) => p.clone(),
            None => return false,
        };
        let now = stat_key(&path);
        if self.seen.as_ref().map_or(true, |(seen, _)| *seen != now) {
            let changed = (self.settings)() != self.started;
            self.seen = Some((now, changed));
        }
        self.seen.as_ref().map_or(false, |(_, changed)| *changed)
    }

    /// `_disk` in `serve/config_text.py`: (the file's text with plain line ends, as a page's field
    /// holds it, its revision for the page).
    fn disk(&self) -> Result<(String, String), EditError> {
        let (text, revision) = self.editor.read()?;
        Ok((text.replace("\r\n", "\n"), format!("{revision}.{}", boot())))
    }

    fn shown(text: &str, local: bool) -> String {
        if local {
            hide(text).0
        } else {
            hide(&bare(text)).0
        }
    }

    fn to_text(text: &Value) -> Result<String, EditError> {
        match text {
            Value::String(s) => Ok(s.replace("\r\n", "\n")),
            _ => Err(EditError::Value("send {\"text\": TEXT}".to_string())),
        }
    }

    fn editable(&self, local: bool) -> Result<(), EditError> {
        if !local || self.editor.path.is_none() {
            return Err(EditError::Value("this file can't be edited here".to_string()));
        }
        Ok(())
    }

    /// `read` in `serve/config_text.py`: the file for the page. `why` says what keeps it from
    /// being edited; only the revision when the page has this one.
    pub fn read(&self, revision: Option<&str>, local: bool) -> Result<Value, EditError> {
        let path = match self.editor.path.as_ref() {
            None => return Ok(json!({"why": "no-file"})),
            Some(p) => p.clone(),
        };
        let (text, now) = self.disk()?;
        let restart = self.started.is_some() && (self.settings)() != self.started;
        let mut out = json!({"revision": now, "restart": restart});
        if revision == Some(now.as_str()) {
            return Ok(out);
        }
        let why = if local && self.editor.writable() {
            ""
        } else if local {
            "read-only"
        } else {
            "remote"
        };
        out["file"] = json!(path.to_string_lossy());
        out["text"] = json!(Self::shown(&text, local));
        out["why"] = json!(why);
        out["keys"] = json!({
            "server": keys_for("server"),
            "engine": keys_for("engine"),
            "entry": keys_for("entry"),
        });
        Ok(out)
    }

    /// `_problems` in `serve/config_text.py`: [{line, message}] of a text, `line` 0 for the file
    /// as a whole, by the checks a start makes. Without `here` — a browser on this machine — also
    /// what it changes of `old` that only such a one may (`by_hand` names the key).
    pub(crate) fn problems(&self, text: &str, old: &str, here: bool) -> Vec<Value> {
        let blank = crate::config_json::without_comments(text);
        let raw: Value = match serde_json::from_str(&blank) {
            Ok(value) => value,
            Err(_) => {
                let (msg, pos) = json_error(&blank);
                // The reader stops at the next word: for a missing comma, the comma belongs before it.
                let comma = msg == "Expecting ',' delimiter";
                let at = if comma {
                    blank
                        .chars()
                        .take(pos)
                        .collect::<String>()
                        .trim_end()
                        .chars()
                        .count()
                        .saturating_sub(1)
                } else {
                    pos
                };
                let line = count_nl(text, at) + 1;
                return vec![json!({"line": line, "message": syntax_msg(&msg)})];
            }
        };
        let lines = if raw.is_object() { Some(Lines::new(text)) } else { None };
        let found_ps =
            problems(&self.editor.path_str(), self.editor.engine_bin.as_deref(), Some(text), &engine_flags_of_bin);
        let mut found: Vec<(Option<String>, String)> =
            found_ps.iter().map(|p| (p.path.clone(), p.message.clone())).collect();
        let strange: IndexMap<String, String> = match &lines {
            Some(l) => unknown(l),
            None => IndexMap::new(),
        };
        found.retain(|(p, _)| p.as_ref().map_or(true, |p| !strange.contains_key(p)));
        if found.is_empty() && strange.is_empty() {
            match model_settings(&build_parser(), &self.editor.cli, None, Some(text))
                .and_then(|settings| check_start(&settings).map(|()| settings))
            {
                Err(why) => found.push((None, why)),
                Ok(settings) => {
                    for (i, one) in settings.iter().enumerate() {
                        for message in model_file_problems(std::slice::from_ref(one)) {
                            // The message's words after the first ": ", cut before the file's note.
                            let after = message.split_once(": ").map_or(message.as_str(), |(_, rest)| rest);
                            let head = after.split_once(" (the \"model\"").map_or(after, |(head, _)| head);
                            found.push((Some(format!("models[{i}].model")), head.to_string()));
                        }
                    }
                }
            }
        }
        let mut out: Vec<Value> = Vec::new();
        let reported = found
            .into_iter()
            .chain(strange.into_iter().map(|(p, m)| (Some(p), m)));
        for (path, message) in reported {
            let line = match &lines {
                Some(l) => l.find(path.as_deref(), &message),
                None => 0,
            };
            let message = match &path {
                Some(p) if p.contains('.') => {
                    format!("{}: {message}", p.rsplit('.').next().unwrap_or(p.as_str()))
                }
                _ => message,
            };
            out.push(json!({"line": line, "message": message}));
        }
        if let Some(l) = &lines {
            for (i, key) in &l.twice {
                out.push(json!({"line": i, "message": format!("{key}: already set in this block")}));
            }
        }
        for (i, line) in text.split('\n').enumerate() {
            if line.contains(DOTS) {
                out.push(json!({"line": i + 1, "message": "a hidden value can't move to another key"}));
            }
        }
        if !here {
            let now = by_hand(text);
            let before = by_hand(old);
            let mut keys: BTreeSet<String> = BTreeSet::new();
            for (key, _, _) in counter_over(&now, &before).keys() {
                keys.insert(key.clone());
            }
            for (key, _, _) in counter_over(&before, &now).keys() {
                keys.insert(key.clone());
            }
            for key in keys {
                let line = match &lines {
                    Some(l) => l.find(None, &key),
                    None => 0,
                };
                out.push(json!({
                    "line": line,
                    "by_hand": key,
                    "message": format!("{key} can only be changed on the server's machine"),
                }));
            }
        }
        out.sort_by_key(|problem| problem["line"].as_u64().unwrap_or(0));
        out
    }

    /// `check` in `serve/config_text.py`: the problems of an edited text.
    pub fn check(&self, text: &Value, local: bool, here: bool) -> Result<Value, EditError> {
        self.editable(local)?;
        let (old, revision) = self.disk()?;
        let (_, values) = hide(&old);
        let unhid = unhide(&Self::to_text(text)?, &values);
        Ok(json!({"revision": revision, "problems": self.problems(&unhid, &old, here)}))
    }

    /// `merge` in `serve/config_text.py`: an edit made from `base`, put on the file as it is now
    /// (`base` in the answer), or the lines both changed (`rows`) until `picks`, "mine" or "file"
    /// for each in order, say which stay. `wait`: the edit can't be read as JSON yet. With
    /// `change`, one of Salty's (target, changes, remove), on the file as that would make it.
    pub fn merge(
        &self,
        base: &Value,
        text: &Value,
        picks: &Value,
        local: bool,
        change: Option<(Value, Value, bool)>,
    ) -> Result<Value, EditError> {
        self.editable(local)?;
        let base = Self::to_text(base)?;
        let mine = Self::to_text(text)?;
        let (old, revision) = self.disk()?;
        let disk = Self::shown(&old, true);
        if !reads(&mine) {
            return Ok(json!({"revision": revision, "wait": true}));
        }
        let mut theirs = disk.clone();
        if let Some((target, changes, remove)) = change {
            let got = self.preview(&target, &changes, remove, local)?;
            if got["revision"] != json!(revision) {
                return Err(EditError::Value("the config file is changing: try again".to_string()));
            }
            theirs = got["text"].as_str().expect("a preview has text").to_string();
        }
        let pick_list: Vec<bool> = match picks {
            Value::Array(items) => items.iter().map(|p| p.as_str() == Some("mine")).collect(),
            _ => Vec::new(),
        };
        let parts = merge(&base, &mine, &theirs);
        let (out, view) = settled(&parts, &pick_list);
        // The lines fit and the file does not: one version or the other.
        let (out, view) = if view.is_none() && !reads(&out) {
            let questions = parts.iter().filter(|p| p.marker() == "?").count();
            let left: Vec<bool> = if questions < pick_list.len() {
                pick_list[questions..].to_vec()
            } else {
                Vec::new()
            };
            let whole = vec![Part::Both(
                theirs.split('\n').map(str::to_string).collect(),
                mine.split('\n').map(str::to_string).collect(),
            )];
            settled(&whole, &left)
        } else {
            (out, view)
        };
        let mut result = json!({"revision": revision});
        match view {
            Some(view) => {
                result["rows"] = json!(view);
            }
            None => {
                result["base"] = json!(disk);
                result["text"] = json!(out);
            }
        }
        Ok(result)
    }

    /// `preview` in `serve/config_text.py`: the file's text with a change Salty proposes.
    pub fn preview(
        &self,
        target: &Value,
        changes: &Value,
        remove: bool,
        local: bool,
    ) -> Result<Value, EditError> {
        if self.editor.path.is_none() {
            return Err(EditError::Value("the server was started without a config file".to_string()));
        }
        let changes_opt = if changes.is_null() { None } else { Some(changes) };
        let (new, proposal) = {
            let _lock = self.editor.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.editor.edit(target, changes_opt, remove, local)?
        };
        Ok(json!({
            "revision": format!("{}.{}", proposal["revision"].as_str().unwrap_or_default(), boot()),
            "text": Self::shown(&new.replace("\r\n", "\n"), local),
        }))
    }

    /// `save` in `serve/config_text.py`: write an edited text over the file `revision` names;
    /// Conflict when it is another one by now, ValueError for a text with problems. `here`: the
    /// browser is on this machine.
    pub fn save(&self, text: &Value, revision: &str, here: bool) -> Result<Value, EditError> {
        let text = Self::to_text(text)?;
        let _lock = self.editor.lock.lock().unwrap_or_else(|e| e.into_inner());
        let path = match self.editor.path.as_ref() {
            None => {
                return Err(EditError::Value(
                    "the server was started without a config file".to_string(),
                ))
            }
            Some(p) => p.clone(),
        };
        let (raw, now) = self.editor.read()?;
        if revision != format!("{now}.{}", boot()) {
            return Err(EditError::Conflict("the config file changed on disk".to_string()));
        }
        let old = raw.replace("\r\n", "\n");
        let (_, values) = hide(&old);
        let new = unhide(&text, &values);
        let found = self.problems(&new, &old, here);
        if let Some(first) = found.first() {
            let line = first["line"].as_u64().unwrap_or(0);
            let prefix = if line != 0 { format!("line {line}: ") } else { String::new() };
            return Err(EditError::Value(format!(
                "{prefix}{}",
                first["message"].as_str().unwrap_or_default()
            )));
        }
        let payload = if raw.contains("\r\n") {
            new.replace('\n', "\r\n")
        } else {
            new
        };
        self.editor.write(&payload, &now)?;
        Ok(json!({
            "status": "saved",
            "file": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "backup": self.editor.backup().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The test's config text, `test_config_text.py`'s `TEXT`.
    const TEXT: &str = r#"{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  // "api-key": "s3cret",
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"#;

    #[test]
    fn secrets_are_dots_and_come_back() {
        // test_config_text.py::test_secrets_are_dots_and_come_back, the pure hide/unhide loop.
        for text in [
            r#"{"key": ["a", "b"], "token": 12, "turn-token": 5}"#,
            r#"{"password": "a\"b", "secret": "x"}"#,
        ] {
            let (hidden, values) = hide(text);
            assert_eq!(unhide(&hidden, &values), text, "the dots come back under their key");
            assert_eq!(values.len(), 2, "both secret values are collected");
            assert!(hidden.contains(DOTS), "the secret shows as dots");
            assert!(
                !hidden.replace('}', "]").contains("12]"),
                "the number 12 is not left visible beside a closer"
            );
        }
    }

    #[test]
    fn dots_under_another_key_stay_dots() {
        // unhide restores only under a key that hides its value; elsewhere the dots stay.
        let text = r#"{"api-key": "s3cret"}"#;
        let (hidden, values) = hide(text);
        assert_eq!(values, vec!["\"s3cret\"".to_string()]);
        assert_eq!(unhide(&hidden, &values), text);
        let moved = hidden.replace("\"api-key\"", "\"alias\"");
        assert_eq!(unhide(&moved, &values), moved, "under a non-secret key the dots stay");
    }

    #[test]
    fn dots_are_stable_and_say_nothing() {
        assert_eq!(dots("s3cret"), dots("s3cret"), "the same value gets the same dots");
        assert_ne!(dots("s3cret"), dots("n3w"), "a different value gets different dots");
        assert!(dots("s3cret").starts_with(DOTS));
        assert_eq!(dots("s3cret").chars().count(), DOTS.chars().count() + 6);
    }

    #[test]
    fn hides_is_the_secret_name_test() {
        assert!(hides("api-key"));
        assert!(hides("apiKey"));
        assert!(hides("token"));
        assert!(hides("password"));
        assert!(hides("secret"));
        assert!(!hides("turn-token"), "the engine's token flags are token ids");
        assert!(!hides("port"));
        assert!(!hides("alias"));
    }

    #[test]
    fn a_browser_that_may_not_save_gets_no_comments() {
        // test_config_text.py::test_a_browser_that_may_not_save_gets_no_comments, the bare() half.
        let bare_text = bare(TEXT);
        assert!(!bare_text.contains("//"), "the comments are gone");
        let parsed: Value = serde_json::from_str(&bare_text).expect("the comment-free text is valid JSON");
        assert_eq!(parsed["version"], json!(2));
        assert_eq!(parsed["server"]["port"], json!(8080));
        assert_eq!(parsed["engine"]["kv"], json!("fp8"));
        assert!(parsed["models"].is_array());
    }

    #[test]
    fn commas_fixes_missing_and_extra_commas() {
        assert_eq!(commas("{\"a\": 1\n\"b\": 2}"), "{\"a\": 1,\n\"b\": 2}");
        assert_eq!(commas("{\"abc\": 1}"), "{\"abc\": 1}");
        assert_eq!(commas("{\"a\": \"\"}"), "{\"a\": \"\"}");
        assert_eq!(commas("{\"a\": 1,}"), "{\"a\": 1}");
        assert_eq!(commas("{\"a\": [1,2], \"b\": 3}"), "{\"a\": [1,2], \"b\": 3}");
        assert_eq!(commas("{\"a\": 1,\n \"b\": 2,\n}"), "{\"a\": 1,\n \"b\": 2\n}");
        assert_eq!(commas("{\"ab\": 1\n\"cd\": 2}"), "{\"ab\": 1,\n\"cd\": 2}");
        assert_eq!(commas("[1 2]"), "[1, 2]");
    }

    #[test]
    fn commas_keeps_character_positions_across_multibyte_comments() {
        // without_comments blanks a multi-byte comment code point with one space: character
        // positions survive, so the fixes still land on the right characters.
        let text = "{\n  \"a\": 1 // 你\n}\n";
        assert_eq!(commas(text), "{\n  \"a\": 1 // 你\n}\n");
        let text = "{\n  \"a\": 1\n  \"b\": 2 // 你\n}\n";
        assert_eq!(commas(text), "{\n  \"a\": 1,\n  \"b\": 2 // 你\n}\n");
    }

    #[test]
    fn reads_recognises_a_json_object() {
        assert!(reads(TEXT));
        assert!(!reads("{"));
        assert!(!reads("[1]"), "a list is not an object");
        assert!(!reads("123"), "a number is not an object");
    }
}

#[cfg(test)]
mod text_tests {
    //! The `ConfigText` tests: `test_config_text.py`'s `Text` class, case for case.

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{json, Map, Value};

    use super::*;

    /// The test's config text, `test_config_text.py`'s `TEXT`.
    const TEXT: &str = r#"{
  "version": 2, // two
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  // "api-key": "s3cret",
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"#;

    struct Fixture {
        dir: PathBuf,
        path: PathBuf,
    }

    fn fixture(name: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("basalt-config-text-{name}-{}-{nanos}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("basalt_config.json");
        std::fs::write(&path, TEXT).unwrap();
        Fixture { dir, path }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// `setUp`: a config file holding `TEXT` and a `ConfigText` over it with a mock engine.
    fn setup() -> (Fixture, ConfigText) {
        let fx = fixture("text");
        let path = fx.path.to_string_lossy().into_owned();
        let editor = ConfigEditor::new(
            Some(&path),
            vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()],
            None,
        );
        let tab = ConfigText::new(editor);
        (fx, tab)
    }

    /// `self.read(local, revision)`.
    fn read(tab: &ConfigText, local: bool, revision: Option<&str>) -> Value {
        tab.read(revision, local).unwrap()
    }

    /// `self.problems(old, new, here)`: the problems of `TEXT` with `old` replaced by `new`.
    fn problems_of(tab: &ConfigText, old: &str, new: &str, here: bool) -> Vec<(u64, String)> {
        assert!(TEXT.contains(old), "{old} is not in the test's config text");
        let text = TEXT.replace(old, new);
        let got = tab.check(&json!(text), true, here).unwrap();
        got["problems"]
            .as_array()
            .expect("the check answers its problems")
            .iter()
            .map(|p| (p["line"].as_u64().unwrap(), p["message"].as_str().unwrap().to_string()))
            .collect()
    }

    /// `self.merged(mine, disk, *picks)`: what becomes of an edit of `TEXT` when the file changed
    /// to `disk`.
    fn merged(
        fx: &Fixture,
        tab: &ConfigText,
        mine: &dyn Fn(&str) -> String,
        disk: &dyn Fn(&str) -> String,
        picks: &[&str],
    ) -> Value {
        std::fs::write(&fx.path, TEXT).unwrap();
        let base = read(tab, true, None)["text"].as_str().unwrap().to_string();
        std::fs::write(&fx.path, disk(TEXT)).unwrap();
        let picks_json: Vec<Value> = picks.iter().map(|p| json!(p)).collect();
        let got = tab
            .merge(&json!(base), &json!(mine(&base)), &json!(picks_json), true, None)
            .unwrap();
        assert_eq!(got["revision"], read(tab, true, None)["revision"]);
        got
    }

    /// Python's `str.title()`: each word's first letter upper case, the rest lower.
    fn py_title(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut start = true;
        for c in text.chars() {
            if c.is_alphabetic() {
                if start {
                    out.extend(c.to_uppercase());
                } else {
                    out.extend(c.to_lowercase());
                }
                start = false;
            } else {
                out.push(c);
                start = true;
            }
        }
        out
    }

    #[test]
    fn problems_by_line() {
        // test_config_text.py::test_problems_by_line.
        let (_fx, tab) = setup();
        assert_eq!(problems_of(&tab, "8080", "8081", true), Vec::<(u64, String)>::new());
        assert_eq!(
            problems_of(&tab, "\"port\"", "\"prot\"", true),
            vec![(3, "prot: not a setting; did you mean port?".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "\"alias\": \"a\"", "\"gpu-mod\": \"peer\"", true),
            vec![(9, "gpu-mod: not a setting; did you mean gpu-mode?".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "2, //", "2 //", true),
            vec![(2, "a comma is missing after this".to_string())]
        );
        assert_eq!(
            problems_of(&tab, "\"fp8\"", "\"fp8", true),
            vec![(5, "this text has no closing quote".to_string())]
        );
        assert_eq!(problems_of(&tab, "8080", "\"x\"", true)[0].0, 3);
        let lines: Vec<u64> = problems_of(&tab, "\"kv\": \"fp8\"", "\"port\": 1,\n\"nonsense-key\": 1", true)
            .into_iter()
            .map(|(line, _)| line)
            .collect();
        assert_eq!(lines, vec![5, 6]);
        assert_eq!(
            problems_of(&tab, "\"kv\": \"fp8\"", "\"kv\": \"fp8\",\n\"kv\": \"int8\"", true),
            vec![(6, "kv: already set in this block".to_string())]
        );
    }

    #[test]
    fn a_missing_model_file() {
        // test_config_text.py::test_a_missing_model_file.
        let (fx, mut tab) = setup();
        let path = fx.path.to_string_lossy().into_owned();
        tab.editor.cli = vec![
            "--engine-bin".to_string(),
            "/no/basalt".to_string(),
            "--config".to_string(),
            path,
        ];
        tab.editor.engine_bin = None;
        let missing = fx.path.parent().unwrap().join("m.basalt");
        assert_eq!(
            problems_of(&tab, "8080", "8081", true),
            vec![(9, format!("model: file not found: {}", missing.display()))]
        );
    }

    #[test]
    fn secrets_are_dots_and_come_back() {
        // test_config_text.py::test_secrets_are_dots_and_come_back.
        let (fx, tab) = setup();
        let got = read(&tab, true, None);
        assert!(!got.to_string().contains("s3cret"), "the secret is not in the page's field");
        let text = got["text"].as_str().unwrap().to_string();
        assert!(text.contains(DOTS), "the secret shows as dots");
        let saved = tab
            .save(&json!(text.replace("8080", "8081")), got["revision"].as_str().unwrap(), true)
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8081"),
            "the saved text carries the real secret"
        );
        // under another key the dots stay dots, and the text is refused
        let dots = text.split("\"api-key\": ").nth(1).unwrap().split(',').next().unwrap().to_string();
        let moved = text.replace("\"alias\": \"a\"", &format!("\"alias\": {dots}"));
        let checked = tab.check(&json!(moved), true, true).unwrap();
        assert_eq!(
            checked["problems"],
            json!([{"line": 9, "message": "a hidden value can't move to another key"}])
        );
        for text in [
            r#"{"key": ["a", "b"], "token": 12, "turn-token": 5}"#,
            r#"{"password": "a\"b", "secret": "x"}"#,
        ] {
            let (hidden, values) = hide(text);
            assert_eq!(unhide(&hidden, &values), text, "the dots come back under their key");
            assert_eq!(values.len(), 2, "both secret values are collected");
            assert!(
                !hidden.replace('}', "]").contains("12]"),
                "the number 12 is not left visible beside a closer"
            );
        }
        // a value that changed on disk is the new one, not what the dots stood for
        let got = merged(&fx, &tab, &|t| t.replace("8080", "8082"), &|t| t.replace("s3cret", "n3w"), &[]);
        let saved = tab
            .save(&got["text"], got["revision"].as_str().unwrap(), true)
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8082").replace("s3cret", "n3w")
        );
    }

    #[test]
    fn a_browser_that_may_not_save_gets_no_comments() {
        // test_config_text.py::test_a_browser_that_may_not_save_gets_no_comments.
        let (_fx, tab) = setup();
        let got = read(&tab, false, None);
        assert_eq!(got["why"], json!("remote"));
        assert!(!got["text"].as_str().unwrap().contains("//"), "no comments for a remote browser");
        let expected: Value = serde_json::from_str(&bare(TEXT)).unwrap();
        let seen: Value = serde_json::from_str(got["text"].as_str().unwrap()).unwrap();
        assert_eq!(seen, expected);
        assert!(tab.check(&json!(TEXT), false, false).is_err(), "a remote browser cannot check");
        assert!(
            tab.merge(&json!(TEXT), &json!(TEXT), &json!([]), false, None).is_err(),
            "a remote browser cannot merge"
        );
    }

    #[test]
    fn a_change_of_saltys() {
        // test_config_text.py::test_a_change_of_saltys.
        let (_fx, tab) = setup();
        let got = tab
            .preview(&json!("engine"), &json!({"kv": "int8", "max-context": 4096}), false, true)
            .unwrap();
        let (_, values) = hide(TEXT);
        assert_eq!(
            unhide(got["text"].as_str().unwrap(), &values),
            TEXT.replace("\"fp8\"", "\"int8\",\n    \"max-context\": 4096")
        );
        assert_eq!(got["revision"], read(&tab, true, None)["revision"]);
    }

    #[test]
    fn an_edit_and_salty_on_the_lines_beside_it() {
        // test_config_text.py::test_an_edit_and_salty_on_the_lines_beside_it.
        let (fx, tab) = setup();
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("fp8", "nvfp4"),
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"max-context\": 4096"),
            &[],
        );
        assert!(
            got["text"].as_str().unwrap().contains("    \"kv\": \"nvfp4\",\n    \"max-context\": 4096\n  },"),
            "{}",
            got["text"]
        );
        assert_eq!(got["base"], read(&tab, true, None)["text"]);
        // both add at one place
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"spec\": 4"),
            &|t| t.replace("\"fp8\"", "\"fp8\",\n    \"max-context\": 4096"),
            &[],
        );
        assert!(
            got["text"].as_str().unwrap().contains("    \"kv\": \"fp8\",\n    \"max-context\": 4096,\n    \"spec\": 4\n  },"),
            "{}",
            got["text"]
        );
        // a file that says what the edit says leaves nothing to save
        let got = merged(&fx, &tab, &|t| t.replace("8080", "1"), &|t| t.replace("8080", "1"), &[]);
        assert_eq!(got["text"], got["base"]);
    }

    #[test]
    fn saltys_change_on_an_unsaved_edit() {
        // test_config_text.py::test_saltys_change_on_an_unsaved_edit.
        let (fx, tab) = setup();
        let base = read(&tab, true, None)["text"].as_str().unwrap().to_string();
        let change = (json!("engine"), json!({"kv": "int8", "max-context": 4096}), false);
        let got = tab
            .merge(&json!(base), &json!(base.replace("8080", "1")), &json!([]), true, Some(change.clone()))
            .unwrap();
        let text = got["text"].as_str().unwrap().to_string();
        assert!(text.contains("\"port\": 1"), "{text}");
        assert!(
            text.contains("    \"kv\": \"int8\",\n    \"max-context\": 4096\n  },"),
            "{text}"
        );
        assert_eq!(got["base"], json!(base), "the base is the file as it was");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), TEXT, "nothing is written");
        // both changed the kv line
        let both = base.replace("fp8", "nvfp4");
        let asked = tab
            .merge(&json!(base), &json!(both), &json!([]), true, Some(change.clone()))
            .unwrap();
        let rows: Vec<Value> = asked["rows"].as_array().unwrap().clone();
        assert!(rows.contains(&json!(["?", "0"])), "{rows:?}");
        let picked = tab
            .merge(&json!(base), &json!(both), &json!(["mine"]), true, Some(change.clone()))
            .unwrap();
        assert!(
            picked["text"].as_str().unwrap().contains("\"kv\": \"nvfp4\",\n    \"max-context\": 4096"),
            "{}",
            picked["text"]
        );
        // the file changed too: all three
        std::fs::write(&fx.path, TEXT.replace("two", "zwei")).unwrap();
        let got = tab
            .merge(
                &json!(base),
                &json!(base.replace("8080", "1")),
                &json!([]),
                true,
                Some((json!("engine"), json!({"kv": "int8", "max-context": 4096}), false)),
            )
            .unwrap();
        let text = got["text"].as_str().unwrap().to_string();
        for x in ["zwei", "\"port\": 1", "int8"] {
            assert!(text.contains(x), "{x} is in the merged text: {text}");
        }
    }

    #[test]
    fn the_same_line_changed_twice() {
        // test_config_text.py::test_the_same_line_changed_twice.
        let (fx, tab) = setup();
        let mine = |t: &str| t.replace("fp8", "nvfp4").replace("8080", "1");
        let disk = |t: &str| t.replace("fp8", "int8");
        let got = merged(&fx, &tab, &mine, &disk, &[]);
        let rows: Vec<Value> = got["rows"].as_array().unwrap().clone();
        let at = rows
            .iter()
            .position(|r| *r == json!(["?", "0"]))
            .expect("an open place is asked about");
        assert_eq!(
            &rows[at - 2..at],
            &[
                json!(["-", "    \"kv\": \"int8\""]),
                json!(["+", "    \"kv\": \"nvfp4\""])
            ][..]
        );
        assert!(
            rows.contains(&json!([" ", "  \"server\": { \"port\": 1 },"])),
            "{rows:?}"
        );
        for (pick, kv) in [("mine", "nvfp4"), ("file", "int8")] {
            let got = merged(&fx, &tab, &mine, &disk, &[pick]);
            let text = got["text"].as_str().unwrap();
            assert!(text.contains(&format!("\"kv\": \"{kv}\"")), "{text}");
            assert!(text.contains("\"port\": 1"), "{text}");
        }
    }

    #[test]
    fn an_edit_inside_what_went_is_asked_about() {
        // test_config_text.py::test_an_edit_inside_what_went_is_asked_about.
        let (fx, tab) = setup();
        let two = TEXT.replace(
            "\"a\" }",
            "\"a\" },\n    {\n      \"model\": \"n.basalt\",\n      \"spec\": 3\n    }",
        );
        std::fs::write(&fx.path, &two).unwrap();
        let base = read(&tab, true, None)["text"].as_str().unwrap().to_string();
        std::fs::write(&fx.path, TEXT).unwrap();
        let got = tab
            .merge(
                &json!(base),
                &json!(base.replace("\"spec\": 3", "\"spec\": 4")),
                &json!([]),
                true,
                None,
            )
            .unwrap();
        let rows: Vec<Value> = got["rows"].as_array().unwrap().clone();
        assert_eq!(
            rows.iter().filter(|r| r[0] == json!("?")).count(),
            1,
            "{rows:?}"
        );
    }

    #[test]
    fn an_edit_that_cannot_be_read_waits() {
        // test_config_text.py::test_an_edit_that_cannot_be_read_waits.
        let (fx, tab) = setup();
        let got = merged(
            &fx,
            &tab,
            &|t| t.replace("2, //", "2 //"),
            &|t| t.replace("fp8", "int8"),
            &[],
        );
        assert_eq!(got["wait"], json!(true));
    }

    /// CPython's `random.Random`, the MT19937 behind `test_random_edits_keep_both_sides`: the same
    /// seed, the same draws, in the same order, so the test's sequence is the test's sequence.
    struct PyRandom {
        mt: [u32; 624],
        index: usize,
    }

    impl PyRandom {
        /// `random.Random(seed)`: init_genrand(19650218), then init_by_array over the seed's
        /// 32-bit words. Seeds under 2^32 use a single word.
        fn new(seed: u32) -> Self {
            const N: usize = 624;
            let mut mt = [0u32; N];
            mt[0] = 19650218;
            for i in 1..N {
                mt[i] = 1812433253u32
                    .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                    .wrapping_add(i as u32);
            }
            let key = [seed];
            let keyused = key.len();
            let (mut i, mut j) = (1usize, 0usize);
            for _ in 0..N.max(keyused) {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1664525)))
                    .wrapping_add(key[j])
                    .wrapping_add(j as u32);
                i += 1;
                j += 1;
                if i == N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
                if j == keyused {
                    j = 0;
                }
            }
            for _ in 0..N - 1 {
                mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1566083941)))
                    .wrapping_sub(i as u32);
                i += 1;
                if i == N {
                    mt[0] = mt[N - 1];
                    i = 1;
                }
            }
            mt[0] = 0x8000_0000;
            Self { mt, index: N }
        }

        /// `genrand_uint32`: twist when the block is spent, then temper.
        fn gen(&mut self) -> u32 {
            if self.index >= 624 {
                for i in 0..624 {
                    let y = (self.mt[i] & 0x8000_0000) | (self.mt[(i + 1) % 624] & 0x7fff_ffff);
                    self.mt[i] = self.mt[(i + 397) % 624]
                        ^ (y >> 1)
                        ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
                }
                self.index = 0;
            }
            let mut y = self.mt[self.index];
            self.index += 1;
            y ^= y >> 11;
            y ^= (y << 7) & 0x9d2c_5680;
            y ^= (y << 15) & 0xefc6_0000;
            y ^= y >> 18;
            y
        }

        /// `random()`: 53 bits from two draws.
        fn random(&mut self) -> f64 {
            let a = (self.gen() >> 5) as f64;
            let b = (self.gen() >> 6) as f64;
            (a * 67108864.0 + b) / 9007199254740992.0
        }

        /// `randrange(n)`: getrandbits(n.bit_length()) until it is below n.
        fn randrange_below(&mut self, n: u32) -> u32 {
            let bits = 32 - n.leading_zeros();
            loop {
                let v = self.gen() >> (32 - bits);
                if v < n {
                    return v;
                }
            }
        }
    }

    #[test]
    fn random_edits_keep_both_sides() {
        // test_config_text.py::test_random_edits_keep_both_sides: edits of different keys both
        // stand after the merge, and the text reads.
        let keys: Vec<String> = (0..12).map(|i| format!("k{i}")).collect();
        let mut rnd = PyRandom::new(3);
        for it in 0..200 {
            let mut cfg: Map<String, Value> = Map::new();
            for k in &keys {
                cfg.insert(k.clone(), json!(rnd.randrange_below(9) as i64));
            }
            let base = serde_json::to_string_pretty(&Value::Object(cfg.clone())).unwrap();
            let mut sides: Vec<(Vec<String>, Value)> = Vec::new();
            for own in [
                keys.iter().step_by(2).cloned().collect::<Vec<_>>(),
                keys.iter().skip(1).step_by(2).cloned().collect::<Vec<_>>(),
            ] {
                let mut new: Map<String, Value> = Map::new();
                for (k, v) in &cfg {
                    if !own.contains(k) || rnd.random() > 0.2 {
                        new.insert(k.clone(), v.clone());
                    }
                }
                for k in &own {
                    if new.contains_key(k) && rnd.random() < 0.4 {
                        new.insert(k.clone(), json!(99));
                    }
                }
                sides.push((own, Value::Object(new)));
            }
            let parts = merge(
                &base,
                &serde_json::to_string_pretty(&sides[0].1).unwrap(),
                &serde_json::to_string_pretty(&sides[1].1).unwrap(),
            );
            if parts.iter().any(|p| p.marker() == "?") {
                continue;
            }
            let joined: Vec<String> = parts.iter().flat_map(|p| p.lines().to_vec()).collect();
            let got: Value = serde_json::from_str(&commas(&joined.join("\n"))).unwrap();
            for (own, new) in &sides {
                let got_keys: Vec<Value> = own
                    .iter()
                    .map(|k| got.get(k).cloned().unwrap_or(Value::Null))
                    .collect();
                let new_keys: Vec<Value> = own
                    .iter()
                    .map(|k| new.get(k).cloned().unwrap_or(Value::Null))
                    .collect();
                assert_eq!(
                    got_keys, new_keys,
                    "iteration {it}: the edits of {own:?} stand after the merge\nBASE:\n{base}\nMINE:\n{}\nDISK:\n{}\nGOT:\n{}\nPARTS:\n{:?}",
                    serde_json::to_string_pretty(&sides[0].1).unwrap(),
                    serde_json::to_string_pretty(&sides[1].1).unwrap(),
                    serde_json::to_string_pretty(&got).unwrap(),
                    parts,
                );
            }
        }
    }

    #[test]
    fn save() {
        // test_config_text.py::test_save.
        let (fx, tab) = setup();
        let first = read(&tab, true, None)["revision"].as_str().unwrap().to_string();
        let new = TEXT.replace("fp8", "int8");
        let refused = tab.save(&json!(TEXT.replace("\"port\"", "\"prot\"")), &first, true);
        assert!(matches!(refused, Err(EditError::Value(_))), "{refused:?}");
        assert!(!read(&tab, true, Some(&first))["restart"].as_bool().unwrap());
        let done = tab.save(&json!(new), &first, true).unwrap();
        assert_eq!(done["status"], json!("saved"));
        assert_eq!(done["file"], json!("basalt_config.json"));
        assert_eq!(done["backup"], json!("basalt_config.prev.json"));
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), new);
        assert_eq!(
            std::fs::read_to_string(fx.path.parent().unwrap().join(done["backup"].as_str().unwrap())).unwrap(),
            TEXT,
            "the file the save replaced is the backup"
        );
        let conflict = tab.save(&json!(TEXT), &first, true);
        assert!(matches!(conflict, Err(EditError::Conflict(_))), "{conflict:?}");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), new);
        assert!(read(&tab, true, Some(&first))["restart"].as_bool().unwrap());
        std::fs::write(&fx.path, format!("// new\n{TEXT}")).unwrap();
        assert!(
            !read(&tab, true, None)["restart"].as_bool().unwrap(),
            "a comment needs no restart"
        );
    }

    #[test]
    fn a_restart_is_pending_while_the_file_sets_other_things() {
        // test_config_text.py::test_a_restart_is_pending_while_the_file_sets_other_things.
        let (fx, mut tab) = setup();
        let reads = Arc::new(AtomicUsize::new(0));
        let path = fx.path.to_string_lossy().into_owned();
        let counter = reads.clone();
        tab.settings = Arc::new(move || {
            counter.fetch_add(1, Ordering::SeqCst);
            read_config(&path, None).ok()
        });
        let mut answers = Vec::new();
        for _ in 0..5 {
            answers.push(tab.pending());
        }
        assert_eq!(answers, vec![false; 5]);
        assert_eq!(reads.load(Ordering::SeqCst), 1, "read once for one state of the file");
        for (text, want) in [
            (TEXT.replace("8080", "80801"), true),
            (format!("// a comment\n{TEXT}"), false),
            (format!("{TEXT}x"), true),
            (TEXT.to_string(), false),
        ] {
            std::fs::write(&fx.path, &text).unwrap();
            assert_eq!((tab.pending(), tab.pending()), (want, want));
        }
        assert_eq!(reads.load(Ordering::SeqCst), 5);
        std::fs::remove_file(&fx.path).unwrap();
        assert!(tab.pending(), "a file gone is other things than it set");
        let mut no_file = ConfigText::new(ConfigEditor::new(None, vec![], None));
        assert!(!no_file.pending());
    }

    #[test]
    fn windows_line_ends_stay() {
        // test_config_text.py::test_windows_line_ends_stay.
        let (fx, tab) = setup();
        std::fs::write(&fx.path, TEXT.replace("\n", "\r\n")).unwrap();
        let got = read(&tab, true, None);
        assert!(!got["text"].as_str().unwrap().contains('\r'));
        let saved = tab
            .save(
                &json!(got["text"].as_str().unwrap().replace("8080", "8081")),
                got["revision"].as_str().unwrap(),
                true,
            )
            .unwrap();
        assert_eq!(saved["status"], json!("saved"));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            TEXT.replace("8080", "8081").replace("\n", "\r\n")
        );
    }

    #[test]
    fn what_only_the_servers_machine_changes() {
        // test_config_text.py::test_what_only_the_servers_machine_changes: every by_hand flag, in
        // every block and spelling, set, changed and taken out.
        let (_fx, tab) = setup();
        let places: [(&str, &str, &str); 3] = [
            ("server", "\"port\": 8080", "\"port\": 8080, "),
            ("engine", "\"kv\": \"fp8\"", "\"kv\": \"fp8\", "),
            ("entry", "\"alias\": \"a\"", "\"alias\": \"a\", "),
        ];
        for expected in [
            "host",
            "allowed-host",
            "cors-origin",
            "image-dir",
            "vision-exe",
            "engine-bin",
            "totals-file",
            "trace-dir",
            "dump-final-r",
        ] {
            assert!(BY_HAND.contains(expected), "{expected} is no longer by hand");
        }
        let mut by_hand_keys: Vec<&String> = BY_HAND.iter().collect();
        by_hand_keys.sort();
        for key in by_hand_keys {
            for (block, old, new) in places {
                let line = match block {
                    "server" => 3,
                    "engine" => 5,
                    "entry" => 9,
                    _ => unreachable!(),
                };
                for name in [key.clone(), format!("--{}", py_title(key).replace('-', "_"))] {
                    let one = TEXT.replace(old, &format!("{new}\"{name}\": \"x\""));
                    let two = TEXT.replace(old, &format!("{new}\"{name}\": \"y\""));
                    let refused = json!({
                        "line": line,
                        "by_hand": key,
                        "message": format!("{key} can only be changed on the server's machine"),
                    });
                    for (before, after) in [(TEXT, one.as_str()), (one.as_str(), two.as_str())] {
                        let found = tab.problems(after, before, false);
                        assert!(found.contains(&refused), "{refused} is among {found:?}");
                        let found = tab.problems(after, before, true);
                        assert!(!found.contains(&refused), "{refused} is not among {found:?} here");
                    }
                    let found = tab.problems(TEXT, &one, false);
                    assert!(
                        found.iter().any(|p| p["by_hand"] == json!(key.as_str())),
                        "{key} is named by hand in {found:?}"
                    );
                    let found = tab.problems(&one, &one.replace("two", "2"), false);
                    assert!(
                        !found.iter().any(|p| p["by_hand"] == json!(key.as_str())),
                        "{key} is not named by hand in {found:?}"
                    );
                }
            }
        }
        // a save from a browser that is not here refuses the by-hand setting
        let got = read(&tab, true, None);
        let refused = tab.save(
            &json!(got["text"].as_str().unwrap().replace("8080", "8080, \"host\": \"0.0.0.0\"")),
            got["revision"].as_str().unwrap(),
            false,
        );
        let why = match refused {
            Err(EditError::Value(why)) => why,
            other => panic!("{other:?} refuses the by-hand setting"),
        };
        assert!(why.contains("only be changed"), "{why}");
        assert_eq!(problems_of(&tab, "8080", "8081", false), Vec::<(u64, String)>::new());
    }

    #[test]
    fn no_file_and_read_only() {
        // test_config_text.py::test_no_file_and_read_only. The test's
        // mock.patch.object(ConfigEditor, "writable") becomes a chmod: the tests run
        // unprivileged, so access(2) honours the mode.
        let no_file = ConfigText::new(ConfigEditor::new(None, vec![], None));
        assert_eq!(no_file.read(None, true).unwrap(), json!({"why": "no-file"}));
        let (fx, tab) = setup();
        std::fs::set_permissions(&fx.path, std::os::unix::fs::PermissionsExt::from_mode(0o444)).unwrap();
        assert_eq!(read(&tab, true, None)["why"], json!("read-only"));
        std::fs::set_permissions(&fx.path, std::os::unix::fs::PermissionsExt::from_mode(0o644)).unwrap();
    }
}
