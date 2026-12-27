//! Tool calls in model output: the call tags, tool_choice, parameter decoding and parse_tool_call.
//!
//! Faithful Rust port of `serve/tool_calls.py`. The call format is a `<tool_call>` block
//! wrapping a `<function=NAME>…</function>` block whose body holds one
//! `<parameter=NAME>VALUE</parameter>` per parameter. Values are decoded per their JSON
//! schema: kept as raw text when the grammar lets the model write them as strings, else
//! JSON-decoded.
//!
//! Everything here is pure logic (no I/O), so it is unit-testable without the engine.
//! Python's `-1` / `-2` "parameter close not yet" sentinels are kept as named constants
//! and every tag is a named constant — no magic literals.
#![allow(dead_code)] // staged module: wired into the OpenAI handler / output parser as tool-call support lands.

use serde_json::{Map, Value};
use std::collections::HashMap;
use std::collections::HashSet;

// ─── Output-parser types ─────────────────────────────────────────────────────

/// A parsed tool call: function name, typed arguments, and a generated call id.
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
const CALL_ID_HEX_LEN: usize = 24;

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
const MALFORMED_PREVIEW_LEN: usize = 80;

// ─── Helper: whitespace stripping that mirrors Python's str.lstrip ───────────

/// Strip leading characters contained in `chars` (Python's `str.lstrip(chars)`).
fn lstrip_chars<'a>(text: &'a str, chars: &str) -> &'a str {
    let end = text
        .char_indices()
        .take_while(|(_, c)| chars.contains(*c))
        .last()
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    &text[end..]
}

/// Python's `str.startswith` semantics for a possibly-empty prefix (empty prefix matches).
fn starts_with(prefix: &str, text: &str) -> bool {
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
fn full_close_end(text: &str, at: usize, close: &str) -> Option<usize> {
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

fn closes_again(rest: &str, final_: bool, close: &str, opener: &str) -> ClosesAgain {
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

fn quoted_open_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)").unwrap()
    })
}

/// Count the `<function=NAME>` opens that the raw tool grammar would treat as literal text
/// (a quoted mention) rather than a real call.
fn count_quoted_open(text: &str) -> usize {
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

/// A client's `tool_choice` resolved to a kind and (for a named choice) the tool name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceKind {
    Auto,
    None,
    Required,
    Named,
}

fn kind_of_str(s: &str) -> ToolChoiceKind {
    match s {
        "auto" => ToolChoiceKind::Auto,
        "none" => ToolChoiceKind::None,
        "required" => ToolChoiceKind::Required,
        _ => unreachable!("only auto/none/required reach kind_of_str"),
    }
}

fn unsupported_tool_choice(value: &Value) -> String {
    let dumped = serde_json::to_string(value).unwrap_or_else(|_| value.to_string());
    let truncated: String = dumped.chars().take(120).collect();
    format!(
        "tool_choice: unsupported value {}; use auto, none, required (Anthropic: any) or a named tool",
        truncated
    )
}

/// Parse a `tool_choice` in any API's shape into (kind, name).
///
/// OpenAI: `"auto"` / `"none"` / `"required"`, `{"type":"function","function":{"name":N}}`,
/// or the flat `{"type":"function","name":N}` (Responses). Anthropic: `{"type":"auto"|"any"|"none"}`
/// and `{"type":"tool","name":N}`. An unknown value is an error.
pub fn tool_choice_of(value: &Value) -> Result<(ToolChoiceKind, Option<String>), String> {
    match value {
        Value::Null => Ok((ToolChoiceKind::Auto, None)),
        Value::String(s) => match s.as_str() {
            "auto" | "none" | "required" => Ok((kind_of_str(s), None)),
            _ => Err(unsupported_tool_choice(value)),
        },
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(|t| t.as_str());
            match kind {
                Some("auto") | Some("none") => Ok((kind_of_str(kind.unwrap()), None)),
                Some("any") | Some("required") => Ok((ToolChoiceKind::Required, None)),
                Some("function") | Some("tool") | Some("custom") => {
                    let fn_name =
                        obj.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str());
                    let flat_name = obj.get("name").and_then(|n| n.as_str());
                    // Python's `fn_name or flat_name`: the first truthy (non-empty) value wins.
                    let name = match fn_name {
                        Some(n) if !n.is_empty() => Some(n),
                        _ => flat_name,
                    };
                    match name {
                        Some(n) if !n.is_empty() => {
                            let space = obj.get("namespace").and_then(|n| n.as_str());
                            let full = match space {
                                Some(sp) if !sp.is_empty() => format!("{}.{}", sp, n),
                                _ => n.to_string(),
                            };
                            Ok((ToolChoiceKind::Named, Some(full)))
                        }
                        _ => Err("tool_choice: a named choice needs the tool's name".to_string()),
                    }
                }
                _ => Err(unsupported_tool_choice(value)),
            }
        }
        _ => Err(unsupported_tool_choice(value)),
    }
}

/// `tool_choice` -> (the tools to offer, the text that opens the forced call, or None).
///
/// `"none"` offers no tools. There is no grammar: the server writes the opening itself, so
/// the model can only continue with a call. `"required"` / Anthropic `"any"`: any tool (the
/// only one is named). A named tool: that one. A forced choice with no tools, or naming a
/// tool the request lacks, is an error.
pub fn forced_call(
    tool_choice: &Value,
    tools: Option<&Vec<Value>>,
    opening: Option<&dyn Fn(&str) -> String>,
) -> Result<(Option<Vec<Value>>, Option<String>), String> {
    let (kind, mut name) = tool_choice_of(tool_choice)?;
    if kind == ToolChoiceKind::None {
        return Ok((None, None));
    }
    if kind == ToolChoiceKind::Auto {
        return Ok((tools.cloned(), None));
    }

    let names: Vec<Option<String>> = tools
        .map(|ts| {
            ts.iter()
                .map(|t| t.get("name").and_then(|n| n.as_str()).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    if kind == ToolChoiceKind::Required {
        if names.is_empty() {
            return Err("tool_choice: required needs at least one tool in the request".to_string());
        }
        if names.len() == 1 {
            name = names[0].clone();
        }
    } else {
        // Named: the request must carry that tool.
        let wanted = name.clone().unwrap_or_default();
        if !names.contains(&Some(wanted)) {
            return Err(format!("tool_choice: the request has no tool named {:?}", name));
        }
    }

    let opening_text = match opening {
        Some(f) => Some(f(name.as_deref().unwrap_or(""))),
        None => {
            let n = name.as_deref().unwrap_or("");
            Some(format!(
                "{}{}",
                CALL_START,
                if n.is_empty() {
                    "\n".to_string()
                } else {
                    format!("\n<function={}>{}\n", n, "")
                }
            ))
        }
    };
    Ok((tools.cloned(), opening_text))
}
// ─── Schema helpers ──────────────────────────────────────────────────────────

/// Maximum `$ref` hops followed when dereferencing a schema.
const DEREF_MAX_HOPS: usize = 32;
/// Maximum recursion depth when collecting object leaf types.
const OBJECT_TYPES_MAX_DEPTH: usize = 16;
/// Maximum recursion depth when flattening union variants.
const UNION_VARIANTS_MAX_DEPTH: usize = 8;

/// The leaf-type set that marks a string-or-object mixed union.
fn string_object_leaf_types() -> HashSet<String> {
    ["string", "object"].iter().map(|s| s.to_string()).collect()
}

/// Whether a schema is one of a finite set of string choices writable as raw tool text
/// (matches schema_tool_params.cpp's finite string choices).
fn is_string_choice_union(schema: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    let forms: Vec<&String> = obj.keys().filter(|k| *k == "oneOf" || *k == "anyOf").collect();
    if forms.len() != 1 {
        return false;
    }
    // Only oneOf/anyOf/title/description keys are allowed at the top level.
    for key in obj.keys() {
        if !matches!(key.as_str(), "oneOf" | "anyOf" | "title" | "description") {
            return false;
        }
    }
    let form = forms[0].as_str();
    let Some(branches) = obj.get(form).and_then(|v| v.as_array()) else {
        return false;
    };
    if branches.is_empty() {
        return false;
    }
    let mut seen: HashSet<String> = HashSet::new();
    for branch in branches {
        let Some(b) = branch.as_object() else {
            return false;
        };
        for key in b.keys() {
            if !matches!(key.as_str(), "type" | "enum" | "const" | "title" | "description") {
                return false;
            }
        }
        let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("string");
        if btype != "string" {
            return false;
        }
        let has_enum = b.get("enum").is_some();
        let has_const = b.get("const").is_some();
        if has_enum == has_const {
            return false; // exactly one of enum/const
        }
        let values: Vec<&Value> = if has_enum {
            match b.get("enum").and_then(|v| v.as_array()) {
                Some(v) if !v.is_empty() => v.iter().collect(),
                _ => return false,
            }
        } else {
            vec![b.get("const").unwrap()]
        };
        for value in values {
            let Some(s) = value.as_str() else {
                return false;
            };
            if s.is_empty() || s.chars().any(|c| (c as u32) < 32 || c == '\u{7f}' || c == '<') {
                return false;
            }
            if form == "oneOf" && !seen.insert(s.to_string()) {
                return false; // duplicate value across oneOf branches
            }
        }
    }
    true
}

/// A oneOf/anyOf union whose branches carry only type/title/description and include
/// "string"; returns (text, null) like the type list it spells.
fn is_bare_type_union(schema: &Value) -> (bool, bool) {
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    let forms: Vec<&String> = obj.keys().filter(|k| *k == "oneOf" || *k == "anyOf").collect();
    if forms.len() != 1 {
        return (false, false);
    }
    for key in ["type", "enum", "const", "properties", "items", "allOf"] {
        if obj.get(key).is_some() {
            return (false, false);
        }
    }
    let Some(branches) = obj.get(forms[0].as_str()).and_then(|v| v.as_array()) else {
        return (false, false);
    };
    if branches.is_empty() {
        return (false, false);
    }
    let mut text = false;
    let mut null = false;
    for branch in branches {
        let Some(b) = branch.as_object() else {
            return (false, false);
        };
        for key in b.keys() {
            if !matches!(key.as_str(), "type" | "title" | "description") {
                return (false, false);
            }
        }
        let types: Vec<&str> = match b.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(arr)) if !arr.is_empty() => {
                let mut out = Vec::with_capacity(arr.len());
                for x in arr {
                    match x.as_str() {
                        Some(s) => out.push(s),
                        None => return (false, false),
                    }
                }
                out
            }
            _ => return (false, false),
        };
        text |= types.contains(&"string");
        null |= types.contains(&"null");
    }
    if text {
        (true, null)
    } else {
        (false, false)
    }
}

/// (text, null) for a parameter schema: whether the grammar lets the model write it as raw
/// text, and whether null is one of its types.
pub fn text_kinds(schema: Option<&Value>) -> (bool, bool) {
    let Some(schema) = schema else {
        return (false, false);
    };
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    if let Some(enum_val) = obj.get("enum").and_then(|e| e.as_array()) {
        if !enum_val.is_empty() {
            let all_str = enum_val.iter().all(Value::is_string);
            return (all_str, false);
        }
    }
    let type_val = obj.get("type");
    if let Some(t) = type_val.and_then(|t| t.as_str()) {
        return (t == "string", t == "null");
    }
    if let Some(arr) = type_val.and_then(|t| t.as_array()) {
        let has_string = arr.iter().any(|v| v.as_str() == Some("string"));
        let has_null = arr.iter().any(|v| v.as_str() == Some("null"));
        return (has_string, has_null);
    }
    let has_structural = ["enum", "const", "properties", "items"]
        .iter()
        .any(|k| obj.get(*k).is_some());
    if type_val.is_some() || has_structural {
        return (false, false);
    }
    if is_string_choice_union(schema) {
        return (true, false);
    }
    let (bare_text, bare_null) = is_bare_type_union(schema);
    if bare_text {
        return (true, bare_null);
    }
    // A single anyOf/oneOf/allOf union of plain string/null branches.
    let unions: Vec<&Value> = ["anyOf", "oneOf", "allOf"]
        .iter()
        .filter_map(|k| obj.get(*k))
        .filter(|v| v.is_array())
        .collect();
    if unions.len() != 1 {
        return (false, false);
    }
    let branches = unions[0].as_array().unwrap();
    if branches.is_empty() || (obj.get("allOf").is_some() && branches.len() != 1) {
        return (false, false);
    }
    let mut text = false;
    let mut null = false;
    for branch in branches {
        let bt = branch.as_object().and_then(|b| b.get("type"));
        let types: Vec<&str> = match bt {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str()).collect(),
            _ => vec![],
        };
        if types.is_empty() || types.iter().any(|t| *t != "string" && *t != "null") {
            return (false, false);
        }
        if let Some(b) = branch.as_object() {
            for key in ["enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"] {
                if b.get(key).is_some() {
                    return (false, false);
                }
            }
        }
        text |= types.contains(&"string");
        null |= types.contains(&"null");
    }
    (text, null)
}

/// Whether a parameter value begins a JSON object (`{` followed by `"` or `}`, whitespace aside).
fn starts_json_object(value: &str) -> bool {
    let s = value.trim_start_matches([' ', '\t', '\r', '\n']);
    if !s.starts_with('{') {
        return false;
    }
    let rest = s[1..].trim_start_matches([' ', '\t', '\r', '\n']);
    rest.starts_with('"') || rest.starts_with('}')
}

/// Text may contain a repeated parameter tag; a JSON object may not.
pub fn may_reopen(schema: Option<&Value>, value: &str) -> bool {
    let text = text_kinds(schema).0;
    schema.is_none()
        || text
        || (is_string_object_union(schema.unwrap()) && !starts_json_object(value))
}

/// Follow local `$ref` links ("#/a/b") to the schema they name; None if one does not resolve.
fn deref<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a Value> {
    let mut current: &'a Value = schema;
    for _ in 0..DEREF_MAX_HOPS {
        let Some(ref_str) = current.get("$ref").and_then(|r| r.as_str()) else {
            return Some(current);
        };
        if !ref_str.starts_with("#/") {
            return None;
        }
        let mut cur: &'a Value = root;
        for part in ref_str[2..].split('/') {
            let part = part.replace("~1", "/").replace("~0", "~");
            let next: Option<&Value> = if let Some(map) = cur.as_object() {
                map.get(&part)
            } else if let Some(arr) = cur.as_array() {
                let idx: usize = part.parse().ok()?;
                arr.get(idx)
            } else {
                return None;
            };
            cur = next?;
        }
        current = cur;
    }
    Some(current)
}

/// Resolve refs in a string-or-object union and collect its leaf types; empty for an
/// ambiguous branch. Returns the resolved schema and the set of leaf type names.
fn object_text_types<'a>(
    root: &'a Value,
    schema: &'a Value,
    depth: usize,
) -> (Option<&'a Value>, HashSet<String>) {
    let schema = match deref(root, schema) {
        Some(s) => s,
        None => return (None, HashSet::new()),
    };
    if depth > OBJECT_TYPES_MAX_DEPTH {
        return (Some(schema), HashSet::new());
    }
    let t = schema.get("type").and_then(|t| t.as_str());
    if t == Some("object") {
        return (Some(schema), ["object"].into_iter().map(String::from).collect());
    }
    let structural = ["enum", "const", "anyOf", "oneOf", "allOf", "properties", "items"];
    if t == Some("string") && !structural.iter().any(|k| schema.get(*k).is_some()) {
        return (Some(schema), ["string"].into_iter().map(String::from).collect());
    }
    if let Some(arr) = schema.get("type").and_then(|t| t.as_array()) {
        let has_string = arr.iter().any(|v| v.as_str() == Some("string"));
        let all_str_or_obj =
            arr.iter().all(|v| matches!(v.as_str(), Some("string") | Some("object")));
        let no_structural = !["enum", "const", "anyOf", "oneOf", "allOf"]
            .iter()
            .any(|k| schema.get(*k).is_some());
        if has_string && all_str_or_obj && no_structural {
            let types: HashSet<String> =
                arr.iter().filter_map(|v| v.as_str()).map(String::from).collect();
            return (Some(schema), types);
        }
    }
    if schema.get("type").is_some()
        || ["enum", "const", "properties", "items"].iter().any(|k| schema.get(*k).is_some())
    {
        return (Some(schema), HashSet::new());
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        let branches = match schema.get(key).and_then(|v| v.as_array()) {
            Some(b) if !b.is_empty() && !(key == "allOf" && b.len() != 1) => b,
            _ => continue,
        };
        let mut found: Vec<(Option<&Value>, HashSet<String>)> =
            Vec::with_capacity(branches.len());
        for branch in branches {
            found.push(object_text_types(root, branch, depth + 1));
        }
        if found.iter().all(|(_, types)| !types.is_empty()) {
            // Rebuild the schema with this union key replaced by the resolved branches. The
            // rebuild is only hit for mixed string-or-object unions (rare), so the one leak
            // per such schema is bounded and small.
            let mut resolved = schema.clone();
            if let Some(map) = resolved.as_object_mut() {
                let new_branches: Vec<Value> = found
                    .iter()
                    .map(|(b, _)| b.cloned().unwrap_or(Value::Null))
                    .collect();
                map.insert(key.to_string(), Value::Array(new_branches));
            }
            let all_types: HashSet<String> =
                found.iter().flat_map(|(_, types)| types.iter().cloned()).collect();
            return (Some(Box::leak(Box::new(resolved))), all_types);
        }
        return (Some(schema), HashSet::new());
    }
    (Some(schema), HashSet::new())
}

/// Whether a schema is a string-or-object union that is NOT writable as raw text.
fn is_string_object_union(schema: &Value) -> bool {
    let null_root = Value::Null;
    let (_, types) = object_text_types(&null_root, schema, 0);
    types == string_object_leaf_types() && !text_kinds(Some(schema)).0
}

/// Resolve nested refs for mixed-parameter decoding, retaining the union's structure.
fn resolve_mixed_parameter<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    let (mixed, types) = object_text_types(root, schema, 0);
    if types == string_object_leaf_types() && !text_kinds(mixed).0 {
        return mixed.unwrap_or(schema);
    }
    schema
}

/// The object variants of a oneOf/anyOf union, nested unions flattened.
fn union_variants<'a>(root: &'a Value, schema: &'a Value, out: &mut Vec<&'a Value>, depth: usize) {
    let schema = match deref(root, schema) {
        Some(s) if s.is_object() => s,
        _ => return,
    };
    if depth > UNION_VARIANTS_MAX_DEPTH {
        return;
    }
    let unions: Vec<&Value> = ["oneOf", "anyOf"]
        .iter()
        .filter_map(|k| schema.get(*k))
        .filter(|v| v.is_array())
        .collect();
    for alts in &unions {
        if let Some(alts) = alts.as_array() {
            for alt in alts {
                union_variants(root, alt, out, depth + 1);
            }
        }
    }
    if unions.is_empty() && schema.get("properties").is_some_and(|p| p.is_object()) {
        out.push(schema);
    }
}

/// Merge one variant's property value into the merged map, following Python's merge rules:
/// first write, equal skip, string-enum union, anyOf append, else wrap in anyOf.
fn merge_property(merged: &mut Map<String, Value>, name: &str, value: Value) {
    let Some(cur) = merged.get(name) else {
        merged.insert(name.to_string(), value);
        return;
    };
    if cur == &value {
        return;
    }
    let cur_enum = cur.get("enum").and_then(|e| e.as_array());
    let val_enum = value.get("enum").and_then(|e| e.as_array());
    if let (Some(ce), Some(ve)) = (cur_enum, val_enum) {
        if ce.iter().all(Value::is_string) && ve.iter().all(Value::is_string) {
            let mut united = ce.clone();
            for e in ve {
                if !united.contains(e) {
                    united.push(e.clone());
                }
            }
            let mut new_entry = cur.clone();
            if let Some(map) = new_entry.as_object_mut() {
                map.insert("enum".to_string(), Value::Array(united));
            }
            merged.insert(name.to_string(), new_entry);
            return;
        }
    }
    // A lone {"anyOf": [...]} entry grows by appending; anything else wraps both in anyOf.
    let cur_is_anyof = cur
        .as_object()
        .map(|m| m.len() == 1 && m.contains_key("anyOf"))
        .unwrap_or(false);
    if cur_is_anyof {
        if let Some(cur_alts) = cur.get("anyOf").and_then(|a| a.as_array()) {
            let mut alts = cur_alts.clone();
            if !alts.contains(&value) {
                alts.push(value.clone());
            }
            merged.insert(
                name.to_string(),
                Value::Object([("anyOf".to_string(), Value::Array(alts))].into_iter().collect()),
            );
            return;
        }
    }
    merged.insert(
        name.to_string(),
        Value::Object(
            [("anyOf".to_string(), Value::Array(vec![cur.clone(), value.clone()]))]
                .into_iter()
                .collect(),
        ),
    );
}

/// A tool's parameter schemas by name. Parameters sent as a union take the properties of
/// every variant, string enums united, as the tool-call grammar does.
pub fn tool_properties(tool: Option<&Value>) -> Map<String, Value> {
    let Some(tool) = tool else {
        return Map::new();
    };
    let params = match tool.get("parameters") {
        Some(p) if p.is_object() && !p.as_object().unwrap().is_empty() => p,
        _ => return Map::new(),
    };
    // A non-empty "properties" object is resolved directly.
    if let Some(props) = params.get("properties") {
        if let Some(props_map) = props.as_object() {
            if !props_map.is_empty() {
                return props_map
                    .iter()
                    .map(|(k, v)| (k.clone(), resolve_mixed_parameter(params, v).clone()))
                    .collect();
            }
        } else {
            // Present but not an object.
            return Map::new();
        }
    }
    // Otherwise merge the object variants of any oneOf/anyOf.
    let mut variants: Vec<&Value> = Vec::new();
    for key in ["oneOf", "anyOf"] {
        if let Some(alts) = params.get(key).and_then(|v| v.as_array()) {
            for alt in alts {
                union_variants(params, alt, &mut variants, 0);
            }
        }
    }
    let mut merged: Map<String, Value> = Map::new();
    for variant in &variants {
        if let Some(var_props) = variant.get("properties").and_then(|p| p.as_object()) {
            for (name, prop) in var_props {
                let value =
                    deref(params, prop).cloned().unwrap_or_else(|| Value::Object(Map::new()));
                merge_property(&mut merged, name, value);
            }
        }
    }
    merged
        .iter()
        .map(|(k, v)| (k.clone(), resolve_mixed_parameter(params, v).clone()))
        .collect()
}

// ─── parse_tool_call / decode_param ──────────────────────────────────────────

/// `<function=NAME>…</function>` -> ToolCall. Values are JSON-decoded when the schema says
/// non-string (without a schema: when they parse as JSON objects, arrays, numbers or booleans).
pub fn parse_tool_call(body: &str, schema: Option<&Value>) -> Result<ToolCall, String> {
    let body = body.trim();
    if !body.starts_with(FUNC_START) || !body.contains('>') {
        let preview: String = body.chars().take(MALFORMED_PREVIEW_LEN).collect();
        return Err(format!("malformed tool call: {}", preview));
    }
    let name_end = body.find('>').unwrap();
    let name = body[FUNC_START.len()..name_end].to_string();
    let mut rest = &body[name_end + 1..];
    let props = tool_properties(schema);

    let mut args: Map<String, Value> = Map::new();
    while let Some(param_at) = rest.find(PARAM_START) {
        rest = &rest[param_at + PARAM_START.len()..];
        let gt = rest.find('>').ok_or_else(|| "malformed tool call".to_string())?;
        let pname = &rest[..gt];
        rest = &rest[gt + 1..];
        let prop = props.get(pname);
        let keep_reopen = may_reopen(prop, rest);
        // The body stops before its </tool_call>: put it back, so a quoted whole close inside
        // a value is told from the real one. A repeated <parameter=X> ends the first one
        // instead of merging them into a string (#523).
        let probe = format!("{}\n{}", rest, CALL_END);
        let end_raw = param_end(&probe, true, if keep_reopen { Some(pname.trim()) } else { None });
        let end = if end_raw < rest.len() as i64 { end_raw } else { CLOSE_NONE };
        let value: &str = if end >= 0 { &rest[..end as usize] } else { rest };
        rest = if end >= 0 {
            let consumed = end as usize + PARAM_END.len();
            if consumed <= rest.len() {
                &rest[consumed..]
            } else {
                ""
            }
        } else {
            ""
        };
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let decoded = decode_param(value, props.get(pname));
        args.insert(pname.to_string(), decoded);
    }
    Ok(ToolCall::new(name, args))
}

/// A parameter's raw text as its declared value: kept as text when the schema allows a
/// string (`null` is None only where null is a type), else JSON-decoded when it parses
/// (text when it does not).
pub fn decode_param(value: &str, schema: Option<&Value>) -> Value {
    let (text, null) = text_kinds(schema);
    if text {
        if null && value.trim() == "null" {
            return Value::Null;
        }
        return Value::String(value.to_string());
    }
    match serde_json::from_str::<Value>(value) {
        Ok(decoded) => {
            if let Some(s) = schema {
                if is_string_object_union(s) && !decoded.is_object() && !decoded.is_string() {
                    return Value::String(value.to_string());
                }
            }
            decoded
        }
        Err(_) => Value::String(value.to_string()),
    }
}

// ─── hold_back / hold_prefixes ───────────────────────────────────────────────

/// Proper non-empty prefixes of `tags`, grouped by their last character and ordered
/// longest first. Used by the streaming output parser.
pub fn hold_prefixes(tags: &[&str]) -> HashMap<char, Vec<String>> {
    let mut buckets: HashMap<char, HashSet<String>> = HashMap::new();
    for tag in tags {
        let chars: Vec<char> = tag.chars().collect();
        for n in 1..chars.len() {
            let prefix: String = chars[..n].iter().collect();
            if let Some(last) = prefix.chars().last() {
                buckets.entry(last).or_default().insert(prefix);
            }
        }
    }
    buckets
        .into_iter()
        .map(|(ch, set)| {
            let mut prefixes: Vec<String> = set.into_iter().collect();
            prefixes.sort_by_key(|p| std::cmp::Reverse(p.chars().count()));
            (ch, prefixes)
        })
        .collect()
}

/// Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a
/// streaming parser holds back until it knows whether a tag follows. The held suffix is
/// always ASCII (a prefix of an ASCII tag), so the result is a safe byte offset.
pub fn hold_back(text: &str, tags: &[&str]) -> usize {
    let text_bytes = text.as_bytes();
    let mut best = 0;
    for tag in tags {
        let tag_bytes = tag.as_bytes();
        let max_prefix = tag_bytes.len().saturating_sub(1);
        for n in (1..=max_prefix).rev() {
            if text_bytes.len() >= n && &text_bytes[text_bytes.len() - n..] == &tag_bytes[..n] {
                if n > best {
                    best = n;
                }
                break; // longest proper prefix of this tag that matches
            }
        }
    }
    best
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn call_id_has_python_shape() {
        let id = generate_call_id();
        assert!(id.starts_with("call_"));
        assert_eq!(id.len(), CALL_ID_HEX_LEN + "call_".len());
    }

    #[test]
    fn full_close_end_finds_the_trailing_call_close() {
        let text = "x</parameter>\n</function>\n</tool_call>tail";
        let at = text.find(PARAM_END).unwrap();
        let end = full_close_end(text, at, CALL_END).unwrap();
        assert!(end > at && end <= text.len());
    }

    #[test]
    fn full_close_end_returns_none_without_the_call_close() {
        let text = "x</parameter>\n</function> and more";
        let at = text.find(PARAM_END).unwrap();
        assert!(full_close_end(text, at, CALL_END).is_none());
    }

    #[test]
    fn closes_again_yes_when_another_whole_close_precedes() {
        let rest = "</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=x>\n<parameter=a>b</parameter>\n</function>\n</tool_call>";
        assert_eq!(closes_again(rest, false, CALL_END, CALL_START), ClosesAgain::Yes);
    }

    #[test]
    fn closes_again_tri_state_on_empty() {
        assert_eq!(closes_again("", true, CALL_END, CALL_START), ClosesAgain::No);
        assert_eq!(closes_again("", false, CALL_END, CALL_START), ClosesAgain::Undecided);
    }

    #[test]
    fn param_end_finds_a_plain_structural_close() {
        // With the full close present but no trailing output, a non-final scan stays pending;
        // final=True resolves it to the </parameter> position.
        let text = "value</parameter>\n</function>\n</tool_call>";
        assert_eq!(param_end(text, false, None), CLOSE_PENDING);
        assert_eq!(param_end(text, true, None), 5);
    }

    #[test]
    fn param_end_pending_until_the_call_close_arrives() {
        let text = "value</parameter>\n</function>";
        assert_eq!(param_end(text, false, None), CLOSE_PENDING);
        assert_eq!(param_end(text, true, None), 5);
    }

    #[test]
    fn param_end_none_when_no_close_at_all() {
        assert_eq!(param_end("just text", false, None), CLOSE_NONE);
    }

    #[test]
    fn call_end_non_call_format_ends_at_first_call_close() {
        let text = "some prose </tool_call> rest";
        assert_eq!(call_end(text, false), Some(text.find(CALL_END).unwrap()));
    }

    #[test]
    fn call_end_full_call_body() {
        let body = "<function=get_weather>\n<parameter=city>Boston</parameter>\n</function>\n</tool_call>";
        // A final scan resolves the call body to its </tool_call>.
        let end = call_end(body, true).unwrap();
        assert_eq!(&body[end..], CALL_END);
    }

    #[test]
    fn tool_choice_string_shapes() {
        assert_eq!(tool_choice_of(&json!("auto")).unwrap(), (ToolChoiceKind::Auto, None));
        assert_eq!(tool_choice_of(&json!("none")).unwrap(), (ToolChoiceKind::None, None));
        assert_eq!(tool_choice_of(&json!("required")).unwrap(), (ToolChoiceKind::Required, None));
    }

    #[test]
    fn tool_choice_null_is_auto() {
        assert_eq!(tool_choice_of(&json!(null)).unwrap(), (ToolChoiceKind::Auto, None));
    }

    #[test]
    fn tool_choice_openai_named() {
        let choice = json!({"type": "function", "function": {"name": "get_weather"}});
        assert_eq!(tool_choice_of(&choice).unwrap(), (ToolChoiceKind::Named, Some("get_weather".to_string())));
    }

    #[test]
    fn tool_choice_anthropic_any_is_required() {
        assert_eq!(tool_choice_of(&json!({"type": "any"})).unwrap(), (ToolChoiceKind::Required, None));
    }

    #[test]
    fn tool_choice_anthropic_tool_named() {
        let choice = json!({"type": "tool", "name": "search"});
        assert_eq!(tool_choice_of(&choice).unwrap(), (ToolChoiceKind::Named, Some("search".to_string())));
    }

    #[test]
    fn tool_choice_unknown_is_an_error() {
        assert!(tool_choice_of(&json!("bogus")).is_err());
        assert!(tool_choice_of(&json!({"type": "weird"})).is_err());
    }

    #[test]
    fn forced_call_none_offers_no_tools() {
        let tools = vec![json!({"name": "a"})];
        let (offered, opening) = forced_call(&json!("none"), Some(&tools), None).unwrap();
        assert!(offered.is_none() && opening.is_none());
    }

    #[test]
    fn forced_call_auto_offers_tools_no_opening() {
        let tools = vec![json!({"name": "a"})];
        let (offered, opening) = forced_call(&json!("auto"), Some(&tools), None).unwrap();
        assert_eq!(offered, Some(tools));
        assert!(opening.is_none());
    }

    #[test]
    fn forced_call_required_names_the_only_tool() {
        let tools = vec![json!({"name": "solo"})];
        let (_, opening) = forced_call(&json!("required"), Some(&tools), None).unwrap();
        assert_eq!(opening, Some("<tool_call>\n<function=solo>\n".to_string()));
    }

    #[test]
    fn forced_call_required_needs_a_tool() {
        assert!(forced_call(&json!("required"), Some(&vec![]), None).is_err());
    }

    #[test]
    fn forced_call_named_must_exist_in_the_request() {
        let tools = vec![json!({"name": "a"})];
        assert!(forced_call(&json!({"type": "tool", "name": "missing"}), Some(&tools), None).is_err());
    }

    #[test]
    fn text_kinds_string_type() {
        assert_eq!(text_kinds(Some(&json!({"type": "string"}))), (true, false));
    }

    #[test]
    fn text_kinds_string_null_type_list() {
        assert_eq!(text_kinds(Some(&json!({"type": ["string", "null"]}))), (true, true));
    }

    #[test]
    fn text_kinds_number_type() {
        assert_eq!(text_kinds(Some(&json!({"type": "number"}))), (false, false));
    }

    #[test]
    fn text_kinds_all_string_enum() {
        assert_eq!(text_kinds(Some(&json!({"enum": ["a", "b"]}))), (true, false));
    }

    #[test]
    fn text_kinds_mixed_enum_is_not_text() {
        assert_eq!(text_kinds(Some(&json!({"enum": ["a", 1]}))), (false, false));
    }

    #[test]
    fn text_kinds_none_schema() {
        assert_eq!(text_kinds(None), (false, false));
    }

    #[test]
    fn decode_param_keeps_string_schema_text() {
        assert_eq!(decode_param("hello", Some(&json!({"type": "string"}))), json!("hello"));
    }

    #[test]
    fn decode_param_null_for_nullable_text() {
        assert_eq!(decode_param("null", Some(&json!({"type": ["string", "null"]}))), json!(null));
    }

    #[test]
    fn decode_param_json_decodes_non_string() {
        assert_eq!(decode_param("42", Some(&json!({"type": "number"}))), json!(42));
        assert_eq!(decode_param("{\"a\": 1}", Some(&json!({"type": "object"}))), json!({"a": 1}));
    }

    #[test]
    fn decode_param_unparseable_stays_text() {
        assert_eq!(decode_param("not json", Some(&json!({"type": "number"}))), json!("not json"));
    }

    #[test]
    fn parse_tool_call_single_string_param() {
        let body = "<function=get_weather>\n<parameter=city>\nBoston\n</parameter>\n</function>";
        let call = parse_tool_call(body, None).unwrap();
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments.get("city"), Some(&json!("Boston")));
    }

    #[test]
    fn parse_tool_call_typed_number_param() {
        let schema = json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}});
        let body = "<function=f>\n<parameter=n>\n42\n</parameter>\n</function>";
        let call = parse_tool_call(body, Some(&schema)).unwrap();
        assert_eq!(call.arguments.get("n"), Some(&json!(42)));
    }

    #[test]
    fn parse_tool_call_malformed_is_an_error() {
        assert!(parse_tool_call("no function tag", None).is_err());
    }

    #[test]
    fn hold_back_holds_a_partial_tag_suffix() {
        let tags = [THINK_END, CALL_END, FUNC_END];
        assert_eq!(hold_back("answer</tool_cal", &tags), 10);
        assert_eq!(hold_back("answer", &tags), 0);
        assert_eq!(hold_back("answer</tool_call>", &tags), 0);
    }

    #[test]
    fn hold_prefixes_groups_by_last_char_longest_first() {
        // "<aa>" has proper prefixes "<", "<a", "<aa"; the two ending in 'a' group together, longest first.
        let prefixes = hold_prefixes(&["<aa>"]);
        let a_bucket = prefixes.get(&'a').unwrap();
        assert_eq!(a_bucket, &vec!["<aa".to_string(), "<a".to_string()]);
    }
}
