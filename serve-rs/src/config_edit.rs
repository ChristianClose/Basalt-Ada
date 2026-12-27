//! The config file editor — a port of `serve/config_edit.py`: the text edit, what may be proposed,
//! and the file on disk.
//!
//! `edit_text`/`remove_block` make Salty's proposed changes on the config text on disk itself, so
//! comments, key order and formatting stay: a value is replaced between its recorded positions, a
//! new key is inserted the way the block around it is written, and a removed key takes its comma
//! with it. Positions come from `_Block`, which walks the comment-free text (the `without_comments`
//! blanking preserves every offset, so a position in the blanked text splices the original).
//!
//! Everything here works in **character** offsets, like Python's string indices (and like
//! `config_json::without_comments`, which is char-based); the few non-ASCII cases (a model path with
//! `ë`) are why.
//!
//! The proposal-validation half (`checked_changes`, `find_target`, the key tables) follows the text
//! scanner below; the `ConfigEditor` file half — the file on disk, backups and conflicts — is the
//! last section of this module.

use crate::config::config_name;
use crate::config::{entry_options, model_options};
use crate::config_json::without_comments;
use crate::difflib::get_close_matches;
use crate::flag_table;
use crate::qwen4::py_repr;
use regex::Regex;
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashSet};
use std::sync::LazyLock;
use toml::Value as Toml;

/// Which block a change targets: a named top-level block, `"new"` (add a model entry), or a model
/// entry's index. Mirrors Python's `target: str | int` plus the `NEW` sentinel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// A named top-level block: `"engine"` or `"server"`.
    Block(String),
    /// `"new"` — add a model entry.
    New,
    /// The index of a model entry.
    Index(usize),
}

// ---- the JSON value scanner (json.JSONDecoder().raw_decode's positions) ----

/// Whitespace `re.compile(r"\s*")` skips between JSON tokens (the ASCII set Python's `\s` matches).
fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0c}' | '\u{0b}')
}

/// The index of the first character at or after `i` that is not whitespace.
fn skip_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && is_space(chars[i]) {
        i += 1;
    }
    i
}

/// The JSON string starting at `chars[start] == '"'`: its decoded value and the index just past the
/// closing quote.
fn decode_string(chars: &[char], start: usize) -> (String, usize) {
    let mut i = start + 1;
    let mut out = String::new();
    while i < chars.len() {
        let c = chars[i];
        if c == '"' {
            return (out, i + 1);
        }
        if c == '\\' {
            i += 1;
            if i >= chars.len() {
                break;
            }
            match chars[i] {
                '"' => {
                    out.push('"');
                    i += 1;
                }
                '\\' => {
                    out.push('\\');
                    i += 1;
                }
                '/' => {
                    out.push('/');
                    i += 1;
                }
                'b' => {
                    out.push('\u{08}');
                    i += 1;
                }
                'f' => {
                    out.push('\u{0c}');
                    i += 1;
                }
                'n' => {
                    out.push('\n');
                    i += 1;
                }
                'r' => {
                    out.push('\r');
                    i += 1;
                }
                't' => {
                    out.push('\t');
                    i += 1;
                }
                'u' => {
                    i += 1;
                    if i + 4 <= chars.len() {
                        let hex: String = chars[i..i + 4].iter().collect();
                        let cp = u32::from_str_radix(&hex, 16).unwrap_or(0xFFFD);
                        i += 4;
                        let mut taken = cp;
                        if (0xD800..0xDC00).contains(&cp)
                            && i + 6 <= chars.len()
                            && chars[i] == '\\'
                            && chars[i + 1] == 'u'
                        {
                            let hex2: String = chars[i + 2..i + 6].iter().collect();
                            let lo = u32::from_str_radix(&hex2, 16).unwrap_or(0xFFFD);
                            if (0xDC00..0xE000).contains(&lo) {
                                i += 6;
                                taken = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                        }
                        out.push(char::from_u32(taken).unwrap_or('\u{FFFD}'));
                    }
                }
                other => {
                    out.push('\\');
                    out.push(other);
                    i += 1;
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    (out, i)
}

/// The index just past the number starting at `chars[i]`.
fn scan_number(chars: &[char], mut i: usize) -> usize {
    if i < chars.len() && chars[i] == '-' {
        i += 1;
    }
    if i < chars.len() && chars[i] == '0' {
        i += 1;
    } else {
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < chars.len() && chars[i] == '.' {
        i += 1;
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
    }
    if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
        i += 1;
        if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
            i += 1;
        }
        while i < chars.len() && chars[i].is_ascii_digit() {
            i += 1;
        }
    }
    i
}

/// The index just past the JSON value starting at `chars[i]` (`raw_decode`'s end position).
fn decode_value(chars: &[char], i: usize) -> usize {
    match chars[i] {
        '"' => decode_string(chars, i).1,
        '{' => scan_object(chars, i),
        '[' => scan_array(chars, i),
        't' | 'f' | 'n' => {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_alphabetic() {
                j += 1;
            }
            j
        }
        '-' | '0'..='9' => scan_number(chars, i),
        _ => i + 1,
    }
}

/// The index just past the object starting at `chars[i] == '{'`.
fn scan_object(chars: &[char], mut i: usize) -> usize {
    i += 1;
    i = skip_ws(chars, i);
    if i < chars.len() && chars[i] == '}' {
        return i + 1;
    }
    loop {
        i = skip_ws(chars, i);
        if i >= chars.len() {
            break;
        }
        if chars[i] == '"' {
            i = decode_string(chars, i).1;
        }
        i = skip_ws(chars, i);
        if i < chars.len() && chars[i] == ':' {
            i += 1;
        }
        i = skip_ws(chars, i);
        if i >= chars.len() {
            break;
        }
        i = decode_value(chars, i);
        i = skip_ws(chars, i);
        if i < chars.len() && chars[i] == ',' {
            i += 1;
        } else {
            break;
        }
    }
    i = skip_ws(chars, i);
    if i < chars.len() && chars[i] == '}' {
        i + 1
    } else {
        i
    }
}

/// The index just past the array starting at `chars[i] == '['`.
fn scan_array(chars: &[char], mut i: usize) -> usize {
    i += 1;
    i = skip_ws(chars, i);
    if i < chars.len() && chars[i] == ']' {
        return i + 1;
    }
    loop {
        i = skip_ws(chars, i);
        if i >= chars.len() {
            break;
        }
        i = decode_value(chars, i);
        i = skip_ws(chars, i);
        if i < chars.len() && chars[i] == ',' {
            i += 1;
        } else {
            break;
        }
    }
    i = skip_ws(chars, i);
    if i < chars.len() && chars[i] == ']' {
        i + 1
    } else {
        i
    }
}

// ---- _Block: the members of the JSON object or list that opens at `at` ----

/// One member of a block: its name (`None` for a list's members), where it starts, and where its
/// value starts and ends. Mirrors `_Block`'s `(name, i, start, stop)` tuples.
#[derive(Debug, Clone)]
pub(crate) struct Member {
    pub(crate) name: Option<String>,
    pub(crate) start: usize,
    pub(crate) value_start: usize,
    pub(crate) value_end: usize,
}

/// The members of the JSON object or list opening at `at`, as positions in `blank` (the text
/// without comments). A list's members have no name and start at their value.
#[derive(Debug, Clone)]
pub(crate) struct Block {
    pub(crate) open: usize,
    pub(crate) close: usize,
    pub(crate) members: Vec<Member>,
}

pub(crate) fn block_of(chars: &[char], at: usize) -> Block {
    let mut members = Vec::new();
    let keyed = chars[at] == '{';
    let mut i = skip_ws(chars, at + 1);
    loop {
        if i >= chars.len() {
            break;
        }
        let c = chars[i];
        if c == ']' || c == '}' {
            break;
        }
        let mut name = None;
        let member_start = i;
        let value_start;
        if keyed {
            let (n, end) = decode_string(chars, i);
            name = Some(n);
            // Over the colon: whitespace, then `:`, then whitespace, to the value.
            let after_key = skip_ws(chars, end);
            let after_colon = if after_key < chars.len() && chars[after_key] == ':' {
                after_key + 1
            } else {
                after_key
            };
            value_start = skip_ws(chars, after_colon);
        } else {
            value_start = i;
        }
        let value_end = decode_value(chars, value_start);
        members.push(Member {
            name,
            start: member_start,
            value_start,
            value_end,
        });
        i = skip_ws(chars, value_end);
        if i < chars.len() && chars[i] == ',' {
            i = skip_ws(chars, i + 1);
        }
    }
    Block {
        open: at,
        close: i,
        members,
    }
}

impl Block {
    /// The indices of the members whose name, run through `same`, equals `name`.
    fn find<F>(&self, name: &str, same: F) -> Vec<usize>
    where
        F: Fn(&str) -> String,
    {
        self.members
            .iter()
            .enumerate()
            .filter(|(_, m)| m.name.as_deref().map(|n| same(n) == name).unwrap_or(false))
            .map(|(i, _)| i)
            .collect()
    }
}

/// The `"models"` list block of the root (its last occurrence's value).
fn entries_block(blank: &[char], root: &Block) -> Block {
    let found = root.find("models", |s| s.to_string());
    let idx = *found.last().expect("the config has no \"models\" block");
    block_of(blank, root.members[idx].value_start)
}

// ---- serialisation helpers (_dump/_member/_object_text) ----

/// `json.dumps(value, ensure_ascii=False)`.
fn dump(value: &Value) -> String {
    serde_json::to_string(value).unwrap()
}

/// `f"{_dump(key)}: {_dump(value)}"`.
fn member(key: &str, value: &Value) -> String {
    format!("{}: {}", dump(&Value::String(key.to_string())), dump(value))
}

/// `"{ " + ", ".join(_member(k, v)) + " }"`.
fn object_text(entry: &[(String, Value)]) -> String {
    let parts: Vec<String> = entry.iter().map(|(k, v)| member(k, v)).collect();
    format!("{{ {} }}", parts.join(", "))
}

// ---- line helpers (_line_start/_indent) ----

/// The index just past the last newline before `at` (0 when there is none).
fn line_start(chars: &[char], at: usize) -> usize {
    chars[..at]
        .iter()
        .rposition(|c| *c == '\n')
        .map(|p| p + 1)
        .unwrap_or(0)
}

/// The run of spaces and tabs a line starts with.
fn indent_of(chars: &[char], at: usize) -> String {
    let mut s = String::new();
    let mut i = line_start(chars, at);
    while i < chars.len() && (chars[i] == ' ' || chars[i] == '\t') {
        s.push(chars[i]);
        i += 1;
    }
    s
}

/// The index of `ch` at or after `from` (`str.find(ch, from)`).
fn find_char_from(chars: &[char], ch: char, from: usize) -> Option<usize> {
    chars[from..].iter().position(|c| *c == ch).map(|p| from + p)
}

/// Whether the text holds a CRLF (`"\r\n" in text`).
fn has_crlf(text: &[char]) -> bool {
    text.windows(2).any(|w| w[0] == '\r' && w[1] == '\n')
}

/// Whether a run of characters is all whitespace (`s.strip()` coming up empty).
fn blank_run(chars: &[char]) -> bool {
    chars.iter().all(|c| c.is_whitespace())
}

// ---- the edits (_insert/_remove) ----

/// `text` with a new last member in `block`: on a line of its own when the last one has one, else
/// beside it. Mirrors `_insert`.
fn insert(text: &[char], blank: &[char], block: &Block, item: &str) -> Vec<char> {
    let crlf = has_crlf(text);
    let inside_open = block.open + 1;
    let inside_close = block.close;
    if block.members.is_empty() {
        let ind = indent_of(text, block.open);
        if text[inside_open..inside_close].contains(&'\n') {
            let mut out = text[..inside_open].to_vec();
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend("  ".chars());
            out.extend(item.chars());
            out.extend_from_slice(&text[inside_open..]);
            return out;
        }
        let open_char = text[block.open];
        if open_char == '[' && text.contains(&'\n') {
            let mut out = text[..inside_open].to_vec();
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend("  ".chars());
            out.extend(item.chars());
            if crlf {
                out.extend_from_slice(&['\r', '\n']);
            } else {
                out.push('\n');
            }
            out.extend(ind.chars());
            out.extend_from_slice(&text[block.close..]);
            return out;
        }
        let pad: &[char] = if open_char == '{' { &[' '] } else { &[] };
        let mut out = text[..inside_open].to_vec();
        out.extend_from_slice(pad);
        out.extend(item.chars());
        out.extend_from_slice(pad);
        out.extend_from_slice(&text[block.close..]);
        return out;
    }
    let last = block.members.last().unwrap();
    let at = last.start;
    let end = last.value_end;
    if !blank_run(&blank[line_start(blank, at)..at]) {
        let mut out = text[..end].to_vec();
        out.extend(", ".chars());
        out.extend(item.chars());
        out.extend_from_slice(&text[end..]);
        return out;
    }
    let eol = match find_char_from(blank, '\n', end) {
        None => end,
        Some(e) => {
            if !blank_run(&blank[end..e]) {
                end
            } else if e >= 1 && text[e - 1] == '\r' {
                e - 1
            } else {
                e
            }
        }
    };
    let ind = indent_of(text, at);
    let mut out = text[..end].to_vec();
    out.push(',');
    out.extend_from_slice(&text[end..eol]);
    if crlf {
        out.extend_from_slice(&['\r', '\n']);
    } else {
        out.push('\n');
    }
    out.extend(ind.chars());
    out.extend(item.chars());
    out.extend_from_slice(&text[eol..]);
    out
}

/// `text` without one member of `obj` and its comma; a line that held nothing else goes whole.
/// Mirrors `_remove`.
fn remove(text: &[char], blank: &[char], obj: &Block, i: usize) -> Vec<char> {
    let m = &obj.members[i];
    let at0 = m.start;
    let end = m.value_end;
    let last = i == obj.members.len() - 1;
    let stop = if last {
        end
    } else {
        find_char_from(blank, ',', end).expect("a member but no comma after it") + 1
    };
    let start = line_start(blank, at0);
    let eol = find_char_from(blank, '\n', stop);
    let (at, stop2) = {
        let before_empty = blank_run(&blank[start..at0]);
        let after_empty = match eol {
            Some(e) => blank_run(&blank[stop..e]),
            None => false,
        };
        if before_empty && eol.is_some() && after_empty {
            (start, eol.unwrap() + 1)
        } else if last {
            let n = text[..at0]
                .iter()
                .rev()
                .take_while(|c| **c == ' ' || **c == '\t')
                .count();
            (at0 - n, stop)
        } else {
            let n = text[stop..]
                .iter()
                .take_while(|c| **c == ' ' || **c == '\t')
                .count();
            (at0, stop + n)
        }
    };
    let mut out: Vec<char> = text[..at].to_vec();
    out.extend_from_slice(&text[stop2..]);
    if last && i > 0 {
        let comma = find_char_from(blank, ',', obj.members[i - 1].value_end)
            .expect("the previous member has no comma");
        out.remove(comma);
    }
    out
}

// ---- _root/_entries/_entry_like ----

/// The comment-free text and its root object block (`_root`).
fn root_of(text: &str) -> (Vec<char>, Block) {
    let blank: Vec<char> = without_comments(text).chars().collect();
    let at = find_char_from(&blank, '{', 0).expect("the config has no opening brace");
    let root = block_of(&blank, at);
    (blank, root)
}

/// A model entry's text in the shape of the one before it: a line for each key where that one has
/// them so (`_entry_like`).
fn entry_like(text: &[char], blank: &[char], entries: &Block, entry: &[(String, Value)]) -> String {
    let last = entries.members.last().map(|m| m.value_start).unwrap_or(0);
    let keys: Vec<Member> = if !entries.members.is_empty() {
        block_of(blank, last).members
    } else {
        Vec::new()
    };
    if keys.is_empty() || !blank[last..keys[0].start].contains(&'\n') {
        return object_text(entry);
    }
    let crlf = has_crlf(text);
    let nl: &str = if crlf { "\r\n" } else { "\n" };
    let indent0 = indent_of(text, keys[0].start);
    let indent = format!("{nl}{indent0}");
    let members: Vec<String> = entry.iter().map(|(k, v)| member(k, v)).collect();
    let joined = members.join(&format!(",{indent}"));
    let last_indent = indent_of(text, last);
    let mut out = String::from("{");
    out.push_str(&indent);
    out.push_str(&joined);
    out.push_str(nl);
    out.push_str(&last_indent);
    out.push('}');
    out
}

// ---- the public edits ----

/// The config's text with `changes` made in one block: `"engine"`, `"server"` or the index of a
/// model entry; [`Target::New`] adds an entry of them. Everything else keeps its bytes. Mirrors
/// `config_edit.edit_text`.
pub fn edit_text(text: &str, target: &Target, changes: &[(String, Value)]) -> String {
    let mut text = text.to_string();
    if *target == Target::New {
        let (blank, root) = root_of(&text);
        let entries = entries_block(&blank, &root);
        let text_chars: Vec<char> = text.chars().collect();
        let item = entry_like(&text_chars, &blank, &entries, changes);
        text = insert(&text_chars, &blank, &entries, &item).into_iter().collect();
        return text;
    }
    for (key, value) in changes {
        loop {
            let (blank, root) = root_of(&text);
            let text_chars: Vec<char> = text.chars().collect();
            let value_start = match target {
                Target::Index(i) => {
                    let entries = entries_block(&blank, &root);
                    entries.members[*i].value_start
                }
                Target::Block(name) => {
                    let found = root.find(name, |s| s.to_string());
                    match found.last() {
                        Some(&idx) => root.members[idx].value_start,
                        None => usize::MAX,
                    }
                }
                Target::New => unreachable!("handled above"),
            };
            if value_start == usize::MAX {
                // The block is not there: add it, holding the one key, unless the value removes it.
                if !value.is_null() {
                    let name = match target {
                        Target::Block(n) => n.clone(),
                        _ => unreachable!("a missing block is named"),
                    };
                    let item = format!(
                        "{}: {}",
                        dump(&Value::String(name.clone())),
                        object_text(&[(key.clone(), value.clone())])
                    );
                    text = insert(&text_chars, &blank, &root, &item).into_iter().collect();
                }
                break;
            }
            let block = block_of(&blank, value_start);
            let found = block.find(key, |s| config_name(s));
            if !found.is_empty() && (value.is_null() || found.len() > 1) {
                // Of a key set twice (or a removal) the first one goes, and the loop runs again.
                text = remove(&text_chars, &blank, &block, found[0]).into_iter().collect();
                continue;
            }
            if !found.is_empty() {
                let m = &block.members[found[0]];
                let head: String = text_chars[..m.value_start].iter().collect();
                let tail: String = text_chars[m.value_end..].iter().collect();
                text = format!("{head}{}{tail}", dump(value));
            } else if !value.is_null() {
                let item = member(key, value);
                text = insert(&text_chars, &blank, &block, &item).into_iter().collect();
            }
            break;
        }
    }
    text
}

/// The config's text without one model entry, or without its `"engine"` or `"server"` block.
/// Mirrors `config_edit.remove_block`.
pub fn remove_block(text: &str, target: &Target) -> String {
    let mut text = text.to_string();
    match target {
        Target::Index(i) => {
            let (blank, root) = root_of(&text);
            let entries = entries_block(&blank, &root);
            let text_chars: Vec<char> = text.chars().collect();
            text = remove(&text_chars, &blank, &entries, *i).into_iter().collect();
        }
        Target::Block(name) => loop {
            let (blank, root) = root_of(&text);
            let found = root.find(name, |s| s.to_string());
            if found.is_empty() {
                break;
            }
            let text_chars: Vec<char> = text.chars().collect();
            text = remove(&text_chars, &blank, &root, found[0]).into_iter().collect();
        },
        Target::New => {}
    }
    text
}


// ===========================================================================
// The proposal-validation half of `serve/config_edit.py`: what may be proposed,
// and where a refused key says to go instead.
// ===========================================================================

/// The blocks a proposal names (`config_edit.BLOCKS`); "new" adds a model entry (`Target::New`).
const BLOCKS: [&str; 2] = ["engine", "server"];
/// The keys of the server block, as the config reader takes them: the server flags whose scope is the
/// server itself (the default), `config_edit.SERVER_KEYS`.
pub(crate) static SERVER_KEYS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let mut out = HashSet::new();
    if let Some(server) = flag_table::load().get("server") {
        for (key, entry) in server {
            let scope = flag_table::facts(entry)
                .and_then(|f| f.get("scope"))
                .and_then(|s| s.as_str())
                .unwrap_or("server");
            if scope == "server" {
                out.insert(key.clone());
            }
        }
    }
    out
});

/// The keys of the engine block: the model options plus the engine's own flags the server section does
/// not hold, minus `help` and the flags `basalt` reads before any model is opened, `config_edit.ENGINE_KEYS`.
pub(crate) static ENGINE_KEYS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let mut out: HashSet<String> = model_options().iter().cloned().collect();
    let table = flag_table::load();
    if let Some(engine) = table.get("engine") {
        for (key, entry) in engine {
            let in_server = table.get("server").map_or(false, |s| s.contains_key(key));
            let command = flag_table::facts(entry)
                .and_then(|f| f.get("command"))
                .map(flag_table::truthy)
                .unwrap_or(false);
            if !in_server && key != "help" && !command {
                out.insert(key.clone());
            }
        }
    }
    out
});

/// The keys of a model entry: the model-entry options plus the engine's, `config_edit.ENTRY_KEYS`.
pub(crate) static ENTRY_KEYS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let mut out: HashSet<String> = entry_options().iter().cloned().collect();
    out.extend(ENGINE_KEYS.iter().cloned());
    out
});

/// The keys only a person changes, engine and server sections merged with the server's entry winning a
/// name both hold, `config_edit.BY_HAND`.
pub(crate) static BY_HAND: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let table = flag_table::load();
    let mut merged: BTreeMap<&str, &Toml> = BTreeMap::new();
    if let Some(engine) = table.get("engine") {
        for (key, entry) in engine {
            merged.insert(key.as_str(), entry);
        }
    }
    if let Some(server) = table.get("server") {
        for (key, entry) in server {
            merged.insert(key.as_str(), entry);
        }
    }
    merged
        .into_iter()
        .filter(|(key, entry)| flag_table::by_hand(key, entry))
        .map(|(key, _)| key.to_string())
        .collect()
});

/// The keys a config file can never hold, `config_edit.API_KEYS`.
const API_KEYS: [&str; 2] = ["api-key", "api-key-file"];
/// The most keys one call may change, `config_edit.MAX_CHANGES`.
const MAX_CHANGES: usize = 64;
/// The most characters a text value may hold, `config_edit.MAX_TEXT`.
const MAX_TEXT: usize = 4096;
/// The example the "changes must be an object" error carries, `config_edit.EXAMPLE`.
const EXAMPLE: &str = "like {\"max-context\": 65536}";

/// Python's `str.isspace()`: the Unicode White_Space property plus the four separators FS/GS/RS/US
/// (0x1C-0x1F), which Rust's `char::is_whitespace` does not cover.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python's `str.strip()`.
fn py_trim(text: &str) -> &str {
    text.trim_matches(|c| py_is_space(c))
}

/// The code points whose `unicodedata.category` starts with `C` or is `Zl`/`Zp`: the characters that do
/// not show — controls, format and surrogate characters, unassigned space, line and paragraph separators.
/// Generated from the venv's Python 3.12 (`unicodedata`, Unicode 15.0.0) by collapsing
/// `[cp for cp in range(0x110000) if unicodedata.category(chr(cp))[0] == "C" or unicodedata.category(chr(cp)) in ("Zl", "Zp")]`
/// into runs; regenerate when the venv's Python changes its Unicode version.
static INVISIBLE_RUNS: [(u32, u32); 712] = [
    (0x0, 0x1F), (0x7F, 0x9F), (0xAD, 0xAD), (0x378, 0x379), (0x380, 0x383), (0x38B, 0x38B),
    (0x38D, 0x38D), (0x3A2, 0x3A2), (0x530, 0x530), (0x557, 0x558), (0x58B, 0x58C),
    (0x590, 0x590), (0x5C8, 0x5CF), (0x5EB, 0x5EE), (0x5F5, 0x605), (0x61C, 0x61C),
    (0x6DD, 0x6DD), (0x70E, 0x70F), (0x74B, 0x74C), (0x7B2, 0x7BF), (0x7FB, 0x7FC),
    (0x82E, 0x82F), (0x83F, 0x83F), (0x85C, 0x85D), (0x85F, 0x85F), (0x86B, 0x86F),
    (0x88F, 0x897), (0x8E2, 0x8E2), (0x984, 0x984), (0x98D, 0x98E), (0x991, 0x992),
    (0x9A9, 0x9A9), (0x9B1, 0x9B1), (0x9B3, 0x9B5), (0x9BA, 0x9BB), (0x9C5, 0x9C6),
    (0x9C9, 0x9CA), (0x9CF, 0x9D6), (0x9D8, 0x9DB), (0x9DE, 0x9DE), (0x9E4, 0x9E5),
    (0x9FF, 0xA00), (0xA04, 0xA04), (0xA0B, 0xA0E), (0xA11, 0xA12), (0xA29, 0xA29),
    (0xA31, 0xA31), (0xA34, 0xA34), (0xA37, 0xA37), (0xA3A, 0xA3B), (0xA3D, 0xA3D),
    (0xA43, 0xA46), (0xA49, 0xA4A), (0xA4E, 0xA50), (0xA52, 0xA58), (0xA5D, 0xA5D),
    (0xA5F, 0xA65), (0xA77, 0xA80), (0xA84, 0xA84), (0xA8E, 0xA8E), (0xA92, 0xA92),
    (0xAA9, 0xAA9), (0xAB1, 0xAB1), (0xAB4, 0xAB4), (0xABA, 0xABB), (0xAC6, 0xAC6),
    (0xACA, 0xACA), (0xACE, 0xACF), (0xAD1, 0xADF), (0xAE4, 0xAE5), (0xAF2, 0xAF8),
    (0xB00, 0xB00), (0xB04, 0xB04), (0xB0D, 0xB0E), (0xB11, 0xB12), (0xB29, 0xB29),
    (0xB31, 0xB31), (0xB34, 0xB34), (0xB3A, 0xB3B), (0xB45, 0xB46), (0xB49, 0xB4A),
    (0xB4E, 0xB54), (0xB58, 0xB5B), (0xB5E, 0xB5E), (0xB64, 0xB65), (0xB78, 0xB81),
    (0xB84, 0xB84), (0xB8B, 0xB8D), (0xB91, 0xB91), (0xB96, 0xB98), (0xB9B, 0xB9B),
    (0xB9D, 0xB9D), (0xBA0, 0xBA2), (0xBA5, 0xBA7), (0xBAB, 0xBAD), (0xBBA, 0xBBD),
    (0xBC3, 0xBC5), (0xBC9, 0xBC9), (0xBCE, 0xBCF), (0xBD1, 0xBD6), (0xBD8, 0xBE5),
    (0xBFB, 0xBFF), (0xC0D, 0xC0D), (0xC11, 0xC11), (0xC29, 0xC29), (0xC3A, 0xC3B),
    (0xC45, 0xC45), (0xC49, 0xC49), (0xC4E, 0xC54), (0xC57, 0xC57), (0xC5B, 0xC5C),
    (0xC5E, 0xC5F), (0xC64, 0xC65), (0xC70, 0xC76), (0xC8D, 0xC8D), (0xC91, 0xC91),
    (0xCA9, 0xCA9), (0xCB4, 0xCB4), (0xCBA, 0xCBB), (0xCC5, 0xCC5), (0xCC9, 0xCC9),
    (0xCCE, 0xCD4), (0xCD7, 0xCDC), (0xCDF, 0xCDF), (0xCE4, 0xCE5), (0xCF0, 0xCF0),
    (0xCF4, 0xCFF), (0xD0D, 0xD0D), (0xD11, 0xD11), (0xD45, 0xD45), (0xD49, 0xD49),
    (0xD50, 0xD53), (0xD64, 0xD65), (0xD80, 0xD80), (0xD84, 0xD84), (0xD97, 0xD99),
    (0xDB2, 0xDB2), (0xDBC, 0xDBC), (0xDBE, 0xDBF), (0xDC7, 0xDC9), (0xDCB, 0xDCE),
    (0xDD5, 0xDD5), (0xDD7, 0xDD7), (0xDE0, 0xDE5), (0xDF0, 0xDF1), (0xDF5, 0xE00),
    (0xE3B, 0xE3E), (0xE5C, 0xE80), (0xE83, 0xE83), (0xE85, 0xE85), (0xE8B, 0xE8B),
    (0xEA4, 0xEA4), (0xEA6, 0xEA6), (0xEBE, 0xEBF), (0xEC5, 0xEC5), (0xEC7, 0xEC7),
    (0xECF, 0xECF), (0xEDA, 0xEDB), (0xEE0, 0xEFF), (0xF48, 0xF48), (0xF6D, 0xF70),
    (0xF98, 0xF98), (0xFBD, 0xFBD), (0xFCD, 0xFCD), (0xFDB, 0xFFF), (0x10C6, 0x10C6),
    (0x10C8, 0x10CC), (0x10CE, 0x10CF), (0x1249, 0x1249), (0x124E, 0x124F), (0x1257, 0x1257),
    (0x1259, 0x1259), (0x125E, 0x125F), (0x1289, 0x1289), (0x128E, 0x128F), (0x12B1, 0x12B1),
    (0x12B6, 0x12B7), (0x12BF, 0x12BF), (0x12C1, 0x12C1), (0x12C6, 0x12C7), (0x12D7, 0x12D7),
    (0x1311, 0x1311), (0x1316, 0x1317), (0x135B, 0x135C), (0x137D, 0x137F), (0x139A, 0x139F),
    (0x13F6, 0x13F7), (0x13FE, 0x13FF), (0x169D, 0x169F), (0x16F9, 0x16FF), (0x1716, 0x171E),
    (0x1737, 0x173F), (0x1754, 0x175F), (0x176D, 0x176D), (0x1771, 0x1771), (0x1774, 0x177F),
    (0x17DE, 0x17DF), (0x17EA, 0x17EF), (0x17FA, 0x17FF), (0x180E, 0x180E), (0x181A, 0x181F),
    (0x1879, 0x187F), (0x18AB, 0x18AF), (0x18F6, 0x18FF), (0x191F, 0x191F), (0x192C, 0x192F),
    (0x193C, 0x193F), (0x1941, 0x1943), (0x196E, 0x196F), (0x1975, 0x197F), (0x19AC, 0x19AF),
    (0x19CA, 0x19CF), (0x19DB, 0x19DD), (0x1A1C, 0x1A1D), (0x1A5F, 0x1A5F), (0x1A7D, 0x1A7E),
    (0x1A8A, 0x1A8F), (0x1A9A, 0x1A9F), (0x1AAE, 0x1AAF), (0x1ACF, 0x1AFF), (0x1B4D, 0x1B4F),
    (0x1B7F, 0x1B7F), (0x1BF4, 0x1BFB), (0x1C38, 0x1C3A), (0x1C4A, 0x1C4C), (0x1C89, 0x1C8F),
    (0x1CBB, 0x1CBC), (0x1CC8, 0x1CCF), (0x1CFB, 0x1CFF), (0x1F16, 0x1F17), (0x1F1E, 0x1F1F),
    (0x1F46, 0x1F47), (0x1F4E, 0x1F4F), (0x1F58, 0x1F58), (0x1F5A, 0x1F5A), (0x1F5C, 0x1F5C),
    (0x1F5E, 0x1F5E), (0x1F7E, 0x1F7F), (0x1FB5, 0x1FB5), (0x1FC5, 0x1FC5), (0x1FD4, 0x1FD5),
    (0x1FDC, 0x1FDC), (0x1FF0, 0x1FF1), (0x1FF5, 0x1FF5), (0x1FFF, 0x1FFF), (0x200B, 0x200F),
    (0x2028, 0x202E), (0x2060, 0x206F), (0x2072, 0x2073), (0x208F, 0x208F), (0x209D, 0x209F),
    (0x20C1, 0x20CF), (0x20F1, 0x20FF), (0x218C, 0x218F), (0x2427, 0x243F), (0x244B, 0x245F),
    (0x2B74, 0x2B75), (0x2B96, 0x2B96), (0x2CF4, 0x2CF8), (0x2D26, 0x2D26), (0x2D28, 0x2D2C),
    (0x2D2E, 0x2D2F), (0x2D68, 0x2D6E), (0x2D71, 0x2D7E), (0x2D97, 0x2D9F), (0x2DA7, 0x2DA7),
    (0x2DAF, 0x2DAF), (0x2DB7, 0x2DB7), (0x2DBF, 0x2DBF), (0x2DC7, 0x2DC7), (0x2DCF, 0x2DCF),
    (0x2DD7, 0x2DD7), (0x2DDF, 0x2DDF), (0x2E5E, 0x2E7F), (0x2E9A, 0x2E9A), (0x2EF4, 0x2EFF),
    (0x2FD6, 0x2FEF), (0x2FFC, 0x2FFF), (0x3040, 0x3040), (0x3097, 0x3098), (0x3100, 0x3104),
    (0x3130, 0x3130), (0x318F, 0x318F), (0x31E4, 0x31EF), (0x321F, 0x321F), (0xA48D, 0xA48F),
    (0xA4C7, 0xA4CF), (0xA62C, 0xA63F), (0xA6F8, 0xA6FF), (0xA7CB, 0xA7CF), (0xA7D2, 0xA7D2),
    (0xA7D4, 0xA7D4), (0xA7DA, 0xA7F1), (0xA82D, 0xA82F), (0xA83A, 0xA83F), (0xA878, 0xA87F),
    (0xA8C6, 0xA8CD), (0xA8DA, 0xA8DF), (0xA954, 0xA95E), (0xA97D, 0xA97F), (0xA9CE, 0xA9CE),
    (0xA9DA, 0xA9DD), (0xA9FF, 0xA9FF), (0xAA37, 0xAA3F), (0xAA4E, 0xAA4F), (0xAA5A, 0xAA5B),
    (0xAAC3, 0xAADA), (0xAAF7, 0xAB00), (0xAB07, 0xAB08), (0xAB0F, 0xAB10), (0xAB17, 0xAB1F),
    (0xAB27, 0xAB27), (0xAB2F, 0xAB2F), (0xAB6C, 0xAB6F), (0xABEE, 0xABEF), (0xABFA, 0xABFF),
    (0xD7A4, 0xD7AF), (0xD7C7, 0xD7CA), (0xD7FC, 0xF8FF), (0xFA6E, 0xFA6F), (0xFADA, 0xFAFF),
    (0xFB07, 0xFB12), (0xFB18, 0xFB1C), (0xFB37, 0xFB37), (0xFB3D, 0xFB3D), (0xFB3F, 0xFB3F),
    (0xFB42, 0xFB42), (0xFB45, 0xFB45), (0xFBC3, 0xFBD2), (0xFD90, 0xFD91), (0xFDC8, 0xFDCE),
    (0xFDD0, 0xFDEF), (0xFE1A, 0xFE1F), (0xFE53, 0xFE53), (0xFE67, 0xFE67), (0xFE6C, 0xFE6F),
    (0xFE75, 0xFE75), (0xFEFD, 0xFF00), (0xFFBF, 0xFFC1), (0xFFC8, 0xFFC9), (0xFFD0, 0xFFD1),
    (0xFFD8, 0xFFD9), (0xFFDD, 0xFFDF), (0xFFE7, 0xFFE7), (0xFFEF, 0xFFFB), (0xFFFE, 0xFFFF),
    (0x1000C, 0x1000C), (0x10027, 0x10027), (0x1003B, 0x1003B), (0x1003E, 0x1003E),
    (0x1004E, 0x1004F), (0x1005E, 0x1007F), (0x100FB, 0x100FF), (0x10103, 0x10106),
    (0x10134, 0x10136), (0x1018F, 0x1018F), (0x1019D, 0x1019F), (0x101A1, 0x101CF),
    (0x101FE, 0x1027F), (0x1029D, 0x1029F), (0x102D1, 0x102DF), (0x102FC, 0x102FF),
    (0x10324, 0x1032C), (0x1034B, 0x1034F), (0x1037B, 0x1037F), (0x1039E, 0x1039E),
    (0x103C4, 0x103C7), (0x103D6, 0x103FF), (0x1049E, 0x1049F), (0x104AA, 0x104AF),
    (0x104D4, 0x104D7), (0x104FC, 0x104FF), (0x10528, 0x1052F), (0x10564, 0x1056E),
    (0x1057B, 0x1057B), (0x1058B, 0x1058B), (0x10593, 0x10593), (0x10596, 0x10596),
    (0x105A2, 0x105A2), (0x105B2, 0x105B2), (0x105BA, 0x105BA), (0x105BD, 0x105FF),
    (0x10737, 0x1073F), (0x10756, 0x1075F), (0x10768, 0x1077F), (0x10786, 0x10786),
    (0x107B1, 0x107B1), (0x107BB, 0x107FF), (0x10806, 0x10807), (0x10809, 0x10809),
    (0x10836, 0x10836), (0x10839, 0x1083B), (0x1083D, 0x1083E), (0x10856, 0x10856),
    (0x1089F, 0x108A6), (0x108B0, 0x108DF), (0x108F3, 0x108F3), (0x108F6, 0x108FA),
    (0x1091C, 0x1091E), (0x1093A, 0x1093E), (0x10940, 0x1097F), (0x109B8, 0x109BB),
    (0x109D0, 0x109D1), (0x10A04, 0x10A04), (0x10A07, 0x10A0B), (0x10A14, 0x10A14),
    (0x10A18, 0x10A18), (0x10A36, 0x10A37), (0x10A3B, 0x10A3E), (0x10A49, 0x10A4F),
    (0x10A59, 0x10A5F), (0x10AA0, 0x10ABF), (0x10AE7, 0x10AEA), (0x10AF7, 0x10AFF),
    (0x10B36, 0x10B38), (0x10B56, 0x10B57), (0x10B73, 0x10B77), (0x10B92, 0x10B98),
    (0x10B9D, 0x10BA8), (0x10BB0, 0x10BFF), (0x10C49, 0x10C7F), (0x10CB3, 0x10CBF),
    (0x10CF3, 0x10CF9), (0x10D28, 0x10D2F), (0x10D3A, 0x10E5F), (0x10E7F, 0x10E7F),
    (0x10EAA, 0x10EAA), (0x10EAE, 0x10EAF), (0x10EB2, 0x10EFC), (0x10F28, 0x10F2F),
    (0x10F5A, 0x10F6F), (0x10F8A, 0x10FAF), (0x10FCC, 0x10FDF), (0x10FF7, 0x10FFF),
    (0x1104E, 0x11051), (0x11076, 0x1107E), (0x110BD, 0x110BD), (0x110C3, 0x110CF),
    (0x110E9, 0x110EF), (0x110FA, 0x110FF), (0x11135, 0x11135), (0x11148, 0x1114F),
    (0x11177, 0x1117F), (0x111E0, 0x111E0), (0x111F5, 0x111FF), (0x11212, 0x11212),
    (0x11242, 0x1127F), (0x11287, 0x11287), (0x11289, 0x11289), (0x1128E, 0x1128E),
    (0x1129E, 0x1129E), (0x112AA, 0x112AF), (0x112EB, 0x112EF), (0x112FA, 0x112FF),
    (0x11304, 0x11304), (0x1130D, 0x1130E), (0x11311, 0x11312), (0x11329, 0x11329),
    (0x11331, 0x11331), (0x11334, 0x11334), (0x1133A, 0x1133A), (0x11345, 0x11346),
    (0x11349, 0x1134A), (0x1134E, 0x1134F), (0x11351, 0x11356), (0x11358, 0x1135C),
    (0x11364, 0x11365), (0x1136D, 0x1136F), (0x11375, 0x113FF), (0x1145C, 0x1145C),
    (0x11462, 0x1147F), (0x114C8, 0x114CF), (0x114DA, 0x1157F), (0x115B6, 0x115B7),
    (0x115DE, 0x115FF), (0x11645, 0x1164F), (0x1165A, 0x1165F), (0x1166D, 0x1167F),
    (0x116BA, 0x116BF), (0x116CA, 0x116FF), (0x1171B, 0x1171C), (0x1172C, 0x1172F),
    (0x11747, 0x117FF), (0x1183C, 0x1189F), (0x118F3, 0x118FE), (0x11907, 0x11908),
    (0x1190A, 0x1190B), (0x11914, 0x11914), (0x11917, 0x11917), (0x11936, 0x11936),
    (0x11939, 0x1193A), (0x11947, 0x1194F), (0x1195A, 0x1199F), (0x119A8, 0x119A9),
    (0x119D8, 0x119D9), (0x119E5, 0x119FF), (0x11A48, 0x11A4F), (0x11AA3, 0x11AAF),
    (0x11AF9, 0x11AFF), (0x11B0A, 0x11BFF), (0x11C09, 0x11C09), (0x11C37, 0x11C37),
    (0x11C46, 0x11C4F), (0x11C6D, 0x11C6F), (0x11C90, 0x11C91), (0x11CA8, 0x11CA8),
    (0x11CB7, 0x11CFF), (0x11D07, 0x11D07), (0x11D0A, 0x11D0A), (0x11D37, 0x11D39),
    (0x11D3B, 0x11D3B), (0x11D3E, 0x11D3E), (0x11D48, 0x11D4F), (0x11D5A, 0x11D5F),
    (0x11D66, 0x11D66), (0x11D69, 0x11D69), (0x11D8F, 0x11D8F), (0x11D92, 0x11D92),
    (0x11D99, 0x11D9F), (0x11DAA, 0x11EDF), (0x11EF9, 0x11EFF), (0x11F11, 0x11F11),
    (0x11F3B, 0x11F3D), (0x11F5A, 0x11FAF), (0x11FB1, 0x11FBF), (0x11FF2, 0x11FFE),
    (0x1239A, 0x123FF), (0x1246F, 0x1246F), (0x12475, 0x1247F), (0x12544, 0x12F8F),
    (0x12FF3, 0x12FFF), (0x13430, 0x1343F), (0x13456, 0x143FF), (0x14647, 0x167FF),
    (0x16A39, 0x16A3F), (0x16A5F, 0x16A5F), (0x16A6A, 0x16A6D), (0x16ABF, 0x16ABF),
    (0x16ACA, 0x16ACF), (0x16AEE, 0x16AEF), (0x16AF6, 0x16AFF), (0x16B46, 0x16B4F),
    (0x16B5A, 0x16B5A), (0x16B62, 0x16B62), (0x16B78, 0x16B7C), (0x16B90, 0x16E3F),
    (0x16E9B, 0x16EFF), (0x16F4B, 0x16F4E), (0x16F88, 0x16F8E), (0x16FA0, 0x16FDF),
    (0x16FE5, 0x16FEF), (0x16FF2, 0x16FFF), (0x187F8, 0x187FF), (0x18CD6, 0x18CFF),
    (0x18D09, 0x1AFEF), (0x1AFF4, 0x1AFF4), (0x1AFFC, 0x1AFFC), (0x1AFFF, 0x1AFFF),
    (0x1B123, 0x1B131), (0x1B133, 0x1B14F), (0x1B153, 0x1B154), (0x1B156, 0x1B163),
    (0x1B168, 0x1B16F), (0x1B2FC, 0x1BBFF), (0x1BC6B, 0x1BC6F), (0x1BC7D, 0x1BC7F),
    (0x1BC89, 0x1BC8F), (0x1BC9A, 0x1BC9B), (0x1BCA0, 0x1CEFF), (0x1CF2E, 0x1CF2F),
    (0x1CF47, 0x1CF4F), (0x1CFC4, 0x1CFFF), (0x1D0F6, 0x1D0FF), (0x1D127, 0x1D128),
    (0x1D173, 0x1D17A), (0x1D1EB, 0x1D1FF), (0x1D246, 0x1D2BF), (0x1D2D4, 0x1D2DF),
    (0x1D2F4, 0x1D2FF), (0x1D357, 0x1D35F), (0x1D379, 0x1D3FF), (0x1D455, 0x1D455),
    (0x1D49D, 0x1D49D), (0x1D4A0, 0x1D4A1), (0x1D4A3, 0x1D4A4), (0x1D4A7, 0x1D4A8),
    (0x1D4AD, 0x1D4AD), (0x1D4BA, 0x1D4BA), (0x1D4BC, 0x1D4BC), (0x1D4C4, 0x1D4C4),
    (0x1D506, 0x1D506), (0x1D50B, 0x1D50C), (0x1D515, 0x1D515), (0x1D51D, 0x1D51D),
    (0x1D53A, 0x1D53A), (0x1D53F, 0x1D53F), (0x1D545, 0x1D545), (0x1D547, 0x1D549),
    (0x1D551, 0x1D551), (0x1D6A6, 0x1D6A7), (0x1D7CC, 0x1D7CD), (0x1DA8C, 0x1DA9A),
    (0x1DAA0, 0x1DAA0), (0x1DAB0, 0x1DEFF), (0x1DF1F, 0x1DF24), (0x1DF2B, 0x1DFFF),
    (0x1E007, 0x1E007), (0x1E019, 0x1E01A), (0x1E022, 0x1E022), (0x1E025, 0x1E025),
    (0x1E02B, 0x1E02F), (0x1E06E, 0x1E08E), (0x1E090, 0x1E0FF), (0x1E12D, 0x1E12F),
    (0x1E13E, 0x1E13F), (0x1E14A, 0x1E14D), (0x1E150, 0x1E28F), (0x1E2AF, 0x1E2BF),
    (0x1E2FA, 0x1E2FE), (0x1E300, 0x1E4CF), (0x1E4FA, 0x1E7DF), (0x1E7E7, 0x1E7E7),
    (0x1E7EC, 0x1E7EC), (0x1E7EF, 0x1E7EF), (0x1E7FF, 0x1E7FF), (0x1E8C5, 0x1E8C6),
    (0x1E8D7, 0x1E8FF), (0x1E94C, 0x1E94F), (0x1E95A, 0x1E95D), (0x1E960, 0x1EC70),
    (0x1ECB5, 0x1ED00), (0x1ED3E, 0x1EDFF), (0x1EE04, 0x1EE04), (0x1EE20, 0x1EE20),
    (0x1EE23, 0x1EE23), (0x1EE25, 0x1EE26), (0x1EE28, 0x1EE28), (0x1EE33, 0x1EE33),
    (0x1EE38, 0x1EE38), (0x1EE3A, 0x1EE3A), (0x1EE3C, 0x1EE41), (0x1EE43, 0x1EE46),
    (0x1EE48, 0x1EE48), (0x1EE4A, 0x1EE4A), (0x1EE4C, 0x1EE4C), (0x1EE50, 0x1EE50),
    (0x1EE53, 0x1EE53), (0x1EE55, 0x1EE56), (0x1EE58, 0x1EE58), (0x1EE5A, 0x1EE5A),
    (0x1EE5C, 0x1EE5C), (0x1EE5E, 0x1EE5E), (0x1EE60, 0x1EE60), (0x1EE63, 0x1EE63),
    (0x1EE65, 0x1EE66), (0x1EE6B, 0x1EE6B), (0x1EE73, 0x1EE73), (0x1EE78, 0x1EE78),
    (0x1EE7D, 0x1EE7D), (0x1EE7F, 0x1EE7F), (0x1EE8A, 0x1EE8A), (0x1EE9C, 0x1EEA0),
    (0x1EEA4, 0x1EEA4), (0x1EEAA, 0x1EEAA), (0x1EEBC, 0x1EEEF), (0x1EEF2, 0x1EFFF),
    (0x1F02C, 0x1F02F), (0x1F094, 0x1F09F), (0x1F0AF, 0x1F0B0), (0x1F0C0, 0x1F0C0),
    (0x1F0D0, 0x1F0D0), (0x1F0F6, 0x1F0FF), (0x1F1AE, 0x1F1E5), (0x1F203, 0x1F20F),
    (0x1F23C, 0x1F23F), (0x1F249, 0x1F24F), (0x1F252, 0x1F25F), (0x1F266, 0x1F2FF),
    (0x1F6D8, 0x1F6DB), (0x1F6ED, 0x1F6EF), (0x1F6FD, 0x1F6FF), (0x1F777, 0x1F77A),
    (0x1F7DA, 0x1F7DF), (0x1F7EC, 0x1F7EF), (0x1F7F1, 0x1F7FF), (0x1F80C, 0x1F80F),
    (0x1F848, 0x1F84F), (0x1F85A, 0x1F85F), (0x1F888, 0x1F88F), (0x1F8AE, 0x1F8AF),
    (0x1F8B2, 0x1F8FF), (0x1FA54, 0x1FA5F), (0x1FA6E, 0x1FA6F), (0x1FA7D, 0x1FA7F),
    (0x1FA89, 0x1FA8F), (0x1FABE, 0x1FABE), (0x1FAC6, 0x1FACD), (0x1FADC, 0x1FADF),
    (0x1FAE9, 0x1FAEF), (0x1FAF9, 0x1FAFF), (0x1FB93, 0x1FB93), (0x1FBCB, 0x1FBEF),
    (0x1FBFA, 0x1FFFF), (0x2A6E0, 0x2A6FF), (0x2B73A, 0x2B73F), (0x2B81E, 0x2B81F),
    (0x2CEA2, 0x2CEAF), (0x2EBE1, 0x2F7FF), (0x2FA1E, 0x2FFFF), (0x3134B, 0x3134F),
    (0x323B0, 0xE00FF), (0xE01F0, 0x10FFFF)
];

/// Whether a character does not show: [`INVISIBLE_RUNS`], binary search.
fn is_invisible(c: char) -> bool {
    let cp = c as u32;
    // `binary_search_by` wants LESS when the ELEMENT is below the target (search
    // right) — the opposite of the intuitive reading. Inverted comparisons made
    // every probe send the search the wrong way and returned Err for everything.
    INVISIBLE_RUNS
        .binary_search_by(|&(start, end)| {
            if cp < start {
                Ordering::Greater
            } else if cp > end {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
        .is_ok()
}

/// A JSON value as Python's `str()` renders it: a string as itself, anything else as its `repr`.
fn py_str_of(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => py_repr(other),
    }
}

/// Python's truthiness of a JSON value.
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i != 0,
            (None, Some(u), _) => u != 0,
            (None, None, Some(f)) => f != 0.0,
            (None, None, None) => true,
        },
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// A JSON value as Python's `repr()` prints it, with Python's list and dict reprs for the compound
/// values: `_checked_value`'s `{value!r}` error text names a whole list with it.
fn py_error_repr(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_error_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_error_repr(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        other => py_repr(other),
    }
}

/// The words between backticks, as `re.findall(r"`([^`]+)`", text)` reads them.
fn backtick_words(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut words = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '`' {
            i += 1;
            continue;
        }
        let start = i + 1;
        let mut j = start;
        while j < chars.len() && chars[j] != '`' {
            j += 1;
        }
        if j < chars.len() && j > start {
            words.push(chars[start..j].iter().collect());
            i = j + 1;
        } else {
            i += 1;
        }
    }
    words
}

/// `config_edit._known_words`: the words an engine flag of a fixed set takes: its `choices`, or for one
/// the engine reads as text those of its docs row; empty when the table does not list them or the flag
/// takes a path.
fn known_words(key: &str) -> Vec<String> {
    let table = flag_table::load();
    let in_server = table.get("server").map_or(false, |s| s.contains_key(key));
    let entry = if in_server {
        None
    } else {
        table.get("engine").and_then(|e| e.get(key))
    };
    let facts = entry.and_then(flag_table::facts);
    if let (Some(entry), Some(facts)) = (entry, facts) {
        let reads_text = facts.get("type").and_then(|t| t.as_str()) == Some("string");
        let marked = facts.get("by_hand").is_some();
        if reads_text && !marked {
            let doc_type = entry
                .get("doc")
                .and_then(|d| d.get("type"))
                .and_then(|t| t.as_str())
                .unwrap_or("");
            let mut words = Vec::new();
            let mut seen = HashSet::new();
            for word in backtick_words(doc_type) {
                if seen.insert(word.clone()) {
                    words.push(word);
                }
            }
            return words;
        }
    }
    facts
        .and_then(|f| f.get("choices"))
        .and_then(|c| c.as_array())
        .map(|items| {
            items
                .iter()
                .map(|item| match item {
                    Toml::String(text) => text.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// `config_edit._checked_text`: a text value stays one value of its key: on the engine's command line a
/// leading dash would make it another flag, and a character that does not show would make the card say
/// something else than the file.
fn checked_text(key: &str, text: &str) -> Result<(), String> {
    if text.chars().all(py_is_space) || text.chars().count() > MAX_TEXT {
        return Err(format!("{key}: the text is empty or too long; null removes the key"));
    }
    if text.starts_with('-') {
        let rest = &text[1..];
        let numeric = !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit() || c == '.');
        if !numeric {
            return Err(format!("{key}: a value can't start with a dash (write a path like that as ./-name)"));
        }
    }
    if text.chars().any(is_invisible) {
        return Err(format!("{key}: the value holds a line break or a character that does not show"));
    }
    Ok(())
}

/// `config_edit._checked_value`: the values a key takes — a number, a string, true or false, or (where
/// the key takes several) a list of numbers and strings.
fn checked_value(key: &str, value: &Value) -> Result<(), String> {
    let elements: Vec<&Value> = match value {
        Value::Array(items) => items.iter().collect(),
        other => vec![other],
    };
    // Python's `for x in items or [None]`: an empty list iterates one `None`, which no value is.
    let elements: Vec<&Value> = if elements.is_empty() {
        vec![&Value::Null]
    } else {
        elements
    };
    for item in elements {
        let scalar = item.is_boolean() || item.is_number() || item.is_string();
        let not_finite = item.is_number() && item.as_f64().map_or(false, |f| !f.is_finite());
        let bool_in_list = matches!(value, Value::Array(_)) && item.is_boolean();
        if !scalar || not_finite || bool_in_list {
            return Err(format!(
                "{key}: give a number, a string, true or false, a list of numbers or strings where the key takes \
several, or null to remove the key"
            ));
        }
        if let Some(text) = item.as_str() {
            checked_text(key, text)?;
        }
    }
    // The server's own parser reads its options' types; the engine's flags are checked here. A key in
    // neither section cannot reach this (every allowed key is one), so an absent entry reads as a switch.
    let table = flag_table::load();
    let in_server = table.get("server").map_or(false, |s| s.contains_key(key));
    if !in_server {
        let flag = table.get("engine").and_then(|e| e.get(key)).and_then(flag_table::facts);
        let takes_value = flag.map_or(false, |f| f.get("value").is_some());
        if !takes_value && !value.is_boolean() {
            return Err(format!("{key} is a switch: true or false"));
        }
        if takes_value {
            let optional = flag.and_then(|f| f.get("form")).and_then(|f| f.as_str()) == Some("optional");
            if !optional && value.is_boolean() {
                let metavar = flag
                    .and_then(|f| f.get("value"))
                    .map(|v| match v {
                        Toml::String(text) => text.clone(),
                        other => other.to_string(),
                    })
                    .unwrap_or_default();
                return Err(format!("{key} takes a value ({metavar}), not {}", dump(value)));
            }
        }
        let reads_number = flag.and_then(|f| f.get("type")).and_then(|t| t.as_str()) == Some("f64");
        if reads_number && value.is_string() {
            return Err(format!("{key} takes a number"));
        }
    }
    let words = known_words(key);
    let in_words = match value {
        Value::String(text) => words.iter().any(|w| w == text),
        // A list, a number or a bool is never one of the words, as Python's `value not in words` says.
        _ => false,
    };
    if !words.is_empty() && !in_words {
        return Err(format!("{}: {} is not one of {}", key, py_error_repr(value), words.join(", ")));
    }
    Ok(())
}

/// `config_edit.by_hand_text`: the refusal of `by_hand` keys, with where a person sets the first of them.
pub fn by_hand_text(keys: &[String]) -> String {
    let key = &keys[0];
    let command_line_scope = flag_table::load()
        .get("server")
        .and_then(|s| s.get(key))
        .and_then(flag_table::facts)
        .and_then(|f| f.get("scope"))
        .and_then(|s| s.as_str())
        == Some("command-line");
    let where_to = if API_KEYS.contains(&key.as_str()) {
        "only on the command line, with --api-key or --api-key-file; a config file can't hold an API key"
    } else if command_line_scope {
        "on the command line only"
    } else {
        let block = if SERVER_KEYS.contains(key) {
            "under \"server\""
        } else {
            "in the model's entry or under \"engine\""
        };
        return format!(
            "{} can't be changed from the chat. Tell the user to set it by hand in the config file {block}, \
or on the command line with --{key}",
            keys.join(", ")
        );
    };
    format!(
        "{} can't be changed from the chat. Tell the user to set it by hand {where_to}",
        keys.join(", ")
    )
}

/// `config_edit.checked_changes`: the proposed changes under the table's spelling of each key; `Err`,
/// worded for the model that proposed them, for a key or value the block does not take. `block`:
/// "engine", "server" or "entry".
pub fn checked_changes(block: &str, changes: &Value) -> Result<Vec<(String, Value)>, String> {
    let obj = match changes.as_object() {
        Some(obj) if !obj.is_empty() => obj,
        _ => return Err(format!("changes must be an object of config keys and their new values, {EXAMPLE}")),
    };
    if obj.len() > MAX_CHANGES {
        return Err(format!("at most {MAX_CHANGES} keys in one call"));
    }
    let allowed: &HashSet<String> = match block {
        "server" => &SERVER_KEYS,
        "engine" => &ENGINE_KEYS,
        _ => &ENTRY_KEYS,
    };
    let mut out: Vec<(String, Value)> = Vec::new();
    for (given, value) in obj {
        let key = config_name(given);
        if BY_HAND.contains(&key) {
            return Err(by_hand_text(&[key]));
        }
        if !allowed.contains(&key) {
            if SERVER_KEYS.contains(&key) || ENTRY_KEYS.contains(&key) {
                let which = if SERVER_KEYS.contains(&key) {
                    "the whole server: use target server"
                } else if entry_options().contains(&key) {
                    "one model: use its name as target"
                } else {
                    "a model: use target engine, or the name of one model"
                };
                return Err(format!("{key} is a setting of {which}"));
            }
            let mut candidates: Vec<String> = Vec::new();
            let mut seen = HashSet::new();
            for candidate in allowed.iter().chain(SERVER_KEYS.iter()).chain(ENTRY_KEYS.iter()) {
                if !BY_HAND.contains(candidate) && seen.insert(candidate.clone()) {
                    candidates.push(candidate.clone());
                }
            }
            candidates.sort();
            let near = get_close_matches(&key, &candidates, 3, 0.6);
            let shown = py_repr(&Value::String(key.chars().take(80).collect()));
            return Err(if near.is_empty() {
                format!("{shown} is not a setting: look the key up with search_docs")
            } else {
                format!("{shown} is not a setting; did you mean {}?", near.join(" or "))
            });
        }
        if out.iter().any(|(already, _)| *already == key) {
            return Err(format!("{key} is given twice"));
        }
        if key == "model" && value.is_null() {
            return Err(
                "an entry needs its model: to remove the whole entry send remove: true and no changes".to_string(),
            );
        }
        if !value.is_null() {
            checked_value(&key, value)?;
        }
        out.push((key, value.clone()));
    }
    Ok(out)
}

/// `models[N]`, as [`find_target`] reads a place.
static MODELS_PLACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^models\[(\d{1,4})\]$").unwrap());

/// The last `/`- or `\`-separated piece of an entry's model path.
fn model_base(entry: &Value) -> String {
    let text = match entry.get("model") {
        Some(value) => py_str_of(value),
        None => String::new(),
    };
    text.rsplit(|c| c == '/' || c == '\\').next().unwrap_or("").to_string()
}

/// `config_edit.entry_name`: the alias when the entry has one, else the model file's name.
fn entry_name(entry: &Value) -> String {
    let alias = match entry.get("alias") {
        Some(value) if py_truthy(value) => py_str_of(value),
        _ => String::new(),
    };
    if !alias.is_empty() {
        return alias;
    }
    model_base(entry)
}

/// `config_edit.find_target`: the block a proposal names: "engine", "server", "new", or a model entry's
/// index, by its alias, its file, the name the server lists it under (`served`: (name, file name) of
/// each entry at start) or its place, models[N].
pub fn find_target(target: &Value, models: &[Value], served: &[(String, String)]) -> Result<Target, String> {
    if let Some(name) = target.as_str() {
        if BLOCKS.contains(&name) {
            return Ok(Target::Block(name.to_string()));
        }
        if name == "new" {
            return Ok(Target::New);
        }
    }
    let want = match target.as_str() {
        Some(name) if !py_trim(name).is_empty() => py_trim(name).to_string(),
        _ => return Err("target must be \"engine\", \"server\", \"new\" or a model's name".to_string()),
    };
    if let Some(caps) = MODELS_PLACE.captures(&want) {
        if let Ok(index) = caps[1].parse::<usize>() {
            if index < models.len() {
                return Ok(Target::Index(index));
            }
        }
    }
    let base: Vec<String> = models.iter().map(model_base).collect();
    let same_length = served.len() == models.len();
    let mut listed: Vec<Option<String>> = Vec::new();
    for ((name, file), file_base) in served.iter().zip(base.iter()) {
        listed.push(if same_length && file == file_base {
            Some(name.clone())
        } else {
            None
        });
    }
    if listed.is_empty() {
        listed = vec![None; models.len()];
    }
    let want_lower = want.to_lowercase();
    let lists: Vec<Vec<Option<String>>> = vec![
        models
            .iter()
            .map(|m| m.get("alias").and_then(|v| v.as_str()).map(str::to_string))
            .collect(),
        models
            .iter()
            .map(|m| m.get("model").and_then(|v| v.as_str()).map(str::to_string))
            .collect(),
        listed,
        base.iter().map(|b| Some(b.clone())).collect(),
        base.iter()
            .map(|b| Some(b.rsplit_once('.').map_or(b.as_str(), |(head, _)| head).to_string()))
            .collect(),
    ];
    for names in lists {
        let found: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| name.as_ref().map_or(false, |name| name.to_lowercase() == want_lower))
            .map(|(index, _)| index)
            .collect();
        if found.len() == 1 {
            return Ok(Target::Index(found[0]));
        }
        if !found.is_empty() {
            let parts: Vec<String> = found
                .iter()
                .map(|index| format!("models[{index}] ({})", entry_name(&models[*index])))
                .collect();
            return Err(format!(
                "{} entries are called {want}. Use one of these as target: {}",
                found.len(),
                parts.join(", ")
            ));
        }
    }
    let mut names: Vec<String> = vec!["engine".to_string(), "server".to_string()];
    let mut seen: HashSet<String> = names.iter().cloned().collect();
    for model in models {
        let name = entry_name(model);
        if seen.insert(name.clone()) {
            names.push(name);
        }
    }
    let shown = py_repr(&Value::String(want.chars().take(80).collect()));
    Err(format!(
        "no model is called {shown}. Use one of these as target: {}, or \"new\" to add one",
        names.join(", ")
    ))
}


#[cfg(test)]
mod allowed_tests {
    // The proposal-validation half's test authority: `serve/tests/test_config_edit.py::Allowed`
    // (and `find_target`'s cases from `File::test_targets`, exercised directly until the ConfigEditor
    // file half lands).
    use super::*;
    use crate::config::read_config;
    use serde_json::json;

    fn changes_for(given: &str, value: Value) -> Value {
        let mut map = serde_json::Map::new();
        map.insert(given.to_string(), value);
        Value::Object(map)
    }

    fn changes_many(entries: &[(&str, Value)]) -> Value {
        let mut map = serde_json::Map::new();
        for (key, value) in entries {
            map.insert(key.to_string(), value.clone());
        }
        Value::Object(map)
    }

    /// `Allowed.refused`: the changes must be refused, the message mentioning `why`.
    fn refused(why: &str, block: &str, changes: Value) -> String {
        match checked_changes(block, &changes) {
            Ok(out) => panic!("accepted {changes} in {block}: {out:?}, wanted a refusal mentioning {why:?}"),
            Err(message) => {
                assert!(message.contains(why), "the refusal {message:?} does not mention {why:?}");
                message
            }
        }
    }

    #[test]
    fn every_key_is_either_open_or_refused_with_where_to_set_it() {
        for (block, keys) in [
            ("server", SERVER_KEYS.clone()),
            ("engine", ENGINE_KEYS.clone()),
            ("entry", ENTRY_KEYS.clone()),
        ] {
            for key in keys {
                let key = key.as_str();
                if BY_HAND.contains(key) {
                    let where_to = if block == "server" {
                        "under \"server\""
                    } else {
                        "in the model's entry or under \"engine\""
                    };
                    let message = refused(
                        "can't be changed from the chat",
                        block,
                        changes_for(key, json!("x")),
                    );
                    assert_eq!(
                        message,
                        format!(
                            "{key} can't be changed from the chat. Tell the user to set it by hand in the config \
file {where_to}, or on the command line with --{key}"
                        ),
                        "{block}/{key}"
                    );
                    refused("can't be changed from the chat", block, changes_for(key, Value::Null));
                } else if key != "model" {
                    // `model` refuses a null (an entry needs its model), so the Python test's comparison
                    // for it is the tautology it reads as.
                    let out = checked_changes(block, &changes_for(key, Value::Null)).unwrap();
                    assert_eq!(out, vec![(key.to_string(), Value::Null)], "{block}/{key}");
                }
            }
        }
        for block in ["server", "engine", "entry"] {
            for key in API_KEYS {
                refused(
                    &format!(
                        "{key} can't be changed from the chat. Tell the user to set it by hand only on the command \
line, with --api-key or --api-key-file; a config file can't hold an API key"
                    ),
                    block,
                    changes_for(key, json!("x")),
                );
            }
            refused(
                "engine-bin can't be changed from the chat. Tell the user to set it by hand on the command line only",
                block,
                changes_for("engine-bin", json!("x")),
            );
        }
        // who gets in, programs and diagnostics, by name: a mark that goes missing shows here
        let table = flag_table::load();
        let mut expected: HashSet<String> = [
            "api-key",
            "api-key-file",
            "host",
            "web-host",
            "listen-fd",
            "allowed-host",
            "cors-origin",
            "image-url-host",
            "image-dir",
            "image-remote-only",
            "vision-exe",
            "engine-bin",
            "debug",
            "trace-dir",
            "draft-log",
            "exp",
            "totals-file",
        ]
        .iter()
        .map(|key| key.to_string())
        .collect();
        if let Some(engine) = table.get("engine") {
            for key in engine.keys() {
                if key.starts_with("diag-") || key.starts_with("dump-") || key.starts_with("trace-") {
                    expected.insert(key.clone());
                }
            }
        }
        for key in &expected {
            assert!(BY_HAND.contains(key), "{key} is no longer by hand");
        }
        for key in [
            "port",
            "conversation-cache-disk-mib",
            "conversation-cache-dir",
            "idle-unload",
            "kv",
            "alias",
            "model",
            "max-context",
            "gpu",
            "spec",
            "max-queue",
            "request-lines",
        ] {
            assert!(!BY_HAND.contains(key), "{key} should stay open to Salty");
        }
        // spellings the config reader accepts do not get around it
        for given in ["--host", "HOST", " vision_exe ", "Cors_Origin", "--API-KEY"] {
            refused("can't be changed from the chat", "server", changes_for(given, json!("x")));
        }
    }

    fn toml_from_json(value: &Value) -> Toml {
        match value {
            Value::Bool(b) => Toml::Boolean(*b),
            Value::Number(n) => n
                .as_i64()
                .map(Toml::Integer)
                .or_else(|| n.as_f64().map(Toml::Float))
                .unwrap_or(Toml::Integer(0)),
            Value::String(text) => Toml::String(text.clone()),
            Value::Array(items) => Toml::Array(items.iter().map(toml_from_json).collect()),
            Value::Object(map) => Toml::Table(
                map.iter()
                    .map(|(key, value)| (key.clone(), toml_from_json(value)))
                    .collect(),
            ),
            Value::Null => Toml::String(String::new()),
        }
    }

    #[test]
    fn a_new_path_access_or_diagnostic_flag_needs_a_mark_and_is_refused_until_then() {
        let text = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../data/flags.toml"),
        )
        .unwrap();
        let models: Vec<String> = vec!["x".to_string()];
        for section in ["server", "engine"] {
            for (key, flag) in [
                ("new-exe", json!({"value": "PATH"})),
                ("extra-origin", json!({"value": "X"})),
                ("dump-new", json!({})),
                ("notes", json!({"value": "FILE"})),
            ] {
                let mut table = flag_table::load_from(&text).unwrap();
                // An engine entry with a value needs a type; the server's value is its metavar.
                let mut facts = flag.clone();
                if section == "engine" && facts.as_object().map_or(false, |o| !o.is_empty()) {
                    facts["type"] = json!("string");
                }
                let mut entry = serde_json::Map::new();
                entry.insert("flag".to_string(), facts);
                entry.insert("help".to_string(), json!("x"));
                table
                    .get_mut(section)
                    .unwrap()
                    .insert(key.to_string(), toml_from_json(&Value::Object(entry)));
                {
                    let entry = table.get_mut(section).unwrap().get_mut(key).unwrap();
                    assert!(flag_table::by_hand(key, entry), "{section}/{key} should be by hand without a mark");
                }
                let found = flag_table::problems(&table, &models);
                assert!(
                    found.iter().any(|line| line.contains(key) && line.contains("by_hand")),
                    "{section}/{key}: no by_hand problem in {found:?}"
                );
                // the mark clears the problem
                let facts_table = table
                    .get_mut(section)
                    .unwrap()
                    .get_mut(key)
                    .unwrap()
                    .get_mut("flag")
                    .unwrap()
                    .as_table_mut()
                    .unwrap();
                facts_table.insert("by_hand".to_string(), Toml::Boolean(false));
                let entry = table.get(section).unwrap().get(key).unwrap();
                assert!(!flag_table::by_hand(key, entry), "{section}/{key}");
                let found = flag_table::problems(&table, &models);
                assert!(
                    !found.iter().any(|line| line.contains(key) && line.contains("by_hand")),
                    "{section}/{key}: the mark did not clear it: {found:?}"
                );
            }
        }
    }

    #[test]
    fn wrong_keys_are_explained() {
        refused("did you mean max-context", "entry", changes_for("max-contxt", json!(1)));
        refused("target server", "entry", changes_for("max-queue", json!(1)));
        refused("target engine", "server", changes_for("kv", json!("int8")));
        refused("object of config keys", "entry", json!("{\"kv\": \"int8\"}"));
        refused("object of config keys", "entry", json!({}));
        refused(
            "given twice",
            "entry",
            changes_many(&[("max-context", json!(1)), ("max_context", json!(2))]),
        );
        let many: Value = (0..65)
            .map(|i| (format!("k{i}"), json!(1)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        refused("at most", "entry", many);
        refused("use its name as target", "engine", changes_for("alias", json!("x")));
        refused("remove: true", "entry", changes_for("model", Value::Null));
    }

    #[test]
    fn wrong_values() {
        for value in ["--no-pool", "-x", "- a", "--model=/x"] {
            refused("can't start with a dash", "entry", changes_for("alias", json!(value)));
        }
        for value in ["a\nb", "a\0", "a\u{202e}b", "a\u{200b}b", "a\u{2028}b"] {
            refused("does not show", "entry", changes_for("alias", json!(value)));
        }
        for value in ["", "  ", &"a".repeat(5000)] {
            refused("empty or too long", "entry", changes_for("alias", json!(value)));
        }
        // A serde_json::Value cannot hold a NaN or an infinity (Number::from_f64 refuses them), so
        // Python's float("nan")/float("inf") refusals have no JSON counterpart here; the finiteness
        // guard in checked_value stays for values built another way.
        for value in [json!({"a": 1}), json!([]), json!([["x"]]), json!([true])] {
            refused("give a number", "entry", changes_for("gpu", value));
        }
        for value in [
            json!("x\", \"vision-exe\": \"/bin/sh"),
            json!("a // b"),
            json!("C:\\x\\y"),
            json!("/m/Modèle (1).basalt"),
            json!("http://a"),
            json!("-1"),
        ] {
            // One value, whatever it holds: it survives the check and the text edit.
            let out = checked_changes("entry", &changes_for("alias", value.clone())).unwrap();
            assert_eq!(out, vec![("alias".to_string(), value.clone())]);
            let text = edit_text(
                "{\"models\": [{\"model\": \"m\"}]}",
                &Target::Index(0),
                &[("alias".to_string(), value.clone())],
            );
            let config = read_config("x", Some(&text)).unwrap();
            assert_eq!(config["models"], json!([{ "model": "m", "alias": value }]));
        }
        refused("is not one of fp16", "entry", changes_for("kv", json!("q8_0")));
        refused("is not one of", "entry", changes_for("drafter", json!("eagle")));
        refused("takes a value", "entry", changes_for("max-context", json!(true)));
        refused("is a switch", "entry", changes_for("resident-experts", json!("yes")));
        refused("takes a number", "entry", changes_for("rope-scale", json!("two")));
        let out = checked_changes(
            "entry",
            &changes_many(&[
                ("--Max_Context", json!(65536)),
                ("gpu", json!([0, 1])),
                ("relaxed-drafting", json!(true)),
                ("kv", Value::Null),
            ]),
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                ("max-context".to_string(), json!(65536)),
                ("gpu".to_string(), json!([0, 1])),
                ("relaxed-drafting".to_string(), json!(true)),
                ("kv".to_string(), Value::Null),
            ]
        );
    }

    #[test]
    fn the_invisible_set_covers_the_python_test_characters() {
        // Rust's White_Space covers the line/paragraph separators; Python's isspace adds the four
        // C0/C1 separators FS/GS/RS/US.
        assert!(char::is_whitespace('\u{2028}') && char::is_whitespace('\u{2029}'));
        assert!(py_is_space('\u{1c}') && py_is_space('\u{1f}') && !char::is_whitespace('\u{1c}'));
        assert!(is_invisible('\n')
            && is_invisible('\u{200b}')
            && is_invisible('\u{202e}')
            && is_invisible('\u{2028}')
            && is_invisible('\u{2029}'));
        assert!(!is_invisible('x') && !is_invisible(' ') && !is_invisible('\u{a0}'));
    }

    #[test]
    fn find_target_names_the_block() {
        let models: Vec<Value> = vec![
            json!({ "model": "a/Big.basalt", "alias": "big", "gpu": 0 }),
            json!({ "model": "b/Small.basalt", "temperature": 0.6 }),
            json!({ "model": "b/Small.basalt", "alias": "twin" }),
        ];
        let served = vec![
            ("Served Big".to_string(), "Big.basalt".to_string()),
            ("s1".to_string(), "Small.basalt".to_string()),
            ("twin".to_string(), "Small.basalt".to_string()),
        ];
        for (name, want) in [
            ("BIG", Target::Index(0)),
            ("a/Big.basalt", Target::Index(0)),
            ("Big.basalt", Target::Index(0)),
            ("big", Target::Index(0)),
            ("served big", Target::Index(0)),
            ("s1", Target::Index(1)),
            ("models[1]", Target::Index(1)),
            ("twin", Target::Index(2)),
            ("engine", Target::Block("engine".to_string())),
            ("new", Target::New),
            ("server", Target::Block("server".to_string())),
        ] {
            assert_eq!(find_target(&json!(name), &models, &served).unwrap(), want, "{name}");
        }
        let message = find_target(&json!("Small.basalt"), &models, &served).unwrap_err();
        assert!(
            message.contains("2 entries are called Small.basalt")
                && message.contains("models[1] (Small.basalt), models[2] (twin)"),
            "{message}"
        );
        let message = find_target(&json!("models[7]"), &models, &served).unwrap_err();
        assert!(
            message.contains(
                "no model is called 'models[7]'. Use one of these as target: engine, server, big, Small.basalt, twin"
            ),
            "{message}"
        );
        for bad in [Value::Null, json!(""), json!(3), json!(["engine"])] {
            let message = find_target(&bad, &models, &served).unwrap_err();
            assert!(message.contains("target must be"), "{message}");
        }
    }
}

#[cfg(test)]
mod text_tests {
    use super::*;
    use serde_json::json;

    const TEXT: &str = r#"// my box
{
  "version": 2,
  "engine": {
    "kv": "int8", // half of fp16
    "max-context": 32768 // plenty
  },
  "models": [
    // the big one
    { "model": "a/Big.basalt", "alias": "big", "gpu": 0 },
    {
      "model": "b/Small.basalt",
      "temperature": 0.6   // calm

      // a note at the end
    },
    { "model": "b/Small.basalt", "alias": "twin" }
  ]
}
"#;

    fn sv(v: &str) -> Value {
        Value::String(v.to_string())
    }
    fn iv(v: i64) -> Value {
        Value::Number(v.into())
    }
    fn bv(v: bool) -> Value {
        Value::Bool(v)
    }
    fn nv() -> Value {
        Value::Null
    }
    fn chg(pairs: &[(&str, Value)]) -> Vec<(String, Value)> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }
    fn edit_in(text: &str, target: &Target, changes: &[(String, Value)]) -> String {
        let new = edit_text(text, target, changes);
        if text.contains("models") {
            crate::config::read_config("x.json", Some(&new)).unwrap();
        }
        new
    }
    fn edit(target: &Target, changes: &[(String, Value)]) -> String {
        edit_in(TEXT, target, changes)
    }

    // test_config_edit.py::test_a_value_changes_alone
    #[test]
    fn a_value_changes_alone() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("kv", sv("nvfp4"))])),
            TEXT.replace("\"int8\", // half", "\"nvfp4\", // half")
        );
        assert_eq!(
            edit(&Target::Index(0), &chg(&[("gpu", iv(1))])),
            TEXT.replace("\"gpu\": 0 }", "\"gpu\": 1 }")
        );
    }

    // test_config_edit.py::test_a_new_key_joins_the_block_the_way_it_is_written
    #[test]
    fn a_new_key_joins_the_block_the_way_it_is_written() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("spec", iv(6))])),
            TEXT.replace("32768 // plenty\n", "32768, // plenty\n    \"spec\": 6\n")
        );
        assert_eq!(
            edit(
                &Target::Index(0),
                &chg(&[("gpu", sv("0,1")), ("gpu-mode", sv("peer"))])
            ),
            TEXT.replace(
                "\"gpu\": 0 }",
                "\"gpu\": \"0,1\", \"gpu-mode\": \"peer\" }"
            )
        );
        assert_eq!(
            edit(&Target::Index(1), &chg(&[("top-k", iv(40))])),
            TEXT.replace("0.6   // calm\n", "0.6,   // calm\n      \"top-k\": 40\n")
        );
        assert_eq!(
            edit(&Target::Index(2), &chg(&[("top-k", iv(40))])),
            TEXT.replace("\"twin\" }", "\"twin\", \"top-k\": 40 }")
        );
    }

    // test_config_edit.py::test_removing_a_key
    #[test]
    fn removing_a_key() {
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("kv", nv())])),
            TEXT.replace("    \"kv\": \"int8\", // half of fp16\n", "")
        );
        assert_eq!(
            edit(&Target::Block("engine".into()), &chg(&[("max-context", nv())])),
            TEXT.replace("\"int8\", //", "\"int8\" //").replace("    \"max-context\": 32768 // plenty\n", "")
        );
        assert_eq!(
            edit(&Target::Index(0), &chg(&[("gpu", nv())])),
            TEXT.replace(", \"gpu\": 0 }", " }")
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {\"kv\": \"int8\", \"spec\": 4}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", nv())])
            ),
            "{\"engine\": {\"spec\": 4}}"
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {\"kv\": \"int8\"}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", nv())])
            ),
            "{\"engine\": {}}"
        );
        let got = edit_text(
            "{\"engine\": {\"kv\": \"int8\",\n \"spec\": 4}}",
            &Target::Block("engine".into()),
            &chg(&[("spec", nv())]),
        );
        assert_eq!(serde_json::from_str::<Value>(&got).unwrap(), json!({"engine": {"kv": "int8"}}));
    }

    // test_config_edit.py::test_missing_and_empty_blocks
    #[test]
    fn missing_and_empty_blocks() {
        assert_eq!(
            edit(
                &Target::Block("server".into()),
                &chg(&[("lazy", bv(true)), ("max-queue", iv(4))])
            ),
            TEXT.replace(
                "\n  ]\n}",
                "\n  ],\n  \"server\": { \"lazy\": true, \"max-queue\": 4 }\n}"
            )
        );
        let one = "{\"version\":2,\"models\":[{\"model\":\"m\"}]}";
        assert_eq!(
            edit_in(one, &Target::Block("engine".into()), &chg(&[("kv", sv("int8"))])),
            format!("{}, \"engine\": {{ \"kv\": \"int8\" }}}}", &one[..one.len() - 1])
        );
        assert_eq!(
            edit_text(
                "{\"engine\": {}}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\"engine\": { \"kv\": \"int8\" }}"
        );
        assert_eq!(
            edit_text(
                "{\n  \"engine\": {\n    // none yet\n  }\n}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\n  \"engine\": {\n    \"kv\": \"int8\"\n    // none yet\n  }\n}"
        );
        assert_eq!(
            edit_text(
                "{\n  \"engine\": {\n    \"a\": 1 }\n}",
                &Target::Block("engine".into()),
                &chg(&[("kv", sv("int8"))])
            ),
            "{\n  \"engine\": {\n    \"a\": 1,\n    \"kv\": \"int8\" }\n}"
        );
    }

    // test_config_edit.py::test_windows_line_ends_and_paths
    #[test]
    fn windows_line_ends_and_paths() {
        let text = "{\r\n  \"models\": [\r\n    {\r\n      \"model\": \"C:\\\\packs\\\\{Big}, \\\"v2\\\" // x.basalt\", // drive C\r\n      \"kv\": \"int8\"\r\n    }\r\n  ]\r\n}\r\n";
        let new = edit_in(
            text,
            &Target::Index(0),
            &chg(&[("spec", iv(6)), ("kv", sv("fp8"))]),
        );
        assert_eq!(
            new,
            text.replace(
                "\"kv\": \"int8\"\r\n",
                "\"kv\": \"fp8\",\r\n      \"spec\": 6\r\n"
            )
        );
        assert!(!new.replace("\r\n", "").contains('\n'));
    }

    // test_config_edit.py::test_other_spellings_of_a_key
    #[test]
    fn other_spellings_of_a_key() {
        assert_eq!(
            edit_text(
                "{\"engine\": {\"max_context\": 1}}",
                &Target::Block("engine".into()),
                &chg(&[("max-context", iv(2))])
            ),
            "{\"engine\": {\"max_context\": 2}}"
        );
        let twice = "{\"engine\": {\"max_context\": 1, \"max-context\": 3}}";
        assert_eq!(
            edit_text(
                twice,
                &Target::Block("engine".into()),
                &chg(&[("max-context", iv(2))])
            ),
            "{\"engine\": {\"max-context\": 2}}"
        );
        assert_eq!(
            edit_text(
                twice,
                &Target::Block("engine".into()),
                &chg(&[("max-context", nv())])
            ),
            "{\"engine\": {}}"
        );
    }

    // test_config_edit.py::test_adding_an_entry
    #[test]
    fn adding_an_entry() {
        let new_entry = chg(&[("model", sv("c/N\u{eb}//w {1}.basalt")), ("alias", sv("n"))]);
        let line = "{ \"model\": \"c/N\u{eb}//w {1}.basalt\", \"alias\": \"n\" }";
        assert_eq!(
            edit(&Target::New, &new_entry),
            TEXT.replace("\"twin\" }\n", &format!("\"twin\" }},\n    {line}\n"))
        );
        for (before, after) in [
            ("{\"models\": []}", format!("{{\"models\": [{line}]}}")),
            (
                "{\n  \"models\": [] // none\n}",
                format!("{{\n  \"models\": [\n    {line}\n  ] // none\n}}"),
            ),
            (
                "{\r\n  \"models\": [\r\n    // none\r\n  ]\r\n}",
                format!("{{\r\n  \"models\": [\r\n    {line}\r\n    // none\r\n  ]\r\n}}"),
            ),
            (
                "{\"models\": [{\"model\": \"a\"}]}",
                format!("{{\"models\": [{{\"model\": \"a\"}}, {line}]}}"),
            ),
        ] {
            assert_eq!(edit_in(before, &Target::New, &new_entry), after);
        }
    }

    // test_config_edit.py::test_a_new_entry_is_written_like_the_one_before_it
    #[test]
    fn a_new_entry_is_written_like_the_one_before_it() {
        let new_entry = chg(&[("model", sv("n.basalt")), ("alias", sv("n"))]);
        for nl in ["\n", "\r\n"] {
            for (before, after) in [
                (
                    "{\n  \"models\": [\n    { // big\n      \"model\": \"a\" // x\n    } // last\n  ]\n}",
                    "{\n  \"models\": [\n    { // big\n      \"model\": \"a\" // x\n    }, // last\n    {\n      \"model\": \"n.basalt\",\n      \"alias\": \"n\"\n    }\n  ]\n}",
                ),
                (
                    "{ \"models\": [{\n\t\"model\": \"a\"\n}] }",
                    "{ \"models\": [{\n\t\"model\": \"a\"\n}, {\n\t\"model\": \"n.basalt\",\n\t\"alias\": \"n\"\n}] }",
                ),
                (
                    "{\n  \"models\": [\n    { \"model\": \"a\",\n      \"gpu\": 0 }\n  ]\n}",
                    "{\n  \"models\": [\n    { \"model\": \"a\",\n      \"gpu\": 0 },\n    { \"model\": \"n.basalt\", \"alias\": \"n\" }\n  ]\n}",
                ),
            ] {
                let b = before.replace('\n', nl);
                let a = after.replace('\n', nl);
                assert_eq!(edit_in(&b, &Target::New, &new_entry), a);
            }
        }
    }

    // test_config_edit.py::test_removing_an_entry_or_a_block
    #[test]
    fn removing_an_entry_or_a_block() {
        assert_eq!(
            remove_block(TEXT, &Target::Index(0)),
            TEXT.replace("    { \"model\": \"a/Big.basalt\", \"alias\": \"big\", \"gpu\": 0 },\n", "")
        );
        let i = TEXT.find("    {\n      \"model\": \"b/Small").unwrap();
        let j = TEXT
            .find("    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\"")
            .unwrap();
        assert_eq!(remove_block(TEXT, &Target::Index(1)), format!("{}{}", &TEXT[..i], &TEXT[j..]));
        assert_eq!(
            remove_block(TEXT, &Target::Index(2)),
            TEXT.replace(
                "    },\n    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\" }\n",
                "    }\n"
            )
        );
        assert_eq!(
            remove_block("{\"models\": [{\"model\": \"a\"}, {\"model\": \"b\"}]}", &Target::Index(0)),
            "{\"models\": [{\"model\": \"b\"}]}"
        );
        assert_eq!(
            remove_block("{\"models\": [{\"model\": \"a\"}, {\"model\": \"b\"}]}", &Target::Index(1)),
            "{\"models\": [{\"model\": \"a\"}]}"
        );
        for i in 0..3 {
            let mut left = crate::config::read_config("x", Some(TEXT)).unwrap()["models"]
                .as_array()
                .unwrap()
                .clone();
            left.remove(i);
            let got = crate::config::read_config("x", Some(&remove_block(TEXT, &Target::Index(i))))
                .unwrap()["models"]
                .as_array()
                .unwrap()
                .clone();
            assert_eq!(got, left);
        }
        let gone = remove_block(TEXT, &Target::Block("engine".into()));
        assert!(!crate::config::read_config("x", Some(&gone)).unwrap().as_object().unwrap().contains_key("engine"));
        assert!(gone.contains("// my box"));
    }

    // test_config_edit.py::test_every_edit_keeps_the_rest
    #[test]
    fn every_edit_keeps_the_rest() {
        let before = crate::config::read_config("x", Some(TEXT)).unwrap();
        let targets = [
            Target::Block("engine".into()),
            Target::Block("server".into()),
            Target::Index(0),
            Target::Index(1),
            Target::Index(2),
        ];
        let all_changes = [
            chg(&[("kv", sv("fp8"))]),
            chg(&[("spec", iv(3)), ("kv", nv())]),
            chg(&[("gpu", nv())]),
            chg(&[("temperature", nv()), ("a", iv(1)), ("b", iv(2))]),
        ];
        for target in &targets {
            for changes in &all_changes {
                let after = crate::config::read_config("x", Some(&edit_in(TEXT, target, changes)))
                    .unwrap();
                // The block the edit touched, with the changes applied.
                let mut block = match target {
                    Target::Index(i) => before["models"][*i].as_object().unwrap().clone(),
                    Target::Block(name) => before
                        .get(name.as_str())
                        .and_then(|v| v.as_object())
                        .cloned()
                        .unwrap_or_default(),
                    Target::New => Default::default(),
                };
                for (k, v) in changes {
                    if v.is_null() {
                        block.remove(k);
                    } else {
                        block.insert(k.clone(), v.clone());
                    }
                }
                let mut want = before.clone();
                match target {
                    Target::Index(i) => {
                        want.as_object_mut()
                            .unwrap()
                            .get_mut("models")
                            .unwrap()
                            .as_array_mut()
                            .unwrap()[*i] = Value::Object(block);
                    }
                    Target::Block(name) => {
                        let obj = want.as_object_mut().unwrap();
                        if !block.is_empty() || obj.contains_key(name.as_str()) {
                            obj.insert(name.as_str().to_string(), Value::Object(block));
                        }
                    }
                    Target::New => {}
                }
                assert_eq!(after, want, "target {target:?} changes {changes:?}");
            }
        }
    }
}// ===========================================================================
// The file half: config_edit.py's ConfigEditor — the config file of a running server.
//
// A proposal is made against the file on disk and carries nothing else of it (a comment with a
// secret in it never reaches the proposal). Saving is atomic: a temp file beside the target, the
// target's owner and mode, then a rename; the version a save replaces is kept as
// basalt_config.prev.json unless that is this server's own last save. A file that changed since the
// proposal was made is a Conflict, not a silent overwrite.
// ===========================================================================

use crate::config::{
    build_parser, check_engine_values, config_dir, engine_flags_of_bin, engine_words, model_settings,
    option_words, problems, read_config, server_options, without_secrets, Parsed,
};
use crate::start_checks::{check_start, model_file_problems};
use crate::vision::{flag_refused, gpu_text, PlanRun};
use serde_json::{json, Map};
use sha2::{Digest, Sha256};
use std::ffi::CString;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_uint};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

extern "C" {
    fn chown(path: *const c_char, uid: c_uint, gid: c_uint) -> c_int;
    fn access(path: *const c_char, mode: c_int) -> c_int;
}

/// POSIX `W_OK`.
const W_OK: c_int = 2;
/// The UTF-8 byte order mark a config file may start with; kept across a save, stripped for editing.
const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];
/// `config_edit.MAX_PACKS`: at most this many packs a view lists.
const MAX_PACKS: usize = 100;

/// What stops a change: `Conflict` is Python's `Conflict(ValueError)` — the file is not the one the
/// proposal named — `Value` a plain `ValueError`, `Io` an `OSError` from the file system itself.
#[derive(Debug)]
pub enum EditError {
    Conflict(String),
    Value(String),
    Io(String),
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EditError::Conflict(m) | EditError::Value(m) | EditError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for EditError {}

/// Write `path` atomically, readable by whoever could read the file `like` describes and by nobody
/// else: a temp file beside it, the data fsynced, the owner and mode of `like`, then a rename.
/// `_put` in config_edit.py.
fn put(path: &Path, data: &[u8], like: &std::fs::Metadata) -> Result<(), std::io::Error> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let tmp = dir.join(format!(
        ".basalt-config-{}-{}-{nanos}.tmp",
        std::process::id(),
        COUNTER.fetch_add(1, AtomicOrdering::SeqCst)
    ));
    let result = (|| -> Result<(), std::io::Error> {
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        file.write_all(data)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        let now = std::fs::metadata(&tmp)?;
        if (now.uid(), now.gid()) != (like.uid(), like.gid()) {
            // a server run by another user keeps the file its owner's
            if let Ok(c) = CString::new(tmp.as_os_str().as_bytes()) {
                unsafe { chown(c.as_ptr(), like.uid(), like.gid()) };
            }
        }
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(like.mode() & 0o7777))?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn file_access(path: &Path, mode: c_int) -> bool {
    match CString::new(path.as_os_str().as_bytes()) {
        Ok(c) => (unsafe { access(c.as_ptr(), mode) }) == 0,
        Err(_) => false,
    }
}

/// Run the engine binary and capture its answer, as `subprocess.run(cmd, capture_output=True,
/// text=True)`: the default `probe_run` of a `ConfigEditor`.
fn command_probe(cmd: &[String]) -> Result<PlanRun, String> {
    let (program, args) = cmd.split_first().ok_or_else(|| "empty probe command".to_string())?;
    let out = std::process::Command::new(program)
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    Ok(PlanRun {
        returncode: out.status.code().unwrap_or(-1),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    })
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

/// `os.path.expanduser` for a leading `~` (no `~user` lookup: the server runs as one user).
fn expanduser(text: &str) -> String {
    if text == "~" || text.starts_with("~/") {
        let home = std::env::var("HOME").unwrap_or_default();
        if text == "~" {
            home
        } else {
            format!("{home}/{}", &text[2..])
        }
    } else {
        text.to_string()
    }
}

/// Python's `os.path.abspath`: join with the working directory when relative, then resolve `.` and
/// `..` lexically (no symlink resolution).
fn abs_path(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut out = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::RootDir => {
                out.clear();
                out.push("/");
            }
            Component::Normal(part) => out.push(part),
            Component::Prefix(prefix) => {
                out.clear();
                out.push(prefix.as_os_str());
            }
        }
    }
    out
}

/// Order-independent JSON equality — Python's `dict ==` and `==` between values: objects compare key
/// by key, numbers by value so 1 equals 1.0, lists in order.
fn canon_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| canon_eq(v, w)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| canon_eq(x, y))
        }
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(i), Some(j)) => i == j,
            _ => x.as_f64().zip(y.as_f64()).is_some_and(|(i, j)| i == j),
        },
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        _ => false,
    }
}

/// Python's `type(v).__name__` for a JSON value — `int` and `float` are different types to it.
fn py_type_tag(value: &Value) -> &'static str {
    match value {
        Value::Null => "none",
        Value::Bool(_) => "bool",
        Value::Number(n) => {
            if n.as_i64().is_some() || n.as_u64().is_some() {
                "int"
            } else {
                "float"
            }
        }
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `_entry_lines`: one entry as it would be written inside a `"models": [`.
fn entry_lines(entries: &[(String, Value)]) -> String {
    let parts: Vec<String> = entries.iter().map(|(k, v)| format!("  {}", member(k, v))).collect();
    format!("{{\n{}\n}}", parts.join(",\n"))
}

/// Python's `shlex.join`: quote a word unless it is made only of safe characters.
fn posix_join(words: &[String]) -> String {
    words.iter().map(|w| posix_quote(w)).collect::<Vec<_>>().join(" ")
}

fn posix_quote(word: &str) -> String {
    let safe = !word.is_empty()
        && word.chars().all(|c| {
            c.is_alphanumeric() || matches!(c, '_' | '@' | '%' | '+' | '=' | ':' | ',' | '.' | '/' | '-')
        });
    if safe {
        return word.to_string();
    }
    let mut out = String::from("'");
    for c in word.chars() {
        if c == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(c);
        }
    }
    out.push('\'');
    out
}

/// Every key of the `[server]` section: `SERVER_FLAGS`.
fn server_flag_names() -> HashSet<String> {
    flag_table::load()
        .get("server")
        .map(|server| server.keys().cloned().collect())
        .unwrap_or_default()
}

/// How a target shows in a proposal and an error: `models[3]`, a block's name, or `"new"`.
fn at_shown(at: &Target) -> String {
    match at {
        Target::Block(name) => name.clone(),
        Target::New => "new".to_string(),
        Target::Index(i) => format!("models[{i}]"),
    }
}

/// `-(?!01)\d\d\.basalt$`: a part after the first of a model split in parts.
fn is_later_part(name: &str) -> bool {
    let Some(at) = name.rfind('-') else { return false };
    let rest = &name[at + 1..];
    rest.len() == 9
        && rest.as_bytes()[2..] == *b".basalt"
        && rest.as_bytes()[0].is_ascii_digit()
        && rest.as_bytes()[1].is_ascii_digit()
        && &rest[..2] != "01"
}

/// `config_edit.ConfigEditor`: the config file of a running server. `cli` is the command line it was
/// started with; `served` gives the names of its models and `cards` the machine's cards
/// (telemetry.machine_cards; empty: not known). Without a file a proposal is words for the command
/// line. The seams (`served`, `cards`, `engine_flags_of`, `probe_run`) exist for tests, the way the
/// Python tests mock them; `new` runs everything for real.
pub struct ConfigEditor {
    pub(crate) path: Option<PathBuf>,
    pub(crate) cli: Vec<String>,
    pub(crate) engine_bin: Option<String>,
    served: Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>,
    cards: Arc<dyn Fn() -> Vec<Value> + Send + Sync>,
    engine_flags_of: Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync>,
    probe_run: Arc<dyn Fn(&[String]) -> Result<PlanRun, String> + Send + Sync>,
    pub(crate) lock: Mutex<()>,
    written: Mutex<Option<String>>,
}

impl ConfigEditor {
    pub fn new(path: Option<&str>, cli: Vec<String>, engine_bin: Option<&str>) -> Self {
        Self::with_seams(path, cli, engine_bin, None, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_seams(
        path: Option<&str>,
        cli: Vec<String>,
        engine_bin: Option<&str>,
        served: Option<Arc<dyn Fn() -> Vec<(String, String)> + Send + Sync>>,
        cards: Option<Arc<dyn Fn() -> Vec<Value> + Send + Sync>>,
        engine_flags_of: Option<Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync>>,
        probe_run: Option<Arc<dyn Fn(&[String]) -> Result<PlanRun, String> + Send + Sync>>,
    ) -> Self {
        Self {
            path: path.map(|p| abs_path(Path::new(p))),
            cli,
            engine_bin: engine_bin.map(|s| s.to_string()),
            served: served.unwrap_or_else(|| Arc::new(|| -> Vec<(String, String)> { Vec::new() })),
            cards: cards.unwrap_or_else(|| Arc::new(|| -> Vec<Value> { Vec::new() })),
            engine_flags_of: engine_flags_of.unwrap_or_else(|| Arc::new(engine_flags_of_bin)),
            probe_run: probe_run.unwrap_or_else(|| Arc::new(command_probe)),
            lock: Mutex::new(()),
            written: Mutex::new(None),
        }
    }

    /// Where a save keeps the file it replaces: basalt_config.prev.json, beside the file itself.
    pub fn backup(&self) -> PathBuf {
        let real = self.real_path();
        let stem = real
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        real.with_file_name(format!("{stem}.prev.json"))
    }

    /// The file a save changes: through a symlink, the file it points at.
    fn real_path(&self) -> PathBuf {
        let path = self.path.clone().unwrap_or_default();
        std::fs::canonicalize(&path).unwrap_or(path)
    }

    pub(crate) fn path_str(&self) -> String {
        self.path
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default()
    }

    /// (text without a byte order mark, revision) of the file on disk. `_read`.
    pub(crate) fn read(&self) -> Result<(String, String), EditError> {
        let path = self
            .path
            .clone()
            .ok_or_else(|| EditError::Value("the config file can't be read: no path".to_string()))?;
        let data = std::fs::read(&path).map_err(|e| EditError::Value(format!("the config file can't be read: {e}")))?;
        let body: &[u8] = if data.starts_with(&BOM) {
            &data[BOM.len()..]
        } else {
            &data
        };
        let text =
            std::str::from_utf8(body).map_err(|e| EditError::Value(format!("the config file can't be read: {e}")))?;
        Ok((text.to_string(), sha256_hex(&data)))
    }

    /// `started` (settings_view) with the packs the config does not name yet, and the file on disk
    /// where it is no longer the one the server started with. `view`.
    pub fn view(&self, started: &Value) -> Value {
        let mut out = match started.as_object() {
            Some(map) => map.clone(),
            None => Map::new(),
        };
        let cards = (self.cards)();
        if !cards.is_empty() {
            out.insert("cards".to_string(), Value::Array(cards));
        }
        if self.path.is_some() {
            let raw = match read_config(&self.path_str(), None) {
                Ok(raw) => raw,
                Err(_) => return Value::Object(out),
            };
            let now = without_secrets(&raw);
            let running = out.get("config").cloned().unwrap_or(Value::Null);
            if !canon_eq(&now, &running) {
                out.insert("config_on_disk".to_string(), now);
            }
            let models: Vec<Value> = raw
                .get("models")
                .and_then(|v| v.as_array())
                .cloned()
                .unwrap_or_default();
            out.insert(
                "packs".to_string(),
                Value::Array(self.packs(&models).into_iter().map(Value::String).collect()),
            );
        }
        Value::Object(out)
    }

    /// The model files in the folders the config's entries name that no entry uses; of one in parts,
    /// its first. `packs`.
    pub fn packs(&self, models: &[Value]) -> Vec<String> {
        let here = config_dir(&self.path_str());
        let mut used: Vec<PathBuf> = Vec::new();
        for m in models {
            if let Some(model) = m.get("model").and_then(|v| v.as_str()) {
                used.push(abs_path(&here.join(expanduser(model))));
            }
        }
        let mut folders: Vec<PathBuf> = Vec::new();
        for u in &used {
            if let Some(parent) = u.parent() {
                if !folders.contains(&parent.to_path_buf()) {
                    folders.push(parent.to_path_buf());
                }
            }
        }
        folders.sort();
        let mut out: Vec<String> = Vec::new();
        for folder in &folders {
            let names = match std::fs::read_dir(folder) {
                Ok(entries) => {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .map(|e| e.file_name().to_string_lossy().into_owned())
                        .collect();
                    names.sort();
                    names
                }
                Err(_) => continue,
            };
            for name in names {
                let candidate = folder.join(&name);
                if name.ends_with(".basalt") && !used.contains(&candidate) && !is_later_part(&name) {
                    out.push(candidate.to_string_lossy().into_owned());
                }
            }
        }
        out.truncate(MAX_PACKS);
        out
    }

    /// Whether this server may save: the file and its folder writable. `writable`.
    pub fn writable(&self) -> bool {
        let real = self.real_path();
        real.is_file()
            && file_access(&real, W_OK)
            && real.parent().map(|p| file_access(p, W_OK)).unwrap_or(false)
    }

    /// ValueError for a file the next start would refuse, by the start's own checks and with this
    /// command line. `files`: also whether the model files are there. `_check_start`.
    fn check_start(&self, text: &str, files: bool) -> Result<(), EditError> {
        let found = problems(
            &self.path_str(),
            self.engine_bin.as_deref(),
            Some(text),
            &*self.engine_flags_of,
        );
        if let Some(first) = found.first() {
            let prefix = match &first.path {
                Some(p) if !p.is_empty() => format!("{p}: "),
                _ => String::new(),
            };
            return Err(EditError::Value(format!("{prefix}{}", first.message)));
        }
        let parsed =
            model_settings(&build_parser(), &self.cli, None, Some(text)).map_err(EditError::Value)?;
        self.checked(&parsed, files)
    }

    /// `_checked`: the start's checks, and with `files` whether the model files are there.
    fn checked(&self, settings: &[Parsed], files: bool) -> Result<(), EditError> {
        check_start(settings).map_err(EditError::Value)?;
        if files {
            let missing = model_file_problems(settings);
            if let Some(first) = missing.first() {
                return Err(EditError::Value(first.clone()));
            }
        }
        Ok(())
    }

    /// ValueError for a card this machine does not have, where the server knows its cards.
    /// `_check_cards`.
    fn check_cards(&self, changes: &[(String, Value)]) -> Result<(), EditError> {
        let cards = (self.cards)();
        if cards.is_empty() {
            return Ok(());
        }
        for key in ["gpu", "vision"] {
            if key == "vision" && std::env::var("CUDA_VISIBLE_DEVICES").is_ok() {
                continue; // nvidia-smi's own numbers, not places in that list
            }
            let value = changes
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
                .unwrap_or(&Value::Null);
            let asked: Vec<u64> = gpu_text(value)
                .split(',')
                .map(str::trim)
                .filter(|x| !x.is_empty() && x.is_ascii() && x.bytes().all(|b| b.is_ascii_digit()))
                .filter_map(|x| x.parse().ok())
                .collect();
            let missing: Vec<u64> = asked
                .iter()
                .copied()
                .filter(|n| !cards.iter().any(|c| c.get("index").and_then(|v| v.as_u64()) == Some(*n)))
                .collect();
            if missing.is_empty() {
                continue;
            }
            let have: Vec<String> = cards
                .iter()
                .map(|c| {
                    let index = c.get("index").map(py_str_of).unwrap_or_default();
                    let name = c.get("name").and_then(|v| v.as_str()).unwrap_or_default();
                    let gib = c.get("gib");
                    let gib_part = match gib {
                        Some(v) if py_truthy(v) => format!(", {} GiB)", py_str_of(v)),
                        _ => ")".to_string(),
                    };
                    format!("{index} ({name}{gib_part}")
                })
                .collect();
            let missing_text: Vec<String> = missing.iter().map(|n| n.to_string()).collect();
            return Err(EditError::Value(format!(
                "{key}: this machine has no card {}. Its cards: {}",
                missing_text.join(", "),
                have.join(", ")
            )));
        }
        Ok(())
    }

    /// The bytes of a model's file, or of all its parts when it names the first of several.
    /// `_pack_size`.
    fn pack_size(&self, given: &str) -> Option<u64> {
        let path = config_dir(&self.path_str()).join(expanduser(given));
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let parts: Vec<PathBuf> = if name.ends_with("-01.basalt") {
            let prefix = &name[..name.len() - "01.basalt".len()];
            let parent = path.parent()?;
            let entries = std::fs::read_dir(parent).ok()?;
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .map(|n| {
                            let n = n.to_string_lossy();
                            n.len() == prefix.len() + 9
                                && n.starts_with(prefix)
                                && &n[n.len() - 7..] == ".basalt"
                                && n[prefix.len()..n.len() - 7].bytes().all(|b| b.is_ascii_digit())
                        })
                        .unwrap_or(false)
                })
                .collect()
        } else {
            vec![path]
        };
        let mut total: u64 = 0;
        for p in &parts {
            total += p.metadata().ok()?.len();
        }
        if total == 0 {
            None
        } else {
            Some(total)
        }
    }

    /// The path of a pack named by its file name alone, where only one of packs() has it; else what
    /// was given. `_model_path`.
    fn model_path(&self, given: &str, models: &[Value]) -> String {
        if config_dir(&self.path_str()).join(expanduser(given)).exists() {
            return given.to_string();
        }
        let want = given.to_lowercase();
        let found: Vec<String> = self
            .packs(models)
            .into_iter()
            .filter(|p| {
                let path = Path::new(p);
                let base = path
                    .file_name()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                let stem = path
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                want == base || want == stem
            })
            .collect();
        if found.len() == 1 {
            found.into_iter().next().unwrap()
        } else {
            given.to_string()
        }
    }

    /// What keeps a change from taking effect: a command-line flag wins over the file, an entry over
    /// "engine". `_notes`.
    fn notes(&self, at: &Target, changes: &[(String, Value)], models: &[Value]) -> Vec<Value> {
        let typed: HashSet<String> = self
            .cli
            .iter()
            .filter(|w| w.starts_with("--"))
            .map(|w| {
                let head = w.split('=').next().unwrap_or(w);
                let bare = head.strip_prefix("--").unwrap_or(head);
                bare.strip_prefix("no-").unwrap_or(bare).to_string()
            })
            .collect();
        let mut out: Vec<Value> = Vec::new();
        for (key, _) in changes {
            if typed.contains(key) {
                out.push(json!({"kind": "command-line", "key": key}));
            }
        }
        if let Target::Block(name) = at {
            if name == "engine" {
                for (key, _) in changes {
                    let names: Vec<String> = models
                        .iter()
                        .filter(|m| {
                            m.as_object()
                                .map(|o| o.keys().any(|k| config_name(k) == *key))
                                .unwrap_or(false)
                        })
                        .map(entry_name)
                        .collect();
                    if !names.is_empty() {
                        out.push(json!({"kind": "own", "key": key, "names": names}));
                    }
                }
            }
        }
        out
    }

    /// A flag its model does not have stops an entry's start: ask the engine, which reads the file's
    /// header only. `_check_model`.
    fn check_model(&self, at: usize, text: &str, changes: &[(String, Value)]) -> Result<(), EditError> {
        let engine_bin = match &self.engine_bin {
            Some(b) => b,
            None => return Ok(()),
        };
        let parsed = model_settings(&build_parser(), &self.cli, None, Some(text)).map_err(EditError::Value)?;
        let path = parsed
            .get(at)
            .and_then(|p| p.args.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let server_flags = server_flag_names();
        for (key, value) in changes {
            if value.is_null() || server_flags.contains(key) {
                continue;
            }
            let words = engine_words(key, value, None).map_err(EditError::Value)?;
            if !words.is_empty() {
                let probe = self.probe_run.clone();
                let mut run = move |cmd: &[String]| -> Result<PlanRun, String> { probe(cmd) };
                if flag_refused(&mut run, engine_bin, &path, &words) {
                    return Err(EditError::Value(format!("this model has no setting {key}")));
                }
            }
        }
        Ok(())
    }

    /// (the file's new text, the proposal) of a change against the file on disk. Without `files` no
    /// path of the change is looked at, so a caller who may not save learns nothing about this
    /// machine's disk. `_edit`.
    pub(crate) fn edit(
        &self,
        target: &Value,
        changes: Option<&Value>,
        remove: bool,
        files: bool,
    ) -> Result<(String, Value), EditError> {
        let (text, revision) = self.read()?;
        let raw = read_config(&self.path_str(), Some(&text)).map_err(EditError::Value)?;
        let models: Vec<Value> = match raw.get("models") {
            Some(Value::Array(items)) if items.iter().all(|m| m.is_object()) => items.clone(),
            _ => return Err(EditError::Value("the config file's models is not a list of entries".to_string())),
        };
        let at = find_target(target, &models, &(self.served)()).map_err(EditError::Value)?;
        let block: String = match &at {
            Target::Block(name) => name.clone(),
            _ => "entry".to_string(),
        };
        let old: Value = match &at {
            Target::New => json!({}),
            Target::Index(i) => models.get(*i).cloned().unwrap_or_else(|| json!({})),
            Target::Block(name) => raw.get(name).cloned().unwrap_or_else(|| json!({})),
        };
        if !old.is_object() {
            return Err(EditError::Value(format!(
                "the config file's {} is not an object",
                at_shown(&at)
            )));
        }
        // Python's dict comprehension: a later spelling of a key replaces the value, keeping the
        // first position.
        let mut have: Map<String, Value> = Map::new();
        if let Some(entries) = old.as_object() {
            for (k, v) in entries {
                have.insert(config_name(k), v.clone());
            }
        }

        let (want, new) = if remove {
            if let Some(c) = changes {
                if py_truthy(c) {
                    return Err(EditError::Value(
                        "send remove: true without changes, which removes the whole entry; to remove one key give it null"
                            .to_string(),
                    ));
                }
            }
            let removable = match &at {
                Target::New => false,
                Target::Index(_) => true,
                Target::Block(name) => raw.as_object().is_some_and(|o| o.contains_key(name)),
            };
            if !removable {
                return Err(EditError::Value("there is nothing to remove".to_string()));
            }
            if let Target::Index(_) = &at {
                if models.len() == 1 {
                    return Err(EditError::Value(
                        "this is the only model, and the server does not start without one: add another first"
                            .to_string(),
                    ));
                }
            }
            let kept: Vec<String> = have.keys().filter(|k| BY_HAND.contains(*k)).cloned().collect();
            if !kept.is_empty() && !matches!(at, Target::Index(_)) {
                return Err(EditError::Value(by_hand_text(&kept)));
            }
            let want: Vec<(String, Value)> =
                have.iter().map(|(k, _)| (k.clone(), Value::Null)).collect();
            (want, remove_block(&text, &at))
        } else {
            let mut want =
                checked_changes(&block, changes.unwrap_or(&Value::Null)).map_err(EditError::Value)?;
            if matches!(at, Target::New) {
                let has_model = want.iter().any(|(k, v)| k == "model" && py_truthy(v));
                if !has_model {
                    return Err(EditError::Value(
                        "a new entry needs \"model\", the path of its .basalt file (live_state lists the packs on disk)"
                            .to_string(),
                    ));
                }
            }
            if files {
                let resolved = want
                    .iter()
                    .find(|(k, _)| k == "model")
                    .and_then(|(_, v)| v.as_str())
                    .map(|m| self.model_path(m, &models));
                if let Some(resolved) = resolved {
                    if let Some(slot) = want.iter_mut().find(|(k, _)| k == "model") {
                        slot.1 = Value::String(resolved);
                    }
                }
            }
            // Keys the file already says so, with the same type and value, drop out.
            want.retain(|(k, v)| {
                if v.is_null() {
                    return have.contains_key(k);
                }
                match have.get(k) {
                    None => true,
                    Some(previous) => py_type_tag(previous) != py_type_tag(v) || !canon_eq(previous, v),
                }
            });
            if want.is_empty() {
                return Err(EditError::Value(
                    "nothing to change: the config file already says so. If the server doesn't show it yet, it needs a restart"
                        .to_string(),
                ));
            }
            if matches!(at, Target::New) {
                // model first, alias second, the rest in the order they came (a stable sort).
                want.sort_by_key(|(k, _)| match k.as_str() {
                    "model" => 0,
                    "alias" => 1,
                    _ => 2,
                });
            }
            let new = edit_text(&text, &at, &want);
            (want, new)
        };

        if files {
            self.check_cards(&want)?;
        }
        match self.check_start(&new, files) {
            Ok(()) => {}
            Err(failed) => {
                if let Err(before) = self.check_start(&text, files) {
                    if before.to_string() == failed.to_string() {
                        return Err(EditError::Value(format!(
                            "the config file already has an error, which has to be fixed first: {before}"
                        )));
                    }
                }
                return Err(EditError::Value(format!("the server would not start with this change: {failed}")));
            }
        }
        if files && !remove && matches!(at, Target::New | Target::Index(_)) {
            let at_index = match &at {
                Target::New => models.len(),
                Target::Index(i) => *i,
                Target::Block(_) => 0,
            };
            self.check_model(at_index, &new, &want)?;
        }

        let want_value: Value = Value::Object(want.iter().cloned().collect());
        let op = if remove {
            "remove"
        } else if matches!(at, Target::New) {
            "add"
        } else {
            "set"
        };
        let name = if block == "entry" {
            entry_name(if matches!(at, Target::New) { &want_value } else { &old })
        } else {
            block.clone()
        };
        let mut proposal = json!({
            "target": at_shown(&at),
            "block": block,
            "op": op,
            "file": self.path.as_ref().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            "name": name,
            "revision": revision,
            "changes": want.iter().map(|(k, v)| json!({"key": k, "from": have.get(k).cloned().unwrap_or(Value::Null), "to": v})).collect::<Vec<Value>>(),
            "notes": if remove { Vec::new() } else { self.notes(&at, &want, &models) },
        });
        if files {
            if let Some(model) = want
                .iter()
                .find(|(k, _)| k == "model")
                .and_then(|(_, v)| v.as_str())
                .filter(|m| !m.is_empty())
            {
                if let Some(size) = self.pack_size(model) {
                    // Python's round(size / 2**30, 1).
                    let gib: f64 = format!("{:.1}", size as f64 / (1024.0 * 1024.0 * 1024.0))
                        .parse()
                        .unwrap_or(0.0);
                    proposal.as_object_mut().unwrap().insert(
                        "pack".to_string(),
                        json!({"gib": gib, "cards": (self.cards)()}),
                    );
                }
            }
        }
        Ok((new, proposal))
    }

    /// What a change would do, with nothing written: its `changes` with the values they replace, and
    /// as `revision` the file they were made from. For a change that can't be saved here `paste`
    /// says why and `add` is the text to add by hand. `local`: this caller may save. `propose`.
    pub fn propose(
        &self,
        target: &Value,
        changes: Option<&Value>,
        local: bool,
        remove: bool,
    ) -> Result<Value, EditError> {
        if self.path.is_none() {
            return self.words(target, changes, remove, local);
        }
        let mut proposal = self.edit(target, changes, remove, local)?.1;
        let why = if local && self.writable() {
            ""
        } else if local {
            "read-only"
        } else {
            "remote"
        };
        if !why.is_empty() {
            let obj = proposal.as_object_mut().unwrap();
            obj.remove("revision");
            let new: Vec<(String, Value)> = obj
                .get("changes")
                .and_then(|v| v.as_array())
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|c| {
                            let key = c.get("key")?.as_str()?.to_string();
                            let to = c.get("to")?;
                            if to.is_null() {
                                None
                            } else {
                                Some((key, to.clone()))
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            let op = obj.get("op").and_then(|v| v.as_str()).unwrap_or_default();
            let add = if op == "add" {
                entry_lines(&new)
            } else {
                new.iter()
                    .map(|(k, v)| member(k, v))
                    .collect::<Vec<_>>()
                    .join(",\n")
            };
            obj.insert("paste".to_string(), Value::String(why.to_string()));
            obj.insert("add".to_string(), Value::String(add));
        }
        Ok(proposal)
    }

    /// A proposal for a server started without a file: the flags to add to its command line.
    /// `_words`.
    fn words(
        &self,
        target: &Value,
        changes: Option<&Value>,
        remove: bool,
        files: bool,
    ) -> Result<Value, EditError> {
        let server = target.as_str() == Some("server");
        if remove || target.as_str() == Some("new") {
            return Err(EditError::Value(
                "the server was started without a config file, with one model on its command line".to_string(),
            ));
        }
        let want =
            checked_changes(if server { "server" } else { "entry" }, changes.unwrap_or(&Value::Null))
                .map_err(EditError::Value)?;
        if want.iter().any(|(_, v)| v.is_null()) {
            return Err(EditError::Value(
                "the server was started without a config file, so there is no key to remove: tell the user which flag to leave out of the command line"
                    .to_string(),
            ));
        }
        let parser = build_parser();
        let known = server_options(&parser);
        let cwd = std::env::current_dir().map_err(|e| EditError::Value(e.to_string()))?;
        let server_flags = server_flag_names();
        let mut words: Vec<String> = Vec::new();
        for (key, value) in &want {
            if server_flags.contains(key) {
                let act = *known
                    .get(key)
                    .ok_or_else(|| EditError::Value(format!("{key}: not a server option")))?;
                words.extend(option_words("command line", key, value, act, &cwd).map_err(EditError::Value)?);
            } else {
                let flag = engine_words(key, value, None).map_err(EditError::Value)?;
                check_engine_values(&flag, "command line").map_err(EditError::Value)?;
                words.extend(flag);
            }
        }
        if files {
            self.check_cards(&want)?;
        }
        let cli: Vec<String> = self.cli.iter().cloned().chain(words.iter().cloned()).collect();
        let parsed = model_settings(&parser, &cli, None, None).map_err(EditError::Value)?;
        self.checked(&parsed, files)?;
        Ok(json!({
            "target": if server { "server" } else { "engine" },
            "block": "command-line",
            "op": "set",
            "name": "",
            "file": "",
            "notes": [],
            "changes": want.iter().map(|(k, v)| json!({"key": k, "from": null, "to": v})).collect::<Vec<Value>>(),
            "paste": "no-file",
            "add": posix_join(&words),
        }))
    }

    /// Put `new` in the place of the file `revision` names, which is kept as `backup`; the caller
    /// holds `lock`. `write`.
    pub fn write(&self, new: &str, revision: &str) -> Result<(), EditError> {
        let real = self.real_path();
        let like = std::fs::metadata(&real)
            .map_err(|e| EditError::Io(format!("the config file can't be read: {e}")))?;
        let old =
            std::fs::read(&real).map_err(|e| EditError::Io(format!("the config file can't be read: {e}")))?;
        if sha256_hex(&old) != revision {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        let mut data: Vec<u8> = if old.starts_with(&BOM) { BOM.to_vec() } else { Vec::new() };
        data.extend_from_slice(new.as_bytes());
        let backup = self.backup();
        let mut written = self.written.lock().unwrap_or_else(|e| e.into_inner());
        if written.as_deref() != Some(revision) || !backup.exists() {
            put(&backup, &old, &like).map_err(|e| EditError::Io(e.to_string()))?;
        }
        put(&real, &data, &like).map_err(|e| EditError::Io(e.to_string()))?;
        *written = Some(sha256_hex(&data));
        Ok(())
    }

    /// Make a proposed change in the file. Conflict when the file is not the one `revision` names.
    /// The file it replaces is kept as `backup`, unless that is this server's own last save: the
    /// backup stays the version from before Salty's changes. `save`.
    pub fn save(
        &self,
        target: &Value,
        changes: Option<&Value>,
        revision: &str,
        remove: bool,
    ) -> Result<Value, EditError> {
        let _lock = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.path.is_none() {
            return Err(EditError::Value("the server was started without a config file".to_string()));
        }
        if revision != self.read()?.1 {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        let (new, proposal) = self.edit(target, changes, remove, true)?;
        if proposal.get("revision").and_then(|v| v.as_str()) != Some(revision) {
            return Err(EditError::Conflict("the config file changed since this was proposed".to_string()));
        }
        self.write(&new, revision)?;
        Ok(json!({
            "status": "saved",
            "file": proposal.get("file").cloned().unwrap_or(Value::Null),
            "changes": proposal.get("changes").cloned().unwrap_or(Value::Null),
            "backup": self.backup().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        }))
    }
}

#[cfg(test)]
mod file_tests {
    use super::*;
    use crate::config::settings_view;
    use serde_json::json;
    use std::sync::Mutex as StdMutex;

    /// The `TEXT` fixture of test_config_edit.py (the `0.6,   // calm` spacing fix applied).
    const TEXT: &str = "// my box\n{\n  \"version\": 2,\n  \"engine\": {\n    \"kv\": \"int8\", // half of fp16\n    \"max-context\": 32768 // plenty\n  },\n  \"models\": [\n    // the big one\n    { \"model\": \"a/Big.basalt\", \"alias\": \"big\", \"gpu\": 0 },\n    {\n      \"model\": \"b/Small.basalt\",\n      \"temperature\": 0.6   // calm\n\n      // a note at the end\n    },\n    { \"model\": \"b/Small.basalt\", \"alias\": \"twin\" }\n  ]\n}\n";

    struct Fixture {
        dir: PathBuf,
        path: PathBuf,
    }

    fn fixture(name: &str) -> Fixture {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "basalt-config-edit-{name}-{}-{nanos}",
            std::process::id()
        ));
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

    /// `self.editor(*cli)`: a server started on the fixture file with a mock engine.
    fn mock_editor(fx: &Fixture, extra: &[&str]) -> ConfigEditor {
        let path = fx.path.to_string_lossy().into_owned();
        let mut cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        cli.extend(extra.iter().map(|s| s.to_string()));
        ConfigEditor::new(Some(&path), cli, None)
    }

    /// `self.save(e, target, changes)`: propose, then save with the proposal's own revision.
    fn save_via(e: &ConfigEditor, target: &Value, changes: Option<&Value>) -> Value {
        let proposal = e.propose(target, changes, true, false).unwrap();
        let revision = proposal
            .get("revision")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        e.save(target, changes, &revision, false).unwrap()
    }

    fn cards_value() -> Vec<Value> {
        vec![
            json!({"index": 0, "name": "RTX 5090", "gib": 32}),
            json!({"index": 1, "name": "RTX 5060 Ti", "gib": 16}),
        ]
    }

    fn cards_seam() -> Arc<dyn Fn() -> Vec<Value> + Send + Sync> {
        Arc::new(cards_value)
    }

    fn no_flags_seam() -> Arc<dyn Fn(&str) -> Result<Option<HashSet<String>>, String> + Send + Sync> {
        Arc::new(|_: &str| -> Result<Option<HashSet<String>>, String> { Ok(None) })
    }

    fn value_at(proposal: &Value, at: usize) -> Value {
        proposal
            .get("changes")
            .and_then(|v| v.as_array())
            .and_then(|a| a.get(at))
            .cloned()
            .unwrap_or(Value::Null)
    }

    // test_a_proposal_writes_nothing
    #[test]
    fn a_proposal_writes_nothing() {
        let fx = fixture("writes-nothing");
        let p = mock_editor(&fx, &[])
            .propose(&json!("big"), Some(&json!({"gpu": [0, 1], "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(
            (
                p["target"].as_str(),
                p["block"].as_str(),
                p["name"].as_str(),
                p["file"].as_str()
            ),
            (Some("models[0]"), Some("entry"), Some("big"), Some("basalt_config.json"))
        );
        assert!(p.get("paste").is_none());
        assert_eq!(
            p["changes"],
            json!([
                {"key": "gpu", "from": 0, "to": [0, 1]},
                {"key": "gpu-mode", "from": null, "to": "peer"}
            ])
        );
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), TEXT);
        let entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["basalt_config.json".to_string()]);
    }

    // test_targets
    #[test]
    fn targets() {
        let fx = fixture("targets");
        let path = fx.path.to_string_lossy().into_owned();
        let mut cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        cli.extend(Vec::<String>::new());
        let served = Arc::new(|| {
            vec![
                ("Served Big".to_string(), "Big.basalt".to_string()),
                ("s1".to_string(), "Small.basalt".to_string()),
                ("twin".to_string(), "Small.basalt".to_string()),
            ]
        });
        let e = ConfigEditor::with_seams(Some(&path), cli, None, Some(served), None, None, None);
        for (name, want) in [
            ("BIG", "models[0]"),
            ("a/Big.basalt", "models[0]"),
            ("Big.basalt", "models[0]"),
            ("big", "models[0]"),
            ("served big", "models[0]"),
            ("s1", "models[1]"),
            ("models[1]", "models[1]"),
            ("twin", "models[2]"),
            ("engine", "engine"),
        ] {
            let got = e
                .propose(&json!(name), Some(&json!({"spec": 3})), true, false)
                .unwrap();
            assert_eq!(got["target"].as_str(), Some(want), "target {name}");
        }
        let err = e
            .propose(&json!("Small.basalt"), Some(&json!({"spec": 3})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("2 entries are called Small.basalt"), "{err}");
        assert!(err.contains("models[1] (Small.basalt), models[2] (twin)"), "{err}");
        let err = e
            .propose(&json!("models[7]"), Some(&json!({"spec": 3})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no model is called"), "{err}");
        assert!(err.contains("engine, server, big, Small.basalt, twin"), "{err}");
        for bad in [json!(null), json!(""), json!(3), json!(["engine"])] {
            let err = e
                .propose(&bad, Some(&json!({"spec": 3})), true, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("target must be"), "{err}");
        }
    }

    // test_the_starts_own_checks
    #[test]
    fn the_starts_own_checks() {
        let fx = fixture("starts-own-checks");
        let e = mock_editor(&fx, &[]);
        for (target, changes, why) in [
            ("big", json!({"gpu": [0, 1]}), "set gpu-mode"),
            ("engine", json!({"max-context": "lots"}), "integer"),
            ("engine", json!({"max-context": 32768.0}), "integer"),
            ("big", json!({"top-p": 3}), "top_p"),
            ("server", json!({"max-loaded-models": 0}), "at least 1"),
            ("big", json!({"max-running": 999}), "1..64"),
            ("server", json!({"model-cache-mib": 1000}), "model-cache"),
        ] {
            let err = e
                .propose(&json!(target), Some(&changes), true, false)
                .unwrap_err()
                .to_string();
            assert!(err.contains("would not start"), "{err}");
            assert!(err.contains(why), "{err} for {target} {changes}");
        }
        let err = e
            .propose(&json!("engine"), Some(&json!({"kv": "int8"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already says so"), "{err}");
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": null})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already says so"), "{err}");

        std::fs::write(&fx.path, TEXT.replace("\"gpu\": 0", "\"gpu\": \"0,1\"")).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("already has an error"), "{err}");
        assert!(err.contains("gpu-mode"), "{err}");

        // the reader takes no trailing comma
        std::fs::write(&fx.path, TEXT.replace("\"twin\" }", "\"twin\", }")).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not valid JSON"), "{err}");

        std::fs::remove_file(&fx.path).unwrap();
        let err = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("can't be read"), "{err}");
    }

    // test_add_rename_and_remove_a_model
    #[test]
    fn add_rename_and_remove_a_model() {
        let fx = fixture("add-rename-remove");
        let e = mock_editor(&fx, &[]);
        let p = e
            .propose(
                &json!("new"),
                Some(&json!({"alias": "third", "kv": "int8", "model": "c/Third.basalt"})),
                true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("add"));
        assert_eq!(p["target"].as_str(), Some("new"));
        assert_eq!(p["name"].as_str(), Some("third"));
        let keys: Vec<&str> = p["changes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["key"].as_str().unwrap())
            .collect();
        assert_eq!(keys, vec!["model", "alias", "kv"]);
        let changes: Value = p["changes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| (c["key"].as_str().unwrap().to_string(), c["to"].clone()))
            .collect::<Map<String, Value>>()
            .into();
        let revision = p["revision"].as_str().unwrap().to_string();
        e.save(&json!("new"), Some(&changes), &revision, false).unwrap();
        let text = std::fs::read_to_string(&fx.path).unwrap();
        assert!(
            text.contains("\n    { \"model\": \"c/Third.basalt\", \"alias\": \"third\", \"kv\": \"int8\" }\n"),
            "{text}"
        );

        // a rename keeps the entry's other keys
        let p = e
            .propose(
                &json!("third"),
                Some(&json!({"alias": "coder", "model": "d/Other.basalt"})),
                true, false)
            .unwrap();
        let revision = p["revision"].as_str().unwrap().to_string();
        e.save(&json!("third"), Some(&json!({"alias": "coder", "model": "d/Other.basalt"})), &revision, false)
            .unwrap();
        let raw = read_config(&fx.path.to_string_lossy(), None).unwrap();
        assert_eq!(
            raw["models"][3],
            json!({"model": "d/Other.basalt", "alias": "coder", "kv": "int8"})
        );

        let err = e
            .propose(&json!("coder"), Some(&json!({"alias": "big"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("names two models"), "{err}");

        for name in ["coder", "twin", "big"] {
            let p = e
                .propose(&json!(name), None, true, true)
                .unwrap();
            assert_eq!(p["op"].as_str(), Some("remove"));
            let tos: Vec<&Value> = p["changes"].as_array().unwrap().iter().map(|c| &c["to"]).collect();
            assert!(tos.iter().all(|t| t.is_null()));
            let revision = p["revision"].as_str().unwrap().to_string();
            e.save(&json!(name), None, &revision, true).unwrap();
        }
        let raw = read_config(&fx.path.to_string_lossy(), None).unwrap();
        let models: Vec<&str> = raw["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["model"].as_str().unwrap())
            .collect();
        assert_eq!(models, vec!["b/Small.basalt"]);
        assert!(std::fs::read_to_string(&fx.path).unwrap().contains("// the big one"));

        let err = e
            .propose(&json!("Small.basalt"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("only model"), "{err}");

        let err = e
            .propose(&json!("new"), Some(&json!({"alias": "x"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("needs \"model\""), "{err}");
        let err = e
            .propose(&json!("new"), Some(&json!({"model": null})), true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("remove: true"), "{err}");
        let err = e
            .propose(&json!("nope"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no model is called"), "{err}");

        for (target, changes) in [
            ("new", json!(null)),
            ("server", json!(null)),
            ("Small.basalt", json!({"kv": "int8"})),
        ] {
            let changes = if changes.is_null() {
                None
            } else {
                Some(&changes)
            };
            let err = e
                .propose(&json!(target), changes, true, true)
                .unwrap_err()
                .to_string();
            assert!(!err.is_empty());
        }
    }

    // test_adding_to_an_empty_list
    #[test]
    fn adding_to_an_empty_list() {
        let fx = fixture("empty-list");
        std::fs::write(&fx.path, "{\n  \"version\": 2,\n  \"models\": []\n}\n").unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("new"), Some(&json!({"model": "a.basalt"})));
        assert_eq!(
            std::fs::read_to_string(&fx.path).unwrap(),
            "{\n  \"version\": 2,\n  \"models\": [\n    { \"model\": \"a.basalt\" }\n  ]\n}\n"
        );
    }

    // test_a_block_with_settings_only_a_person_changes_stays
    #[test]
    fn a_block_with_settings_only_a_person_changes_stays() {
        let fx = fixture("by-hand-block");
        std::fs::write(
            &fx.path,
            TEXT.replace(
                "  \"engine\": {",
                "  \"server\": { \"port\": 81, \"host\": \"0.0.0.0\" },\n  \"engine\": {",
            ),
        )
        .unwrap();
        let err = mock_editor(&fx, &[])
            .propose(&json!("server"), None, true, true)
            .unwrap_err()
            .to_string();
        assert!(err.starts_with("host can't be changed"), "{err}");
        let p = mock_editor(&fx, &[])
            .propose(&json!("server"), Some(&json!({"port": 82})), true, false)
            .unwrap();
        assert_eq!(p["changes"], json!([{"key": "port", "from": 81, "to": 82}]));
    }

    // test_packs_on_disk
    #[test]
    fn packs_on_disk() {
        let fx = fixture("packs");
        std::fs::create_dir(fx.dir.join("a")).unwrap();
        for n in ["Big.basalt", "Other.basalt", "Split-01.basalt", "Split-02.basalt", "notes.txt"] {
            std::fs::write(fx.dir.join("a").join(n), b"").unwrap();
        }
        let e = mock_editor(&fx, &[]);
        let started = settings_view(Some(&fx.path.to_string_lossy()), &[]).unwrap();
        let v = e.view(&started);
        let a = fx.dir.join("a").to_string_lossy().into_owned();
        assert_eq!(v["packs"], json!([format!("{a}/Other.basalt"), format!("{a}/Split-01.basalt")]));
        // a name alone finds the one pack it can mean; not for a caller who may not save, who
        // learns nothing about the disk
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "other"})), true, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!(format!("{a}/Other.basalt")));
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "other"})), false, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!("other"));
    }

    // test_a_model_file_that_is_not_there
    #[test]
    fn a_model_file_that_is_not_there() {
        let fx = fixture("file-not-there");
        std::fs::create_dir(fx.dir.join("a")).unwrap();
        std::fs::create_dir(fx.dir.join("b")).unwrap();
        std::fs::write(fx.dir.join("a/Big.basalt"), b"").unwrap();
        std::fs::write(fx.dir.join("b/Small.basalt"), b"").unwrap();
        let path = fx.path.to_string_lossy().into_owned();
        let cli = vec![
            "--config".to_string(),
            path.clone(),
            "--engine-bin".to_string(),
            "basalt".to_string(),
        ];
        let e = ConfigEditor::with_seams(Some(&path), cli, Some("basalt"), None, None, Some(no_flags_seam()), None);

        let err = e
            .propose(&json!("big"), Some(&json!({"model": "a/gone.basalt"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("would not start"), "{err}");
        assert!(err.contains("file not found"), "{err}");
        assert!(err.contains("gone.basalt"), "{err}");

        let p = e
            .propose(
                &json!("big"),
                Some(&json!({"model": "/etc/gone", "kv": "int8"})),
                false, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("remote"));

        let p = e
            .propose(&json!("big"), Some(&json!({"spec": 6})), true, false)
            .unwrap();
        assert_eq!(value_at(&p, 0)["to"], json!(6));
    }

    // test_a_card_this_machine_does_not_have
    #[test]
    fn a_card_this_machine_does_not_have() {
        let fx = fixture("cards");
        let e = ConfigEditor::with_seams(
            Some(&fx.path.to_string_lossy()),
            {
                let path = fx.path.to_string_lossy().into_owned();
                vec!["--mock-engine".to_string(), "--config".to_string(), path]
            },
            None,
            None,
            Some(cards_seam()),
            None,
            None,
        );
        for (changes, n) in [
            (json!({"gpu": [0, 2], "gpu-mode": "peer"}), "2"),
            (json!({"gpu": "3"}), "3"),
            (json!({"gpu": 7}), "7"),
        ] {
            let err = e
                .propose(&json!("big"), Some(&changes.clone()), true, false)
                .unwrap_err()
                .to_string();
            assert_eq!(
                err,
                format!("gpu: this machine has no card {n}. Its cards: 0 (RTX 5090, 32 GiB), 1 (RTX 5060 Ti, 16 GiB)")
            );
            // who may not save is told nothing
            let p = e.propose(&json!("big"), Some(&changes.clone()), false, false).unwrap();
            assert_eq!(p["paste"].as_str(), Some("remote"));
        }
        // cards not known: nothing to say
        let p = mock_editor(&fx, &[])
            .propose(&json!("big"), Some(&json!({"gpu": [0, 2], "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert!(p.get("paste").is_none());

        let p = e
            .propose(&json!("big"), Some(&json!({"gpu": "0,1", "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("set"));
        let p = e
            .propose(&json!("big"), Some(&json!({"gpu": "all", "gpu-mode": "peer"})), true, false)
            .unwrap();
        assert_eq!(p["op"].as_str(), Some("set"));

        assert_eq!(e.view(&json!({}))["cards"], json!(cards_value()));

        // the vision key follows CUDA_VISIBLE_DEVICES when it is set
        let had = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        std::env::remove_var("CUDA_VISIBLE_DEVICES");
        let err = e
            .propose(&json!("big"), Some(&json!({"vision": 4})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("vision: this machine has no card 4"), "{err}");
        if let Some(v) = had {
            std::env::set_var("CUDA_VISIBLE_DEVICES", v);
        }
    }

    // test_the_size_of_a_new_pack
    #[test]
    fn the_size_of_a_new_pack() {
        let fx = fixture("pack-size");
        std::fs::create_dir(fx.dir.join("p")).unwrap();
        fn sparse(path: &Path, bytes: u64) {
            let f = std::fs::File::create(path).unwrap();
            f.set_len(bytes).unwrap();
        }
        sparse(&fx.dir.join("p/One.basalt"), 3 * 2_u64.pow(30));
        sparse(&fx.dir.join("p/Two-01.basalt"), 2 * 2_u64.pow(30));
        sparse(&fx.dir.join("p/Two-02.basalt"), 3 * 2_u64.pow(29));
        sparse(&fx.dir.join("p/Twofold-02.basalt"), 9 * 2_u64.pow(30));
        let e = ConfigEditor::with_seams(
            Some(&fx.path.to_string_lossy()),
            {
                let path = fx.path.to_string_lossy().into_owned();
                vec!["--mock-engine".to_string(), "--config".to_string(), path]
            },
            None,
            None,
            Some(cards_seam()),
            None,
            None,
        );
        for (name, gib) in [("One", json!(3.0)), ("Two-01", json!(3.5))] {
            let p = e
                .propose(&json!("new"), Some(&json!({"model": format!("p/{name}.basalt")})), true, false)
                .unwrap();
            assert_eq!(
                p["pack"],
                json!({"gib": gib, "cards": cards_value()}),
                "pack of {name}"
            );
        }
        let p = e
            .propose(&json!("new"), Some(&json!({"model": "p/One.basalt"})), false, false)
            .unwrap();
        assert!(p.get("pack").is_none());
        let p = e
            .propose(&json!("big"), Some(&json!({"spec": 6})), true, false)
            .unwrap();
        assert!(p.get("pack").is_none());
    }

    // test_a_flag_the_model_lacks
    #[test]
    fn a_flag_the_model_lacks() {
        let fx = fixture("flag-lacks");
        let calls: Arc<StdMutex<Vec<Vec<String>>>> = Arc::new(StdMutex::new(Vec::new()));
        let record = calls.clone();
        let run = Arc::new(move |cmd: &[String]| {
            record.lock().unwrap().push(cmd.to_vec());
            Ok(PlanRun {
                returncode: 2,
                stdout: String::new(),
                stderr: "unknown argument: --drafter".to_string(),
            })
        });
        let path = fx.path.to_string_lossy().into_owned();
        let cli = vec!["--mock-engine".to_string(), "--config".to_string(), path.clone()];
        let e = ConfigEditor::with_seams(
            Some(&path),
            cli,
            Some("basalt"),
            None,
            None,
            Some(no_flags_seam()),
            Some(run),
        );
        let err = e
            .propose(&json!("big"), Some(&json!({"drafter": "mtp"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("this model has no setting drafter"), "{err}");
        let seen = calls.lock().unwrap();
        assert_eq!(
            seen[0],
            vec![
                "basalt",
                "--model",
                &fx.dir.join("a/Big.basalt").to_string_lossy(),
                "--gpu-plan",
                "--drafter",
                "mtp",
                "--help",
            ]
        );
    }

    // test_what_keeps_a_change_from_working
    #[test]
    fn what_keeps_a_change_from_working() {
        let fx = fixture("notes");
        let e = mock_editor(&fx, &["--max-context=8192", "--kv", "fp8"]);
        let p = e
            .propose(
                &json!("engine"),
                Some(&json!({"kv": "nvfp4", "max-context": 65536, "temperature": 1})),
                true, false)
            .unwrap();
        assert_eq!(
            p["notes"],
            json!([
                {"kind": "command-line", "key": "kv"},
                {"kind": "command-line", "key": "max-context"},
                {"kind": "own", "key": "temperature", "names": ["Small.basalt"]}
            ])
        );
    }

    // test_save_keeps_the_file_and_a_backup
    #[test]
    fn save_keeps_the_file_and_a_backup() {
        let fx = fixture("save-backup");
        std::fs::set_permissions(&fx.path, std::fs::Permissions::from_mode(0o640)).unwrap();
        let mut raw = BOM.to_vec();
        raw.extend_from_slice(TEXT.as_bytes());
        std::fs::write(&fx.path, &raw).unwrap();
        let e = mock_editor(&fx, &[]);
        let done = save_via(&e, &json!("engine"), Some(&json!({"max-context": 65536})));
        assert_eq!(done["status"].as_str(), Some("saved"));
        assert_eq!(done["backup"].as_str(), Some("basalt_config.prev.json"));
        let mut expected = raw.clone();
        let at = expected
            .windows(b"32768".len())
            .position(|w| w == b"32768")
            .unwrap();
        expected[at..at + 5].copy_from_slice(b"65536");
        assert_eq!(std::fs::read(&fx.path).unwrap(), expected);
        let prev = fx.dir.join("basalt_config.prev.json");
        assert_eq!(std::fs::read(&prev).unwrap(), raw);
        for f in [&fx.path, &prev] {
            assert_eq!(std::fs::metadata(f).unwrap().mode() & 0o7777, 0o640);
        }
        let mut entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        entries.sort();
        assert_eq!(entries, vec!["basalt_config.json".to_string(), "basalt_config.prev.json".to_string()]);

        // a second save keeps the version from before the first; an edit by hand in between is kept instead
        save_via(&e, &json!("engine"), Some(&json!({"spec": 6})));
        assert_eq!(std::fs::read(&prev).unwrap(), raw);
        let body = std::fs::read(&fx.path).unwrap();
        let body: &[u8] = if body.starts_with(&BOM) {
            &body[BOM.len()..]
        } else {
            &body
        };
        let mut mine = String::from_utf8(body.to_vec()).unwrap();
        mine.push_str("// by hand\n");
        std::fs::write(&fx.path, mine.as_bytes()).unwrap();
        save_via(&e, &json!("engine"), Some(&json!({"spec": 7})));
        assert_eq!(std::fs::read_to_string(&prev).unwrap(), mine);
        // and so is the file a new start read
        let now = std::fs::read_to_string(&fx.path).unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("engine"), Some(&json!({"spec": 8})));
        assert_eq!(std::fs::read_to_string(&prev).unwrap(), now);
    }

    // test_a_file_changed_since_is_a_conflict
    #[test]
    fn a_file_changed_since_is_a_conflict() {
        let fx = fixture("conflict");
        let e = mock_editor(&fx, &[]);
        let revision = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap()["revision"]
            .as_str()
            .unwrap()
            .to_string();
        std::fs::write(&fx.path, format!("{TEXT}\n")).unwrap();
        // Python also tries None, which behaves as any revision that is not the file's sha
        for r in [revision.clone(), String::new(), "5".to_string()] {
            let err = e
                .save(&json!("engine"), Some(&json!({"spec": 6})), &r, false)
                .unwrap_err();
            assert!(matches!(err, EditError::Conflict(_)), "{err}");
        }
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), format!("{TEXT}\n"));
        let entries: Vec<String> = std::fs::read_dir(&fx.dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries.len(), 1);
    }

    // test_a_change_between_the_check_and_the_write_is_a_conflict
    // Python mocks `_edit` to change the file after the edit; the guard under test is `write`'s sha
    // check, so this drives it directly.
    #[test]
    fn a_change_between_the_check_and_the_write_is_a_conflict() {
        let fx = fixture("late-change");
        let e = mock_editor(&fx, &[]);
        let revision = e
            .propose(&json!("engine"), Some(&json!({"spec": 6})), true, false)
            .unwrap()["revision"]
            .as_str()
            .unwrap()
            .to_string();
        std::fs::write(&fx.path, "other").unwrap();
        let err = e.write("anything", &revision).unwrap_err();
        assert!(matches!(err, EditError::Conflict(_)), "{err}");
        assert_eq!(std::fs::read_to_string(&fx.path).unwrap(), "other");
    }

    // test_a_read_only_file_or_folder_gives_lines_to_paste
    #[test]
    fn a_read_only_file_or_folder_gives_lines_to_paste() {
        let fx = fixture("read-only");
        for what in [&fx.path, &fx.dir] {
            let mode = std::fs::metadata(what).unwrap().mode();
            std::fs::set_permissions(what, std::fs::Permissions::from_mode(mode & !0o222)).unwrap();
            let p = mock_editor(&fx, &[])
                .propose(&json!("engine"), Some(&json!({"spec": 6, "kv": null})), true, false)
                .unwrap();
            std::fs::set_permissions(what, std::fs::Permissions::from_mode(mode)).unwrap();
            assert_eq!(p["paste"].as_str(), Some("read-only"));
            assert!(p.get("revision").is_none());
            assert_eq!(p["add"].as_str(), Some("\"spec\": 6"));
            assert_eq!(
                p["changes"],
                json!([
                    {"key": "spec", "from": null, "to": 6},
                    {"key": "kv", "from": "int8", "to": null}
                ])
            );
        }
    }

    // test_a_proposal_carries_no_other_text_of_the_file
    #[test]
    fn a_proposal_carries_no_other_text_of_the_file() {
        let fx = fixture("no-other-text");
        std::fs::write(&fx.path, TEXT.replace("half of fp16", "token s3cret")).unwrap();
        let p = mock_editor(&fx, &[])
            .propose(&json!("engine"), Some(&json!({"kv": "fp8"})), true, false)
            .unwrap();
        assert!(!serde_json::to_string(&p).unwrap().contains("s3cret"));
        let p = mock_editor(&fx, &[])
            .propose(&json!("engine"), Some(&json!({"kv": "fp8", "spec": 6})), false, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("remote"));
        assert_eq!(p["add"].as_str(), Some("\"kv\": \"fp8\",\n\"spec\": 6"));
        assert!(!serde_json::to_string(&p).unwrap().contains("s3cret"));
    }

    // test_a_symlink_stays_and_its_target_changes
    #[test]
    fn a_symlink_stays_and_its_target_changes() {
        let fx = fixture("symlink");
        std::fs::create_dir(fx.dir.join("dots")).unwrap();
        let real = fx.dir.join("dots/basalt.json");
        std::fs::rename(&fx.path, &real).unwrap();
        std::os::unix::fs::symlink(&real, &fx.path).unwrap();
        save_via(&mock_editor(&fx, &[]), &json!("engine"), Some(&json!({"spec": 6})));
        assert!(std::fs::symlink_metadata(&fx.path).unwrap().file_type().is_symlink());
        assert!(std::fs::read_to_string(&real).unwrap().contains("\"spec\": 6"));
        assert_eq!(
            std::fs::read_to_string(fx.dir.join("dots/basalt.prev.json")).unwrap(),
            TEXT
        );
    }

    // test_no_config_file
    #[test]
    fn no_config_file() {
        let fx = fixture("no-config");
        std::fs::write(fx.dir.join("m.basalt"), b"").unwrap();
        let pack = fx.dir.join("m.basalt").to_string_lossy().into_owned();
        let cli = vec![
            "--model".to_string(),
            pack,
            "--engine-bin".to_string(),
            "basalt".to_string(),
        ];
        let e = ConfigEditor::new(None, cli, None);
        let p = e
            .propose(
                &json!("m"),
                Some(&json!({"gpu": [0, 1], "gpu-mode": "peer", "kv": "int8", "resident-experts": true})),
                true, false)
            .unwrap();
        assert_eq!(p["paste"].as_str(), Some("no-file"));
        assert_eq!(
            p["add"].as_str(),
            Some("--gpu 0,1 --gpu-mode peer --kv int8 --resident-experts")
        );
        let err = e
            .propose(&json!("m"), Some(&json!({"gpu": [0, 1]})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("set gpu-mode"), "{err}");
        let err = e
            .propose(&json!("m"), Some(&json!({"max-context": "lots"})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("integer"), "{err}");
        let err = e
            .propose(&json!("m"), Some(&json!({"kv": null})), true, false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("leave out"), "{err}");
        let p = e
            .propose(&json!("m"), Some(&json!({"alias": "my model"})), true, false)
            .unwrap();
        assert_eq!(p["add"].as_str(), Some("--alias 'my model'"));
        for (target, changes, remove) in [
            (json!("new"), json!({"model": "x"}), false),
            (json!("m"), json!(null), true),
        ] {
            let changes = if changes.is_null() { None } else { Some(&changes) };
            let err = e
                .propose(&target, changes, true, remove)
                .unwrap_err()
                .to_string();
            assert!(err.contains("without a config file"), "{err}");
        }
        let err = e
            .save(&json!("m"), Some(&json!({"kv": "int8"})), "x", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("without a config file"), "{err}");
    }

    // test_the_view_shows_a_saved_change_beside_the_running_settings
    #[test]
    fn the_view_shows_a_saved_change_beside_the_running_settings() {
        let fx = fixture("view");
        let e = mock_editor(&fx, &[]);
        let started = settings_view(Some(&fx.path.to_string_lossy()), &[]).unwrap();
        let v = e.view(&started);
        assert!(v.get("config_on_disk").is_none());
        save_via(&e, &json!("engine"), Some(&json!({"spec": 6})));
        let v = e.view(&started);
        assert_eq!(v["config"]["engine"]["spec"], Value::Null);
        assert_eq!(v["config_on_disk"]["engine"]["spec"], json!(6));
    }
}