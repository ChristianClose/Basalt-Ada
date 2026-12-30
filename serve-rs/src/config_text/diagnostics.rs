#[allow(unused_imports)]
use super::*;

// ---- what is wrong, and where ----

/// `SYNTAX` in `serve/config_text.py`: the JSON reader's words, for a person.
pub(super) fn syntax_msg(msg: &str) -> &str {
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
pub(super) fn count_nl(text: &str, stop: usize) -> usize {
    text.chars().take(stop).filter(|c| *c == '\n').count()
}

pub(super) fn is_json_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r')
}

pub(super) fn skip_json_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && is_json_space(chars[i]) {
        i += 1;
    }
    i
}

/// The string opening at `at`, as CPython's scanner reads it: the index after its closing quote,
/// or its error.
pub(super) fn scan_json_string(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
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
pub(super) fn scan_json_number(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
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
pub(super) fn scan_json_literal(chars: &[char], at: usize, word: &str) -> Result<usize, (String, usize)> {
    let len = word.chars().count();
    if chars.iter().skip(at).take(len).copied().eq(word.chars()) {
        Ok(at + len)
    } else {
        Err(("Expecting value".to_string(), at))
    }
}

pub(super) fn scan_json_value(chars: &[char], mut i: usize) -> Result<usize, (String, usize)> {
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

pub(super) fn scan_json_object(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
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

pub(super) fn scan_json_array(chars: &[char], at: usize) -> Result<usize, (String, usize)> {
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
pub(super) fn json_error(blank: &str) -> (String, usize) {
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
    pub(super) twice: Vec<(usize, String)>,
    /// "server", "engine", "models[0]" -> (its line, {key as written: line}).
    pub(super) blocks: IndexMap<String, (usize, IndexMap<String, usize>)>,
}

/// `_Lines.line`: the line `at` stands on, from 1.
pub(super) fn line_at(blank: &str, at: usize) -> usize {
    blank.chars().take(at).filter(|c| *c == '\n').count() + 1
}

/// `_Lines._add`: one block's line and the line of each key it sets, and the keys a block already
/// sets.
pub(super) fn add_block(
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
pub(super) static WORDS: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[a-z][\w-]+").unwrap());

impl Lines {
    pub(super) fn new(text: &str) -> Self {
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
    pub(super) fn find(&self, path: Option<&str>, message: &str) -> usize {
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
pub(super) fn keys_for(block: &str) -> Vec<String> {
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

pub(super) fn in_server_flags(name: &str) -> bool {
    flag_table::load().get("server").is_some_and(|table| table.contains_key(name))
}

pub(super) fn in_engine_flags(name: &str) -> bool {
    flag_table::load().get("engine").is_some_and(|table| table.contains_key(name))
}

/// `unknown` in `serve/config_text.py`: {place: words} of every key that no flag has, with the
/// closest one its block takes.
pub(super) fn unknown(lines: &Lines) -> IndexMap<String, String> {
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
pub(super) type ByHand = IndexMap<(String, String, String), usize>;

/// `json.dumps` as Python's does, for the counter keys: the same separators and the same escaping.
pub(super) fn py_dumps(value: &Value) -> String {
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

pub(super) fn py_number(n: &serde_json::Number) -> String {
    if let Some(i) = n.as_i64() {
        i.to_string()
    } else if let Some(u) = n.as_u64() {
        u.to_string()
    } else {
        py_float(n.as_f64().unwrap_or(0.0))
    }
}

pub(super) fn py_json_string(text: &str) -> String {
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

pub(super) fn py_float(f: f64) -> String {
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
pub(super) fn counter_over(a: &ByHand, b: &ByHand) -> ByHand {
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
pub(super) fn by_hand(text: &str) -> ByHand {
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

