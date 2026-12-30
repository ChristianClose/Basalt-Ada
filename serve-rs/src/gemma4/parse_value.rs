#[allow(unused_imports)]
use super::*;

// ─── the dialect's tokens (mirrors of the Python module's constants) ─────────────────────────

pub const BOS: &str = "<bos>";
pub const CHANNEL: &str = "<|channel>";
pub const THOUGHT: &str = "<|channel>thought";
/// What opens the model's thinking.
pub const HEAD: &str = "<|channel>thought\n";
pub const CLOSE: &str = "<channel|>";
pub const CALL: &str = "<|tool_call>";
pub const CALL_END: &str = "<tool_call|>";
/// Wraps a string value.
pub const QUOTE: &str = "<|\"|>";
pub const END_TURN: &str = "<turn|>";
pub const EOS: &str = "<eos>";
pub const RESPONSE: &str = "<|tool_response>";
pub const IMAGE: &str = "<|image>";
pub const IMAGE_PAD: &str = "<|image|>";
pub const IMAGE_END: &str = "<image|>";
/// The dialect's own tokens, each marked from [`MARK0`] in this order while a message is rendered.
pub const OWN_TOKENS: &[&str] = &[
    BOS,
    EOS,
    "<pad>",
    "<|turn>",
    END_TURN,
    "<|think|>",
    CHANNEL,
    CLOSE,
    "<|tool>",
    "<tool|>",
    CALL,
    CALL_END,
    RESPONSE,
    "<tool_response|>",
    QUOTE,
    IMAGE,
    IMAGE_PAD,
    IMAGE_END,
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|video|>",
];
/// The marks of the dialect's own tokens while a message is rendered.
pub const MARK0: u32 = 0xF2500;

/// Python's `_NUMBER` — a bare number (the whole value must match).
pub(super) fn number_re() -> &'static Regex {
    pub(super) static NUMBER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?").unwrap());
    &NUMBER
}

pub(super) fn is_number(raw: &str) -> bool {
    number_re().find(raw).is_some_and(|m| m.as_str() == raw)
}

/// Python's `_encode_json_str` (`json.encoder.encode_basestring`, i.e. `json.dumps(text, ensure_ascii=False)`).
pub(super) fn encode_json_str(text: &str) -> String {
    serde_json::to_string(text).unwrap_or_else(|_| format!("\"{text}\""))
}

/// The escaped interior of [`encode_json_str`] — its text between the surrounding quotes.
pub(super) fn escaped_inner(text: &str) -> String {
    let encoded = encode_json_str(text);
    encoded[1..encoded.len() - 1].to_string()
}

/// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`: compact JSON, non-ASCII passed through.
pub(super) fn compact_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => encode_json_str(s),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(compact_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, v)| format!("{}:{}", encode_json_str(k), compact_json(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// Python's `_colon`: the index of the `:` ending the bare key at `s[i:]`, or `None` while it may still arrive; a
/// key holds none of the structure characters, so one before the colon is an error.
pub(super) fn colon_fn(s: &str, i: usize) -> Result<Option<usize>, String> {
    let bytes = s.as_bytes();
    let mut j = i;
    while j < bytes.len() {
        match bytes[j] {
            b':' => return Ok(Some(j)),
            b',' | b'{' | b'}' | b'[' | b']' => {
                return Err("an object key is not followed by :".to_string())
            }
            _ => j += 1,
        }
    }
    Ok(None)
}

/// Python's `_skip_ws`.
pub(super) fn skip_ws(s: &str, mut i: usize) -> usize {
    loop {
        match s[i..].chars().next() {
            Some(c) if c.is_whitespace() => i += c.len_utf8(),
            _ => return i,
        }
    }
}

/// Python's `_json_str`: parse the JSON double-quoted string at `s[i]`, returning `(value, end)` or `None` while it
/// is incomplete; text that cannot be a string is an error.
pub(super) fn json_str(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let bytes = s.as_bytes();
    debug_assert!(i < bytes.len() && bytes[i] == b'"');
    let mut j = i + 1;
    loop {
        if j >= bytes.len() {
            return Ok(None); // unterminated
        }
        match bytes[j] {
            b'"' => {
                let text = &s[i..=j];
                return match serde_json::from_str::<Value>(text) {
                    Ok(v) => Ok(Some((v, j + 1))),
                    Err(e) => Err(format!("invalid JSON string: {e}")),
                };
            }
            b'\\' => {
                if j + 1 >= bytes.len() {
                    return Ok(None); // an escape with no character after the backslash yet
                }
                match bytes[j + 1] {
                    b'u' => {
                        // Four hex digits must follow; fewer before the end waits, a non-hex is invalid.
                        let mut k = j + 2;
                        while k < j + 6 {
                            if k >= bytes.len() {
                                return Ok(None);
                            }
                            if !bytes[k].is_ascii_hexdigit() {
                                return Err("invalid JSON string: Invalid \\uXXXX escape".to_string());
                            }
                            k += 1;
                        }
                        j += 6;
                    }
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => j += 2,
                    _ => {
                        return Err(format!(
                            "invalid JSON string: invalid escape \\{}",
                            bytes[j + 1] as char
                        ));
                    }
                }
            }
            _ => j += 1,
        }
    }
}

/// Python's `_value`: the `(value, end)` of the value written at `s[i:]`, or `None` while the text may still grow
/// into one. A bare value ends before the `,`, `}` or `]` that follows it. Text that cannot be a value is an error.
pub(super) fn value(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let i = skip_ws(s, i);
    if i >= s.len() {
        return Ok(None);
    }
    if s[i..].starts_with(QUOTE) {
        let search_from = i + QUOTE.len();
        return match s[search_from..].find(QUOTE) {
            None => Ok(None),
            Some(rel) => {
                let j = search_from + rel;
                Ok(Some((
                    Value::String(s[i + QUOTE.len()..j].to_string()),
                    j + QUOTE.len(),
                )))
            }
        };
    }
    let c = s[i..].chars().next().unwrap();
    if c == '"' {
        return json_str(s, i);
    }
    if c == '[' {
        return array(s, i);
    }
    if c == '{' {
        return object(s, i);
    }
    bare(s, i)
}

/// The `[...]` branch of [`value`].
pub(super) fn array(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut pos = i + 1;
    let mut items: Vec<Value> = Vec::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ']' {
            return Ok(Some((Value::Array(items), pos + 1)));
        }
        let r = match value(s, pos)? {
            None => return Ok(None),
            Some(r) => r,
        };
        items.push(r.0);
        pos = skip_ws(s, r.1);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ',' {
            pos += 1;
        } else if c != ']' {
            return Err("an array item is followed by neither , nor ]".to_string());
        }
    }
}

/// The `{...}` branch of [`value`].
pub(super) fn object(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut pos = i + 1;
    let mut obj = Map::new();
    loop {
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == '}' {
            return Ok(Some((Value::Object(obj), pos + 1)));
        }
        let key: String;
        if s[pos..].starts_with(QUOTE) {
            let search_from = pos + QUOTE.len();
            let j = match s[search_from..].find(QUOTE) {
                None => return Ok(None),
                Some(rel) => search_from + rel,
            };
            key = s[pos + QUOTE.len()..j].to_string();
            pos = j + QUOTE.len();
        } else if c == '"' {
            let r = match json_str(s, pos)? {
                None => return Ok(None),
                Some(r) => r,
            };
            key = match &r.0 {
                Value::String(st) => st.clone(),
                other => crate::qwen4::py_json_dump(other),
            };
            pos = r.1;
        } else {
            let j = match colon_fn(s, pos)? {
                None => return Ok(None),
                Some(j) => j,
            };
            key = s[pos..j].trim().to_string();
            pos = j;
        }
        pos = skip_ws(s, pos);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c != ':' {
            return Err("an object key is not followed by :".to_string());
        }
        let r = match value(s, pos + 1)? {
            None => return Ok(None),
            Some(r) => r,
        };
        obj.insert(key, r.0);
        pos = skip_ws(s, r.1);
        if pos >= s.len() {
            return Ok(None);
        }
        let c = s[pos..].chars().next().unwrap();
        if c == ',' {
            pos += 1;
        } else if c != '}' {
            return Err("an object value is followed by neither , nor }".to_string());
        }
    }
}

/// The bare-value branch of [`value`]: a number, `true`, `false` or `null`.
pub(super) fn bare(s: &str, i: usize) -> Result<Option<(Value, usize)>, String> {
    let mut ends: Vec<usize> = Vec::new();
    for c in [',', '}', ']'] {
        if let Some(rel) = s[i..].find(c) {
            ends.push(i + rel);
        }
    }
    if ends.is_empty() {
        return Ok(None);
    }
    let end = *ends.iter().min().unwrap();
    let raw = s[i..end].trim();
    match raw {
        "true" => return Ok(Some((Value::Bool(true), end))),
        "false" => return Ok(Some((Value::Bool(false), end))),
        "null" => return Ok(Some((Value::Null, end))),
        _ => {}
    }
    if is_number(raw) {
        let value = if raw.contains(['.', 'e', 'E']) {
            let f: f64 = raw
                .parse()
                .map_err(|_| format!("{} is no value", py_repr(&Value::String(raw.to_string()))))?;
            match serde_json::Number::from_f64(f) {
                Some(n) => Value::Number(n),
                None => {
                    return Err(format!(
                        "{} is no value",
                        py_repr(&Value::String(raw.to_string()))
                    ))
                }
            }
        } else {
            let n: i64 = raw
                .parse()
                .map_err(|_| format!("{} is no value", py_repr(&Value::String(raw.to_string()))))?;
            Value::Number(n.into())
        };
        return Ok(Some((value, end)));
    }
    Err(format!("{} is no value", py_repr(&Value::String(raw.to_string()))))
}

// ─── the incremental parser ──────────────────────────────────────────────────────────────────
