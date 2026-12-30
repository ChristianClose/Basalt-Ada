#[allow(unused_imports)]
use super::*;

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
pub(super) fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\r' | '\u{0c}' | '\u{0b}')
}

/// The index of the first character at or after `i` that is not whitespace.
pub(super) fn skip_ws(chars: &[char], mut i: usize) -> usize {
    while i < chars.len() && is_space(chars[i]) {
        i += 1;
    }
    i
}

/// The JSON string starting at `chars[start] == '"'`: its decoded value and the index just past the
/// closing quote.
pub(super) fn decode_string(chars: &[char], start: usize) -> (String, usize) {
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
pub(super) fn scan_number(chars: &[char], mut i: usize) -> usize {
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
pub(super) fn decode_value(chars: &[char], i: usize) -> usize {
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
pub(super) fn scan_object(chars: &[char], mut i: usize) -> usize {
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
pub(super) fn scan_array(chars: &[char], mut i: usize) -> usize {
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

