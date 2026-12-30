//! The JSON reader for server configuration files — a port of `serve/util/config_json.py`.
//!
//! [`without_comments`] blanks each `//` comment with spaces so every position in the result still
//! matches the original file's; `config_text.py`/`config_edit.py` map edit positions back through it.
//! This is deliberately NOT the same as `config::strip_jsonc_comments`, which *removes* comments (and
//! also strips `/* */` block comments) for config parsing, where positions do not matter and the
//! shorter result is fine.
//!
//! [`load_config_json`] is the file loader: it strips one leading UTF-8 BOM (Python's `utf-8-sig`),
//! blanks comments, and parses.

#![allow(dead_code)] // TODO(p6-config-edit): config_text.py / config_edit.py are the consumers.

use serde_json::Value;
use std::path::Path;

/// The UTF-8 byte-order mark that Python's `utf-8-sig` config reads strip from the front.
const BOM: [u8; 3] = [0xEF, 0xBB, 0xBF];
/// The line-comment opener.
const COMMENT: char = '/';
/// A JSON string delimiter.
const QUOTE: char = '"';
/// The escape character inside a JSON string.
const ESCAPE: char = '\\';
/// The line terminator a `//` comment runs to.
const NEWLINE: char = '\n';
/// The character a blanked comment is filled with.
const SPACE: &str = " ";

/// `text` with each `//` comment blanked, so every position in it is still the original file's.
///
/// Mirrors `serve/util/config_json.py::without_comments`: a comment runs from its `//` to (but not
/// past) the next newline and is replaced by one space per code point it covers, so the result has
/// the same length as the input and non-comment positions are untouched. `//` inside a JSON string
/// (and any `/* */` block comment, which this does not treat as a comment) is left alone.
pub fn without_comments(text: &str) -> String {
    if !text.contains("//") {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut parts: Vec<String> = Vec::new();
    let mut quoted = false;
    let mut start = 0usize;
    let mut i = 0usize;
    while i < chars.len() {
        if quoted && chars[i] == ESCAPE {
            // Skip the backslash and the character it escapes (e.g. `\"` must not close the string).
            i += 2;
            continue;
        }
        if chars[i] == QUOTE {
            quoted = !quoted;
        } else if !quoted && i + 1 < chars.len() && chars[i] == COMMENT && chars[i + 1] == COMMENT {
            // A `//` line comment: blank it with spaces up to (not past) the next newline.
            let end = match chars[i..].iter().position(|c| *c == NEWLINE) {
                Some(offset) => i + offset,
                None => chars.len(),
            };
            parts.push(chars[start..i].iter().copied().collect());
            parts.push(SPACE.repeat(end - i));
            start = end;
            i = end;
            continue;
        }
        i += 1;
    }
    parts.push(chars[start..].iter().copied().collect());
    parts.concat()
}

/// Read and parse a JSON config file, allowing `//` comments and one leading UTF-8 BOM.
///
/// Mirrors `serve/util/config_json.py::load_config_json` (`open(path, encoding="utf-8-sig")` then
/// `json.loads(without_comments(...))`). Relative model paths inside the config resolve against the
/// file's directory in the caller; this only produces the parsed value.
pub fn load_config_json(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("could not read {}: {e}", path.display()))?;
    let body = bytes.strip_prefix(&BOM[..]).unwrap_or(&bytes);
    let text =
        std::str::from_utf8(body).map_err(|e| format!("{} is not valid UTF-8: {e}", path.display()))?;
    let json = without_comments(text);
    serde_json::from_str(&json).map_err(|e| format!("invalid config: {e}"))
}

#[cfg(test)]
#[path = "../test/test_config_json.rs"]
mod tests;
