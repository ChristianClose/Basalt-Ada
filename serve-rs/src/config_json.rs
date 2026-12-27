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
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("basalt_config_json_test_{name}"));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn text_without_comments_is_returned_unchanged() {
        let text = r#"{"model": "a.basalt", "version": 2}"#;
        assert_eq!(without_comments(text), text);
    }

    #[test]
    fn a_line_comment_is_blanked_and_length_is_preserved() {
        let text = "{\"a\": 1} // note\n";
        let out = without_comments(text);
        // The 7-char comment "// note" becomes 7 spaces; the newline survives.
        assert_eq!(out, "{\"a\": 1}        \n");
        assert_eq!(out.chars().count(), text.chars().count());
    }

    #[test]
    fn comment_like_text_inside_a_string_is_kept() {
        let text = r#"{"url": "http://example.com/x"}"#;
        assert_eq!(without_comments(text), text);
    }

    #[test]
    fn an_escaped_quote_does_not_end_the_string() {
        // The `//` sits inside the string, after an escaped quote, so it must not be blanked.
        let text = r#"{"a": "x\"//y"}"#;
        assert_eq!(without_comments(text), text);
    }

    #[test]
    fn an_escaped_backslash_does_not_escape_the_quote() {
        // `"a\\"` is the string `a\`; the closing quote really does close the string, so the `//`
        // after it is a comment. The comment `// c` is blanked (4 spaces); the space before it is kept.
        let text = "{\"a\": \"a\\\\\" // c\n";
        let out = without_comments(text);
        assert_eq!(out, "{\"a\": \"a\\\\\"     \n");
        assert_eq!(out.chars().count(), text.chars().count());
    }

    #[test]
    fn every_comment_line_is_blanked() {
        let text = "// first\n{\"a\": 1} // second\n// third\n";
        let out = without_comments(text);
        assert_eq!(out.chars().count(), text.chars().count());
        // Each `// ...` run is blanked in place; the space before an inline comment survives, so the
        // expected line is the kept prefix plus one space per comment character.
        let expected = format!(
            "{}\n{{\"a\": 1}} {}\n{}\n",
            " ".repeat("// first".len()),
            " ".repeat("// second".len()),
            " ".repeat("// third".len()),
        );
        assert_eq!(out, expected);
    }

    #[test]
    fn a_comment_at_the_end_without_a_newline_is_blanked_to_the_end() {
        let text = "{\"a\": 1} // tail";
        let out = without_comments(text);
        assert_eq!(out.chars().count(), text.chars().count());
        // The comment runs to the end of the input and is blanked; everything before it survives.
        let cut = text.find("//").unwrap();
        assert_eq!(out, format!("{}{}", &text[..cut], " ".repeat(text.len() - cut)));
    }

    #[test]
    fn a_single_slash_is_not_a_comment() {
        let text = "{\"a\": 1} / single\n";
        assert_eq!(without_comments(text), text);
    }

    #[test]
    fn positions_of_non_comment_characters_are_preserved() {
        // The whole point of blanking: every position still refers to the original file.
        let text = "{\"path\": \"x\"} // set the path\n\"tail\"";
        let out = without_comments(text);
        assert_eq!(out.chars().count(), text.chars().count());
        for (a, b) in text.chars().zip(out.chars()) {
            // A character either survives, or (inside the comment) becomes a space.
            assert!(a == b || b == ' ', "position diverged: {a:?} -> {b:?}");
        }
        // The comment region is exactly spaces.
        let comment_start = text.find("//").unwrap();
        assert!(out[comment_start..comment_start + 13].chars().all(|c| c == ' '));
    }

    #[test]
    fn load_reads_a_commented_config() {
        let dir = temp_dir("loads");
        let path = dir.join("c.json");
        std::fs::write(&path, "// a comment\n{\"version\": 2, \"models\": [\"a\"]}\n").unwrap();
        let value = load_config_json(&path).unwrap();
        assert_eq!(value["version"], 2);
        assert_eq!(value["models"][0], "a");
    }

    #[test]
    fn load_strips_a_leading_bom() {
        let dir = temp_dir("bom");
        let path = dir.join("c.json");
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(&BOM).unwrap();
        file.write_all(b"{\"version\": 3}").unwrap();
        let value = load_config_json(&path).unwrap();
        assert_eq!(value["version"], 3);
    }

    #[test]
    fn load_reports_invalid_json() {
        let dir = temp_dir("invalid");
        let path = dir.join("c.json");
        std::fs::write(&path, "{not json}").unwrap();
        let err = load_config_json(&path).unwrap_err();
        assert!(err.contains("invalid config"), "unexpected error: {err}");
    }

    #[test]
    fn load_reports_a_missing_file() {
        let dir = temp_dir("missing");
        let path = dir.join("nope.json");
        let err = load_config_json(&path).unwrap_err();
        assert!(err.contains("could not read"), "unexpected error: {err}");
    }
}