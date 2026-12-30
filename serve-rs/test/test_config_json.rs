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
