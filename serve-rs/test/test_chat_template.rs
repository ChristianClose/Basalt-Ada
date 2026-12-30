use super::*;

const TEMPLATE: &str = include_str!("../../serve/chat_template.jinja");
const REF: &str = include_str!("../fixtures/chat_template_ref.json");

/// Render every captured case with minijinja and diff it against the jinja2 reference.
/// Each fixture entry carries the inputs under "case" and the jinja2 outcome under
/// "render"/"error", so the same inputs drive both engines.
#[test]
fn minijinja_matches_jinja2_on_every_case() {
    let reference: Map<String, Value> =
        serde_json::from_str(REF).expect("the reference fixture parses");
    let template = ChatTemplate::new(TEMPLATE).expect("the template compiles");

    let mut names: Vec<&String> = reference.keys().collect();
    names.sort();
    assert!(!names.is_empty(), "the reference fixture is not empty");

    for name in names {
        let entry = reference.get(name).unwrap();
        let case = entry.get("case").unwrap_or_else(|| panic!("case {name}: no inputs recorded"));
        let messages = case.get("messages").cloned().unwrap_or(Value::Array(Vec::new()));
        let tools = case.get("tools").cloned();
        let mut kwargs = Map::new();
        if let Some(obj) = case.as_object() {
            for (key, value) in obj {
                if key != "messages" && key != "tools" {
                    kwargs.insert(key.clone(), value.clone());
                }
            }
        }

        let expected_ok = entry.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
        let rendered = template.render(&messages, tools.as_ref(), true, &kwargs);

        if expected_ok {
            let expected = entry.get("render").and_then(|v| v.as_str()).unwrap_or("");
            let got = rendered.unwrap_or_else(|e| panic!("case {name}: render failed: {e}"));
            assert_eq!(got, expected, "case {name}: rendered text differs from jinja2");
        } else {
            let expected_err = entry.get("error").and_then(|v| v.as_str()).unwrap_or("");
            // Python records "TemplateRequestError: <message>"; strip the type name.
            let expected_message =
                expected_err.strip_prefix("TemplateRequestError: ").unwrap_or(expected_err);
            let got = rendered.expect_err(&format!("case {name}: expected a refusal"));
            assert_eq!(got.message, expected_message, "case {name}: refusal message differs");
        }
    }
}

/// The startswith/endswith callback the templates rely on (chat_template.jinja's
/// tool_response detection), pinned directly: a matching pair, a non-matching pair, and
/// an unknown method still failing like Python's AttributeError.
#[test]
fn the_python_string_methods_the_template_needs_work() {
    let t = ChatTemplate::new(
        "{{ '<tool_response>x</tool_response>'.startswith('<tool_response>') }}|{{ \
             '<tool_response>x</tool_response>'.endswith('</tool_response>') }}|{{ \
             'abc'.startswith('z') }}|{{ 'abc'.endswith('z') }}",
    )
    .expect("compiles");
    let out = t
        .render(&serde_json::json!([]), None, true, &Map::new())
        .expect("renders");
    assert_eq!(out, "True|True|False|False"); // Jinja2 renders Python bools this way

    // An unknown method still fails the render, naming the missing method — the
    // minijinja counterpart of Python's AttributeError.
    let t = ChatTemplate::new("{{ 'abc'.nosuchmethod('x') }}").expect("compiles");
    let err = t
        .render(&serde_json::json!([]), None, true, &Map::new())
        .expect_err("the unknown method fails");
    assert!(
        err.message.contains("nosuchmethod"),
        "the error names the missing method: {}",
        err.message
    );
}

/// `tojson`'s writer is `json.dumps`: the compact default, `sort_keys`, custom `separators`
/// and `indent` pretty-printing, each pinned against the Python output it reproduces.
#[test]
fn the_tojson_writer_reproduces_json_dumps() {
    let dump = |v: &Value,
                ensure_ascii: bool,
                indent: Option<i64>,
                item: &str,
                key: &str,
                sort: bool| {
        let mut out = String::new();
        dumps_into(&mut out, v, ensure_ascii, indent, item, key, sort, 0);
        out
    };

    // The compact default — what the bare `| tojson` and `qwen4::py_json_dump` produce.
    let v = serde_json::json!({"b": 1, "a": [1, 2], "c": null});
    assert_eq!(
        dump(&v, false, None, ", ", ": ", false),
        "{\"b\": 1, \"a\": [1, 2], \"c\": null}"
    );

    // sort_keys orders object keys (INKLING2).
    let v = serde_json::json!({"b": 1, "a": 2, "c": 3});
    assert_eq!(dump(&v, false, None, ", ", ": ", true), "{\"a\": 2, \"b\": 1, \"c\": 3}");

    // Custom separators (INKLING2's `separators=(",", ":")`).
    let v = serde_json::json!({"b": 1, "a": [1, 2]});
    assert_eq!(dump(&v, false, None, ",", ":", false), "{\"b\":1,\"a\":[1,2]}");

    // indent pretty-prints; an empty container stays on one line.
    let v = serde_json::json!({"a": 1, "b": [1, 2]});
    assert_eq!(
        dump(&v, false, Some(2), ",", ": ", false),
        "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ]\n}"
    );
    let v = serde_json::json!({"a": []});
    assert_eq!(dump(&v, false, Some(2), ",", ": ", false), "{\n  \"a\": []\n}");
}

/// `ensure_ascii` escaping: non-ASCII becomes `\uXXXX` (a surrogate pair above the BMP),
/// control characters too, and without it the characters stay UTF-8 — Python's
/// `json.dumps(..., ensure_ascii=…)`.
#[test]
fn the_tojson_string_escaping_matches_python() {
    assert_eq!(dumps_string("\u{e9}\u{1f600}", true), "\"\\u00e9\\ud83d\\ude00\"");
    assert_eq!(dumps_string("\u{e9}\u{1f600}", false), "\"\u{e9}\u{1f600}\"");
    assert_eq!(dumps_string("a\u{0}b\u{1f}c", true), "\"a\\u0000b\\u001fc\"");
    assert_eq!(dumps_string("a\"b\\c\nd", true), "\"a\\\"b\\\\c\\nd\"");
}

/// The `tojson` filter itself: its keyword arguments are read off the call and reach
/// `json.dumps` — verified end to end through a render, the way a template invokes it.
#[test]
fn the_tojson_filter_reads_its_keyword_arguments() {
    let mut kwargs = Map::new();
    kwargs.insert("val".to_string(), serde_json::json!({"b": 1, "a": 2}));
    let t = ChatTemplate::new("{{ val | tojson(sort_keys=true) }}|{{ val | tojson }}")
        .expect("compiles");
    let out = t
        .render(&serde_json::json!([]), None, true, &kwargs)
        .expect("renders");
    // sort_keys orders the keys; the bare filter keeps insertion order (b, a).
    assert_eq!(out, "{\"a\": 2, \"b\": 1}|{\"b\": 1, \"a\": 2}");
}
