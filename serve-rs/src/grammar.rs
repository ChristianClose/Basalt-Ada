//! The `grammar` key of an engine request: what the engine builds its constraint from.
//!
//! Port of `serve/api/grammar.py`. Sent only for a request with tools or a JSON response format, and
//! only when the server option is on or the request sets `strict: true` on the schema or on a tool
//! function. A JSON format with tools offered (tool_choice auto) holds the answer to tool calls or the
//! JSON value; a forced call keeps the tools grammar alone.
//!
//! Everything here is pure logic — no engine, no I/O — so it is unit-tested against the fixtures that
//! pin `serve/api/grammar.py` (`serve/tests/test_grammar.py`: the `GrammarSpec` and `Wire` classes).
//! The engine-word emission (` grammar=<JSON>` on the GENT line) and the `enabled` config option are
//! wired by the caller; this module only builds the spec and renders the wire keys.

use serde_json::{json, Value};

use crate::qwen4::is_truthy;
use crate::tool_calls::{tool_choice_of, ToolChoiceKind};

/// In the request dict handed to the engine.
pub const REQUEST_KEY: &str = "_grammar";
/// Token count of the original prompt when generated or forced tokens follow it.
pub const GPROMPT_KEY: &str = "_gprompt";
/// Nested `( ... )` groups a request's own GBNF may hold; the engine parses them by recursion.
pub const GBNF_MAX_GROUP_DEPTH: usize = 100;

/// True when a tool list (any API shape, namespaces included) or a schema spec has `strict: true`.
///
/// Mirrors `_strict` in `serve/api/grammar.py`: a present `"strict"` member that is literally `true`
/// (not truthy), recursing into a `"function"` object and a nested `"tools"` list.
pub fn strict(value: &Value) -> bool {
    match value {
        Value::Object(obj) => {
            if obj.get("strict") == Some(&Value::Bool(true)) {
                return true;
            }
            if let Some(fn_val) = obj.get("function").filter(|v| !v.is_null()) {
                if strict(fn_val) {
                    return true;
                }
            }
            match obj.get("tools").filter(|v| !v.is_null()) {
                Some(nested) => strict(nested),
                None => false,
            }
        }
        Value::Array(items) => items.iter().any(strict),
        _ => false,
    }
}

/// A tool in the OpenAI function-object shape, opening non-strict `parameters` without mutating `tool`.
///
/// Mirrors `_as_function` in `serve/api/grammar.py`. A wrapped tool (`{"type":"function","function":{…}}`)
/// keeps its other members and has its `"function"` replaced in place; a bare tool is wrapped under a
/// fresh `{"type":"function","function":…}`. A non-strict function whose `parameters` are missing or
/// lack `additionalProperties` gets `additionalProperties: true` added.
pub fn as_function(tool: &Value) -> Value {
    let fn_obj = tool.get("function");
    let wrapped = tool.get("type").and_then(Value::as_str) == Some("function")
        && fn_obj.map_or(false, |f| f.is_object());
    let fn_val: &Value = if wrapped { fn_obj.unwrap() } else { tool };
    let Some(fn_map) = fn_val.as_object() else {
        // Defensive: a non-object function is passed through unchanged.
        return place_function(tool, fn_val, wrapped);
    };
    // `if not fn.get("strict")`: enter when strict is absent or falsy.
    let strict_truthy = fn_map.get("strict").map(is_truthy).unwrap_or(false);
    if !strict_truthy {
        match fn_map.get("parameters") {
            // `parameters` missing entirely: open it with `additionalProperties: true`.
            None => {
                let mut new_fn = fn_map.clone();
                new_fn.insert("parameters".into(), json!({ "additionalProperties": true }));
                return place_function(tool, &Value::Object(new_fn), wrapped);
            }
            // `parameters` present, an object, and closed: open it.
            Some(p) if p.is_object() && !p.as_object().unwrap().contains_key("additionalProperties") => {
                let mut new_params = p.as_object().unwrap().clone();
                new_params.insert("additionalProperties".into(), json!(true));
                let mut new_fn = fn_map.clone();
                new_fn.insert("parameters".into(), Value::Object(new_params));
                return place_function(tool, &Value::Object(new_fn), wrapped);
            }
            _ => {}
        }
    }
    place_function(tool, fn_val, wrapped)
}

/// `{**tool, "function": fn}` when the tool was already wrapped (other members and key order kept),
/// else `{"type": "function", "function": fn}`.
fn place_function(tool: &Value, fn_val: &Value, wrapped: bool) -> Value {
    if wrapped {
        let mut out = tool.as_object().cloned().unwrap_or_default();
        out.insert("function".into(), fn_val.clone());
        Value::Object(out)
    } else {
        json!({ "type": "function", "function": fn_val })
    }
}

/// The `grammar` value for a request, or None.
///
/// Mirrors `grammar_spec` in `serve/api/grammar.py`. `tools` are the tools offered (None when there are
/// none or tool_choice is none); `raw_tools` are the request's tools as received, for the strict check;
/// `response_format` is the chat path's shape. `parallel` false (`parallel_tool_calls: false`) limits a
/// reply to one call and says `"parallel": false` in the spec. An invalid `tool_choice` is an error, and
/// an active `json_schema` format with no `schema` member is the `'schema'` KeyError.
pub fn grammar_spec(
    enabled: bool,
    tools: Option<&[Value]>,
    tool_choice: Option<&Value>,
    raw_tools: Option<&Value>,
    response_format: Option<&Value>,
    parallel: bool,
) -> Result<Option<Value>, String> {
    let mut answer: Option<Value> = None;
    let kind = response_format.and_then(|rf| rf.get("type")).and_then(Value::as_str);
    if kind == Some("json_schema") {
        let spec = response_format
            .unwrap()
            .get("json_schema")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!({}));
        let spec_strict = spec.get("strict") == Some(&Value::Bool(true));
        if enabled || spec_strict {
            // `spec["schema"]`: a missing schema is the KeyError, before any tool_choice validation.
            let schema = spec.get("schema").ok_or_else(|| "'schema'".to_string())?;
            answer = Some(json!({ "kind": "json_schema", "schema": schema }));
        }
    } else if kind == Some("json_object") && enabled {
        answer = Some(json!({ "kind": "json_object" }));
    }

    // `if not tools: return answer`
    if tools.map_or(true, |t| t.is_empty()) {
        return Ok(answer);
    }
    let tools_slice: &[Value] = tools.unwrap();

    let tc_value = tool_choice.cloned().unwrap_or(Value::Null);
    let (kind_tc, forced_name) = tool_choice_of(&tc_value)?;
    let use_answer = answer.is_some() && kind_tc == ToolChoiceKind::Auto;
    if !use_answer && !enabled && !strict(raw_tools.unwrap_or(&Value::Null)) {
        return Ok(None);
    }

    let calls: Vec<Value> = tools_slice.iter().map(as_function).collect();
    if use_answer {
        // `dict(answer, tools=calls, **({} if parallel else {"parallel": False}))`
        let mut spec = answer.unwrap();
        spec.as_object_mut().unwrap().insert("tools".into(), Value::Array(calls));
        if !parallel {
            spec.as_object_mut().unwrap().insert("parallel".into(), json!(false));
        }
        return Ok(Some(spec));
    }

    // `tc = "auto" if tool_choice is None else tool_choice`
    let tc: Value = tool_choice.cloned().unwrap_or_else(|| json!("auto"));
    let tc = if kind_tc == ToolChoiceKind::Named
        && tool_choice.map_or(false, |t| t.is_object() && is_truthy(t.get("namespace").unwrap_or(&Value::Null)))
    {
        // A namespaced named choice flattens to the dotted name for the grammar.
        json!({ "type": "function", "function": { "name": forced_name } })
    } else {
        tc
    };
    let mut spec = json!({ "kind": "tools", "tools": calls, "tool_choice": tc });
    if !parallel {
        spec.as_object_mut().unwrap().insert("parallel".into(), json!(false));
    }
    Ok(Some(spec))
}

/// The deepest nesting of `( ... )` groups in a GBNF text, read as the engine's parser reads it: a
/// `"string"`, a `[class]` and a `<token>` hold no groups (a backslash escapes the next character in
/// the first two), and `#` starts a comment. Mirrors `gbnf_group_depth` in `serve/api/grammar.py`.
pub fn gbnf_group_depth(text: &str) -> usize {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut depth: usize = 0;
    let mut deepest: usize = 0;
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c == '#' {
            while i < n && chars[i] != '\r' && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        let end = match c {
            '"' => Some('"'),
            '[' => Some(']'),
            '<' => Some('>'),
            _ => None,
        };
        if let Some(end) = end {
            i += 1;
            while i < n && chars[i] != end {
                // A backslash escapes the next character inside a string or class, but not in <token>.
                i += if chars[i] == '\\' && c != '<' { 2 } else { 1 };
            }
            i += 1;
            continue;
        }
        if c == '(' {
            depth += 1;
            deepest = deepest.max(depth);
        } else if c == ')' && depth > 0 {
            depth -= 1;
        }
        i += 1;
    }
    deepest
}

/// True when `response_format` asks for JSON output but the request would get no grammar key.
/// Mirrors `unenforced` in `serve/api/grammar.py`.
pub fn unenforced(enabled: bool, response_format: Option<&Value>) -> bool {
    let kind = response_format.and_then(|rf| rf.get("type")).and_then(Value::as_str);
    if !matches!(kind, Some("json_schema") | Some("json_object")) {
        return false;
    }
    // `grammar_spec(enabled, None, None, None, response_format) is None`
    grammar_spec(enabled, None, None, None, response_format, true)
        .map(|spec| spec.is_none())
        .unwrap_or(false)
}

/// The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema) as the engine's grammar
/// request, its `think` left to the caller; `None` when the request has neither. Mirrors
/// `_request_grammar` in `serve/handler_raw.py`. `gbnf_on` is the server's `--gbnf-grammar` option
/// (already ANDed with the engine's grammar support, as `service_core.py` does).
pub fn request_grammar(
    text: Option<&Value>,
    schema: Option<&Value>,
    gbnf_on: bool,
) -> Result<Option<Value>, String> {
    if text.is_none() && schema.is_none() {
        return Ok(None);
    }
    if !gbnf_on {
        return Err("grammar, grammar_schema: start the server with --gbnf-grammar on".to_string());
    }
    if let Some(text) = text {
        let Some(text) = text.as_str() else {
            return Err("grammar: a GBNF string".to_string());
        };
        if text.trim().is_empty() {
            return Err("grammar: a GBNF string".to_string());
        }
        if gbnf_group_depth(text) > GBNF_MAX_GROUP_DEPTH {
            return Err(format!(
                "grammar: groups nested more than {GBNF_MAX_GROUP_DEPTH} deep"
            ));
        }
        return Ok(Some(json!({ "kind": "gbnf", "bnf": text })));
    }
    // `text` is None here, so `schema` is not: a string is parsed, and only an object is a schema.
    let parsed = match schema {
        Some(Value::String(text)) => serde_json::from_str(text)
            .map_err(|_| "grammar_schema: a JSON object, or a string holding one".to_string())?,
        Some(value) => value.clone(),
        None => Value::Null,
    };
    if !parsed.is_object() {
        return Err("grammar_schema: a JSON object, or a string holding one".to_string());
    }
    Ok(Some(json!({ "kind": "json_schema", "schema": parsed })))
}

/// A request's grammar for the engine: its own `grammar` / `grammar_schema` when it has one, in place of
/// what its response format asks for; else `own`, the grammar its tools and response format ask for. A
/// request cannot hold tools and a grammar of its own. Mirrors `_explicit_grammar` in
/// `serve/handler_raw.py`; `has_tools` is whether the request's tools (after `tool_choice`) are offered.
pub fn explicit_grammar(
    explicit: Option<Value>,
    own: Option<&Value>,
    has_tools: bool,
) -> Result<Option<Value>, String> {
    let Some(explicit) = explicit else {
        return Ok(own.cloned());
    };
    let own_is_tools = own
        .and_then(|own| own.get("kind"))
        .and_then(Value::as_str)
        == Some("tools");
    if has_tools || own_is_tools {
        return Err(
            "grammar, grammar_schema: a request cannot hold both tools and a grammar".to_string()
        );
    }
    Ok(Some(explicit))
}

/// The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces).
/// Mirrors `engine_key` in `serve/api/grammar.py`.
pub fn engine_key(spec: Option<&Value>) -> String {
    let Some(spec) = spec else {
        return String::new();
    };
    let text = compact_ascii_json(spec);
    format!(" grammar={}", text.replace(' ', "\\u0020"))
}

/// The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt.
/// Mirrors `gprompt_key` in `serve/api/grammar.py`.
pub fn gprompt_key(gprompt: Option<i64>) -> String {
    match gprompt {
        Some(g) if g > 0 => format!(" gprompt={g}"),
        _ => String::new(),
    }
}

/// `json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))`: compact, no space
/// between tokens, non-ASCII escaped to `\uXXXX` (surrogate pairs above the BMP).
fn compact_ascii_json(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            out.push_str(&escape_ascii_string(s));
            out.push('"');
            out
        }
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(compact_ascii_json).collect();
            format!("[{}]", parts.join(","))
        }
        Value::Object(obj) => {
            let parts: Vec<String> = obj
                .iter()
                .map(|(k, v)| format!("{}:{}", quote_ascii_key(k), compact_ascii_json(v)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

fn quote_ascii_key(key: &str) -> String {
    let mut out = String::with_capacity(key.len() + 2);
    out.push('"');
    out.push_str(&escape_ascii_string(key));
    out.push('"');
    out
}

/// Python `ensure_ascii` string escaping: `"`/`\` and the short control escapes, `\u00XX` for other
/// control characters and for every character at or above 0x7F (BMP as `\uXXXX`, above as a pair).
fn escape_ascii_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        let cp = c as u32;
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ if cp < 0x20 => out.push_str(&format!("\\u{:04x}", cp)),
            _ if cp <= 0x7e => out.push(c),
            _ if cp <= 0xffff => out.push_str(&format!("\\u{:04x}", cp)),
            _ => {
                let x = cp - 0x1_0000;
                let hi = 0xd800 + (x >> 10);
                let lo = 0xdc00 + (x & 0x3ff);
                out.push_str(&format!("\\u{:04x}\\u{:04x}", hi, lo));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Order-dependent JSON string (serde_json keeps insertion order), mirroring a `json.dumps`
    /// comparison of two specs.
    fn js(value: &Value) -> String {
        serde_json::to_string(value).expect("serialize")
    }

    fn fn_obj() -> Value {
        json!({
            "name": "get_weather",
            "description": "weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
        })
    }
    fn tool() -> Value {
        json!({ "type": "function", "function": fn_obj() })
    }
    fn tool_additional() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "weather",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "additionalProperties": true
                }
            }
        })
    }
    fn strict_tool() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                "strict": true
            }
        })
    }
    fn schema() -> Value {
        json!({ "type": "object", "properties": { "a": { "type": "integer" } } })
    }
    fn json_schema_format(strict: bool) -> Value {
        let mut spec = json!({ "name": "s", "schema": schema() });
        if strict {
            spec.as_object_mut().unwrap().insert("strict".into(), json!(true));
        }
        json!({ "type": "json_schema", "json_schema": spec })
    }

    // ---- strict (_strict) ----------------------------------------------------

    #[test]
    fn strict_detects_strict_true_at_every_shape() {
        // A literal `strict: true` at each shape: top level, a wrapped function, a flat tool, a
        // nested "tools" list, and an element of an array.
        assert!(strict(&json!({ "strict": true })));
        assert!(strict(&strict_tool()));
        assert!(strict(&json!({ "name": "t", "strict": true })));
        assert!(strict(&json!({ "tools": [{ "name": "t", "strict": true }] })));
        assert!(strict(&json!([strict_tool(), json!({ "name": "x" })])));
        // Not strict: absent, false, or a non-boolean truthy.
        assert!(!strict(&tool()));
        assert!(!strict(&json!({ "strict": false })));
        assert!(!strict(&json!({ "strict": "true" })));
        assert!(!strict(&json!({ "strict": 1 })));
        assert!(!strict(&json!({ "name": "t" })));
        assert!(!strict(&Value::Null));
        assert!(!strict(&json!("strict")));
    }

    // ---- as_function (_as_function) ------------------------------------------

    #[test]
    fn as_function_opens_non_strict_parameters() {
        // A wrapped tool keeps its other members; parameters gain additionalProperties.
        let opened = as_function(&tool());
        assert_eq!(js(&opened), js(&tool_additional()));
        // A strict wrapped tool is returned unchanged.
        assert_eq!(js(&as_function(&strict_tool())), js(&strict_tool()));
        // A bare tool is wrapped under a fresh function object.
        let bare = json!({ "name": "t", "parameters": { "type": "object" } });
        let want = json!({
            "type": "function",
            "function": { "name": "t", "parameters": { "type": "object", "additionalProperties": true } }
        });
        assert_eq!(js(&as_function(&bare)), js(&want));
        // A bare tool with no parameters gets an opened empty parameters object.
        let no_params = json!({ "name": "t" });
        let want_np = json!({ "type": "function", "function": { "name": "t", "parameters": { "additionalProperties": true } } });
        assert_eq!(js(&as_function(&no_params)), js(&want_np));
        // A bare strict tool with no parameters is only wrapped.
        let strict_np = json!({ "name": "t", "strict": true });
        let want_sn = json!({ "type": "function", "function": { "name": "t", "strict": true } });
        assert_eq!(js(&as_function(&strict_np)), js(&want_sn));
        // A null parameters member is left as-is (present but not an object).
        let null_params = json!({ "name": "t", "parameters": Value::Null });
        let want_null = json!({ "type": "function", "function": { "name": "t", "parameters": Value::Null } });
        assert_eq!(js(&as_function(&null_params)), js(&want_null));
        // An already-open parameters object is kept.
        let open = json!({ "name": "t", "parameters": { "type": "object", "additionalProperties": true } });
        let want_open = json!({ "type": "function", "function": { "name": "t", "parameters": { "type": "object", "additionalProperties": true } } });
        assert_eq!(js(&as_function(&open)), js(&want_open));
    }

    #[test]
    fn as_function_keeps_extra_members_and_key_order() {
        // test_input_tools_are_never_mutated: a wrapped tool with an extra member keeps it and the order.
        let wrapped = json!({
            "type": "function",
            "extra": "keep",
            "function": { "name": "open", "parameters": { "type": "object", "properties": { "x": { "type": "integer" } } } }
        });
        let got = as_function(&wrapped);
        let keys: Vec<&String> = got.as_object().unwrap().keys().collect();
        assert_eq!(keys, vec!["type", "extra", "function"]);
        assert_eq!(got["extra"], json!("keep"));
        assert_eq!(
            got["function"]["parameters"]["additionalProperties"],
            json!(true)
        );
    }

    // ---- grammar_spec --------------------------------------------------------

    #[test]
    fn parallel_false_is_in_the_spec_only_when_asked() {
        let tools = vec![tool()];
        let tools_ref: Option<&[Value]> = Some(&tools);
        // parallel default (true): no "parallel" member.
        let spec = grammar_spec(true, tools_ref, Some(&json!("auto")), Some(&json!(tools)), None, true).unwrap();
        assert!(spec.unwrap().get("parallel").is_none());
        let spec = grammar_spec(true, tools_ref, Some(&json!("auto")), Some(&json!(tools)), None, true).unwrap();
        assert!(spec.unwrap().get("parallel").is_none());
        // parallel false: "parallel": false for each tool_choice and for a JSON answer.
        for tc in [json!("auto"), json!("required"), json!({ "type": "function", "function": { "name": "t" } })] {
            let spec = grammar_spec(true, tools_ref, Some(&tc), Some(&json!(tools)), None, false).unwrap();
            assert_eq!(spec.unwrap()["parallel"], json!(false));
        }
        let fmt = json!({ "type": "json_schema", "json_schema": { "schema": { "type": "object" } } });
        let spec = grammar_spec(true, tools_ref, Some(&json!("auto")), Some(&json!(tools)), Some(&fmt), false).unwrap();
        assert_eq!(spec.unwrap()["parallel"], json!(false));
    }

    #[test]
    fn response_format_and_namespace_strict() {
        let tools = vec![json!(fn_obj())];
        let tools_ref: Option<&[Value]> = Some(&tools);
        let raw = Some(&json!(tools));
        let strict_fmt = json_schema_format(true);
        let plain_fmt = json_schema_format(false);
        // enabled=False + strict schema + tool_choice=auto merges the tools into the answer.
        let got = grammar_spec(false, tools_ref, Some(&json!("auto")), raw, Some(&strict_fmt), true).unwrap();
        assert_eq!(
            js(&got.unwrap()),
            js(&json!({ "kind": "json_schema", "schema": schema(), "tools": [tool_additional()] }))
        );
        // A forced choice without strict tools yields None.
        let got = grammar_spec(false, tools_ref, Some(&json!("required")), raw, Some(&strict_fmt), true).unwrap();
        assert!(got.is_none());
        // A plain (non-strict) schema with enabled=False yields None.
        let got = grammar_spec(false, tools_ref, Some(&json!("auto")), raw, Some(&plain_fmt), true).unwrap();
        assert!(got.is_none());
        // strict inside a Responses namespace activates grammar even with enabled=False.
        let ns_raw = json!([
            { "type": "namespace", "name": "crm", "tools": [ { "type": "function", "name": "get_weather", "strict": true } ] }
        ]);
        let got = grammar_spec(false, tools_ref, Some(&json!("required")), Some(&ns_raw), Some(&strict_fmt), true).unwrap();
        assert_eq!(
            js(&got.unwrap()),
            js(&json!({ "kind": "tools", "tools": [tool_additional()], "tool_choice": "required" }))
        );
    }

    #[test]
    fn validation_order_and_error_cases() {
        // An invalid tool_choice raises even when grammar would otherwise short-circuit to None.
        for bad in [json!("sometimes"), json!(7), json!({ "type": "banana" }), json!({ "type": "function" })] {
            let err = grammar_spec(false, Some(&[tool()]), Some(&bad), Some(&json!([tool()])), None, true)
                .expect_err("invalid tool_choice must error");
            assert!(err.contains("tool_choice"), "error names tool_choice: {err}");
        }
        // Empty/absent tools returns the answer without validating tool_choice.
        assert!(grammar_spec(false, None, Some(&json!("sometimes")), None, None, true).unwrap().is_none());
        assert!(grammar_spec(false, Some(&[]), Some(&json!("sometimes")), Some(&json!([])), None, true).unwrap().is_none());
        assert_eq!(
            js(&grammar_spec(true, None, Some(&json!("sometimes")), None, Some(&json!({ "type": "json_object" })), true).unwrap().unwrap()),
            js(&json!({ "kind": "json_object" }))
        );
        // A missing schema on an active json_schema is the 'schema' KeyError, before tool_choice validation.
        let err = grammar_spec(
            true,
            Some(&[tool()]),
            Some(&json!("sometimes")),
            Some(&json!([tool()])),
            Some(&json!({ "type": "json_schema", "json_schema": { "name": "s" } })),
            true,
        )
        .expect_err("missing schema must error");
        assert_eq!(err, "'schema'");
    }

    #[test]
    fn tools_and_json_format_combinations() {
        // Grammar on, plain tools: opened, tool_choice auto.
        let tools = vec![tool()];
        let tr: Option<&[Value]> = Some(&tools);
        let raw = Some(&json!(tools));
        let got = grammar_spec(true, tr, Some(&json!("auto")), raw, None, true).unwrap().unwrap();
        assert_eq!(js(&got), js(&json!({ "kind": "tools", "tools": [tool_additional()], "tool_choice": "auto" })));
        // Strict tool keeps its closed parameters.
        let st = vec![strict_tool()];
        let sr: Option<&[Value]> = Some(&st);
        let got = grammar_spec(true, sr, Some(&json!("auto")), Some(&json!(st)), None, true).unwrap().unwrap();
        assert_eq!(js(&got), js(&json!({ "kind": "tools", "tools": [strict_tool()], "tool_choice": "auto" })));
        // tool_choice none: forced_call offers no tools (the handler passes tools=None), so there
        // is no grammar and the (absent) answer stands.
        assert!(grammar_spec(true, None, Some(&json!("none")), raw, None, true).unwrap().is_none());
        // json_object / json_schema answers.
        assert_eq!(
            js(&grammar_spec(true, None, None, None, Some(&json!({ "type": "json_object" })), true).unwrap().unwrap()),
            js(&json!({ "kind": "json_object" }))
        );
        assert_eq!(
            js(&grammar_spec(true, None, None, None, Some(&json_schema_format(false)), true).unwrap().unwrap()),
            js(&json!({ "kind": "json_schema", "schema": schema() }))
        );
        // A JSON format with tools under tool_choice auto merges tools into the answer.
        let got = grammar_spec(true, tr, Some(&json!("auto")), raw, Some(&json_schema_format(false)), true).unwrap().unwrap();
        assert_eq!(
            js(&got),
            js(&json!({ "kind": "json_schema", "schema": schema(), "tools": [tool_additional()] }))
        );
        // A JSON format with a forced call is the call.
        let got = grammar_spec(true, tr, Some(&json!("required")), raw, Some(&json_schema_format(false)), true).unwrap().unwrap();
        assert_eq!(
            js(&got),
            js(&json!({ "kind": "tools", "tools": [tool_additional()], "tool_choice": "required" }))
        );
        // A JSON format with tool_choice none: no tools offered (tools=None), so the format is the answer.
        let got = grammar_spec(true, None, Some(&json!("none")), raw, Some(&json_schema_format(false)), true).unwrap().unwrap();
        assert_eq!(js(&got), js(&json!({ "kind": "json_schema", "schema": schema() })));
    }

    #[test]
    fn namespaced_tool_choice_flattens_for_grammar() {
        // The Responses handler flattens a namespace declaration into its member tools under the
        // dotted name (responses.request_tools), so grammar_spec receives flat tools; a namespaced
        // tool_choice is flattened the same way, by grammar_spec itself.
        let tools = vec![json!({
            "name": "crm.get_user",
            "description": "get user",
            "parameters": { "type": "object", "properties": { "id": { "type": "string" } } }
        })];
        let tr: Option<&[Value]> = Some(&tools);
        let tc = json!({ "type": "function", "namespace": "crm", "name": "get_user" });
        let got = grammar_spec(true, tr, Some(&tc), Some(&json!(tools)), None, true).unwrap().unwrap();
        assert_eq!(got["kind"], json!("tools"));
        assert_eq!(got["tools"][0]["function"]["name"], json!("crm.get_user"));
        assert_eq!(got["tool_choice"], json!({ "type": "function", "function": { "name": "crm.get_user" } }));
    }

    #[test]
    fn exact_json_output_matrix() {
        // test_exact_json_output_matrix: every (parameter-shape, strict, tool-shape, enabled, tool_choice)
        // combination produces the exact expected spec, and the input tools are never mutated.
        let base_params = || {
            json!({
                "type": "object",
                "properties": { "city": { "type": "string" }, "meta": { "type": "object", "properties": { "k": { "type": "string" } } } }
            })
        };
        let with_ap = |bp: &Value, ap: bool| {
            let mut p = bp.clone();
            p.as_object_mut().unwrap().insert("additionalProperties".into(), json!(ap));
            p
        };
        let choices: Vec<(Value, Value)> = vec![
            (Value::Null, json!("auto")),
            (json!("auto"), json!("auto")),
            (json!("required"), json!("required")),
            (json!({ "type": "function", "function": { "name": "t" } }), json!({ "type": "function", "function": { "name": "t" } })),
            (json!({ "type": "function", "namespace": "crm", "name": "t" }), json!({ "type": "function", "function": { "name": "crm.t" } })),
            (json!("none"), json!("none")),
        ];
        let variants: Vec<(&str, Value, Value, Value)> = vec![
            (
                "omitted_ap",
                json!({ "name": "t", "parameters": base_params() }),
                json!({ "type": "function", "function": { "name": "t", "parameters": with_ap(&base_params(), true) } }),
                json!({ "type": "function", "function": { "name": "t", "parameters": base_params(), "strict": true } }),
            ),
            (
                "ap_false",
                json!({ "name": "t", "parameters": with_ap(&base_params(), false) }),
                json!({ "type": "function", "function": { "name": "t", "parameters": with_ap(&base_params(), false) } }),
                json!({ "type": "function", "function": { "name": "t", "parameters": with_ap(&base_params(), false), "strict": true } }),
            ),
            (
                "ap_true",
                json!({ "name": "t", "parameters": with_ap(&base_params(), true) }),
                json!({ "type": "function", "function": { "name": "t", "parameters": with_ap(&base_params(), true) } }),
                json!({ "type": "function", "function": { "name": "t", "parameters": with_ap(&base_params(), true), "strict": true } }),
            ),
            (
                "missing_params",
                json!({ "name": "t" }),
                json!({ "type": "function", "function": { "name": "t", "parameters": { "additionalProperties": true } } }),
                json!({ "type": "function", "function": { "name": "t", "strict": true } }),
            ),
            (
                "null_params",
                json!({ "name": "t", "parameters": Value::Null }),
                json!({ "type": "function", "function": { "name": "t", "parameters": Value::Null } }),
                json!({ "type": "function", "function": { "name": "t", "parameters": Value::Null, "strict": true } }),
            ),
        ];
        for (label, raw_fn, want_non_strict, want_strict) in variants {
            for is_strict in [false, true] {
                let mut fn_val = raw_fn.clone();
                if is_strict {
                    fn_val.as_object_mut().unwrap().insert("strict".into(), json!(true));
                }
                let wrapped_tool = json!({ "type": "function", "function": fn_val.clone() });
                let want_call = if is_strict { want_strict.clone() } else { want_non_strict.clone() };
                for tools in [vec![fn_val.clone()], vec![wrapped_tool]] {
                    let tools_json = Value::Array(tools.clone());
                    let before = js(&tools_json);
                    for enabled in [false, true] {
                        for (tc_val, want_tc) in &choices {
                            let tc_arg = if tc_val.is_null() { None } else { Some(tc_val) };
                            let got = grammar_spec(enabled, Some(tools.as_slice()), tc_arg, Some(&tools_json), None, true);
                            // The input tools are never mutated.
                            assert_eq!(js(&Value::Array(tools.clone())), before, "{label} strict={is_strict}");
                            let expect_spec = enabled || is_strict;
                            let spec = got.unwrap_or_else(|e| panic!("unexpected error {e} for {label}"));
                            if expect_spec {
                                let want = json!({ "kind": "tools", "tools": [want_call.clone()], "tool_choice": want_tc });
                                let spec = spec.expect("spec present");
                                assert_eq!(js(&spec), js(&want), "{label} strict={is_strict} enabled={enabled}");
                                assert_eq!(engine_key(Some(&spec)), engine_key(Some(&want)), "{label} engine_key");
                            } else {
                                assert!(spec.is_none(), "{label} strict={is_strict} enabled={enabled} -> None");
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- engine_key / gprompt_key (Wire) ------------------------------------

    #[test]
    fn engine_key_is_one_word_and_parses_back() {
        let spec = json!({ "kind": "json_schema", "schema": { "description": "a b\n" } });
        let key = engine_key(Some(&spec));
        assert_eq!(key.split_whitespace().count(), 1, "the key is one word: {key}");
        let json_part = key.trim_start().strip_prefix("grammar=").expect("grammar= prefix");
        let parsed: Value = serde_json::from_str(json_part).expect("valid JSON");
        assert_eq!(js(&parsed), js(&spec));
        // A space inside a string becomes \u0020, a newline \n.
        assert!(key.contains("\\u0020"), "space escaped: {key}");
        assert!(key.contains("\\n"), "newline escaped: {key}");
    }

    #[test]
    fn engine_key_no_spec_no_key() {
        assert_eq!(engine_key(None), "");
        // gprompt: only a positive count produces a key.
        assert_eq!(gprompt_key(None), "");
        assert_eq!(gprompt_key(Some(0)), "");
        assert_eq!(gprompt_key(Some(-3)), "");
        assert_eq!(gprompt_key(Some(42)), " gprompt=42");
    }

    // ---- gbnf_group_depth ----------------------------------------------------

    #[test]
    fn gbnf_group_depth_counts_real_groups() {
        assert_eq!(gbnf_group_depth("(a b)"), 1);
        assert_eq!(gbnf_group_depth("((a))"), 2);
        assert_eq!(gbnf_group_depth("root: ( \"a\" | ( \"b\" ) )"), 2);
        // A string, a class and a token hold no groups; a backslash escapes inside string/class.
        assert_eq!(gbnf_group_depth("\"(a)\""), 0);
        assert_eq!(gbnf_group_depth("[(a)]"), 0);
        assert_eq!(gbnf_group_depth("<(a)>"), 0);
        assert_eq!(gbnf_group_depth("\"\\\"(a)\""), 0);
        // A comment holds no groups.
        assert_eq!(gbnf_group_depth("# (a)\n(b)"), 1);
        // Unbalanced close does not go negative.
        assert_eq!(gbnf_group_depth("a ) b (c"), 1);
    }

    // ---- unenforced ----------------------------------------------------------

    #[test]
    fn unenforced_flags_json_without_a_grammar_key() {
        // json_object with grammar off: asked for JSON, gets no key.
        assert!(unenforced(false, Some(&json!({ "type": "json_object" }))));
        // json_object with grammar on: gets a key.
        assert!(!unenforced(true, Some(&json!({ "type": "json_object" }))));
        // A non-strict json_schema with grammar off: no key.
        assert!(unenforced(false, Some(&json_schema_format(false))));
        // A strict json_schema with grammar off: still gets a key.
        assert!(!unenforced(false, Some(&json_schema_format(true))));
        // text / absent: not a JSON request.
        assert!(!unenforced(false, Some(&json!({ "type": "text" }))));
        assert!(!unenforced(false, None));
    }

    // ---- request_grammar / explicit_grammar -----------------------------------

    #[test]
    fn a_request_grammar_is_taken_as_it_comes() {
        // Neither field: no grammar of its own.
        assert!(request_grammar(None, None, true).unwrap().is_none());
        // The server option off: a request holding either is refused.
        let err = request_grammar(Some(&json!("root ::= \"a\"")), None, false).unwrap_err();
        assert_eq!(err, "grammar, grammar_schema: start the server with --gbnf-grammar on");
        // GBNF text.
        assert_eq!(
            request_grammar(Some(&json!("root ::= \"a\"")), None, true).unwrap(),
            Some(json!({ "kind": "gbnf", "bnf": "root ::= \"a\"" }))
        );
        // A schema object, and a string holding one.
        assert_eq!(
            request_grammar(None, Some(&json!({ "type": "object" })), true).unwrap(),
            Some(json!({ "kind": "json_schema", "schema": { "type": "object" } }))
        );
        assert_eq!(
            request_grammar(None, Some(&json!("{\"type\": \"object\"}")), true).unwrap(),
            Some(json!({ "kind": "json_schema", "schema": { "type": "object" } }))
        );
        // Text wins when both are held.
        assert_eq!(
            request_grammar(
                Some(&json!("root ::= \"a\"")),
                Some(&json!({ "type": "object" })),
                true
            )
            .unwrap(),
            Some(json!({ "kind": "gbnf", "bnf": "root ::= \"a\"" }))
        );
    }

    #[test]
    fn a_bad_request_grammar_is_named() {
        // The GBNF field must be a non-blank string.
        for text in [json!(5), json!(""), json!("   ")] {
            let err = request_grammar(Some(&text), None, true).unwrap_err();
            assert_eq!(err, "grammar: a GBNF string");
        }
        // A schema nested past the engine's recursion limit.
        let deep = "(".repeat(GBNF_MAX_GROUP_DEPTH + 1);
        let deep = format!("{deep}{}", ")".repeat(GBNF_MAX_GROUP_DEPTH + 1));
        let err = request_grammar(Some(&json!(deep)), None, true).unwrap_err();
        assert_eq!(err, "grammar: groups nested more than 100 deep");
        // The schema field must be an object, or a string holding one.
        for schema in [json!(5), json!("[1]"), json!("not json"), json!("\"text\"")] {
            let err = request_grammar(None, Some(&schema), true).unwrap_err();
            assert_eq!(err, "grammar_schema: a JSON object, or a string holding one");
        }
    }

    #[test]
    fn an_explicit_grammar_replaces_the_asks_for_one() {
        let own = json!({ "kind": "json_object" });
        let explicit = json!({ "kind": "gbnf", "bnf": "root ::= \"a\"" });
        // No explicit grammar: what the tools and the response format ask for stands.
        assert_eq!(explicit_grammar(None, Some(&own), true).unwrap(), Some(own.clone()));
        // An explicit grammar with no tools: it stands in place.
        assert_eq!(
            explicit_grammar(Some(explicit.clone()), Some(&own), false).unwrap(),
            Some(explicit.clone())
        );
        // Tools and a grammar of its own: a 400.
        let err = explicit_grammar(Some(explicit.clone()), Some(&own), true).unwrap_err();
        assert_eq!(
            err,
            "grammar, grammar_schema: a request cannot hold both tools and a grammar"
        );
        // A tools spec the response format asked for, with an explicit grammar: also a 400.
        let tools_own = json!({ "kind": "tools", "tools": [] });
        assert!(explicit_grammar(Some(explicit), Some(&tools_own), false).is_err());
    }
}