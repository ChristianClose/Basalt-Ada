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
#[path = "../test/test_grammar.rs"]
mod tests;
