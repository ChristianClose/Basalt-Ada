//! JSON response formats: the request is checked here; the engine enforces the schema with a grammar.
//!
//! Port of `serve/api/structured.py`. `check_format` validates a chat request's `response_format`
//! (the shape `grammar_spec` consumes); `anthropic_format` maps an Anthropic request's
//! `output_config.format` (or the older top-level `output_format`) onto that same chat shape.
//! Everything here is pure logic — no engine, no I/O — so it is unit-tested against the behaviours
//! pinned by `serve/tests/test_structured.py`. The handler calls `check_format` before it loads the
//! engine, so a rejected schema never reaches the GPU.

use serde_json::{json, Value};

/// True for a JSON response format (`json_object` or `json_schema`), false for plain text.
///
/// Mirrors `check_format` in `serve/api/structured.py`. The `Err` is the `ValueError` message the
/// Python raises; the handler turns it into a 400 before the engine loads.
pub fn check_format(response_format: Option<&Value>) -> Result<bool, String> {
    let Some(rf) = response_format else {
        return Ok(false);
    };
    let Some(obj) = rf.as_object() else {
        return Err("response_format must be an object".to_string());
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("text") => return Ok(false),
        Some("json_object") => return Ok(true),
        Some("json_schema") => {}
        _ => return Err("response_format.type must be text, json_object or json_schema".to_string()),
    }

    // `spec = response_format.get("json_schema")`; the schema stays a Value (check_refs walks it,
    // and only "is it an object" is decided here).
    let spec = obj.get("json_schema");
    let spec_obj = spec.and_then(Value::as_object);
    let schema_val = spec_obj.and_then(|o| o.get("schema"));
    // `if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict)`
    if spec_obj.is_none() || !schema_val.map_or(false, |v| v.is_object()) {
        return Err("response_format.json_schema needs a schema object".to_string());
    }
    let spec_obj = spec_obj.unwrap();
    let schema_val = schema_val.unwrap();

    // `if not isinstance(spec.get("name"), str) or not spec["name"]`
    match spec_obj.get("name").and_then(Value::as_str) {
        Some(name) if !name.is_empty() => {}
        _ => return Err("response_format.json_schema needs a name".to_string()),
    }
    // `if "strict" in spec and not isinstance(spec["strict"], bool)`
    if let Some(strict) = spec_obj.get("strict") {
        if !strict.is_boolean() {
            return Err("response_format.json_schema.strict must be boolean".to_string());
        }
    }
    // `if spec["schema"].get("type") != "object"`
    if schema_val.as_object().and_then(|o| o.get("type")).and_then(Value::as_str) != Some("object") {
        return Err("response_format schema must have type object at its root".to_string());
    }
    check_refs(schema_val)?;
    Ok(true)
}

/// The recursive `$ref` / `$dynamicRef` check: every reference in a schema must be local (`#...`).
/// Mirrors the nested `check_refs` in `serve/api/structured.py`.
fn check_refs(node: &Value) -> Result<(), String> {
    match node {
        Value::Object(obj) => {
            for (key, value) in obj {
                if key == "$ref" || key == "$dynamicRef" {
                    if let Some(reference) = value.as_str() {
                        if !reference.starts_with('#') {
                            return Err("response_format supports only local schema references (#...)".to_string());
                        }
                    }
                }
                check_refs(value)?;
            }
            Ok(())
        }
        Value::Array(items) => {
            for value in items {
                check_refs(value)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The chat path's `response_format` for an Anthropic request's `output_config.format` (or the older
/// top-level `output_format`), or None for plain text.
///
/// Mirrors `anthropic_format` in `serve/api/structured.py`. The `Err` is the `ValueError` message,
/// with `response_format`/`response_format.json_schema` rewritten to name the request's own field
/// (`output_config.format` or `output_format`).
pub fn anthropic_format(req: &Value) -> Result<Option<Value>, String> {
    let out = req.get("output_config");
    let mut fmt = out.and_then(|o| o.get("format"));
    let mut where_ = "output_config.format";
    let top = req.get("output_format");
    // `if fmt is None and req.get("output_format") is not None`
    if fmt.map_or(true, Value::is_null) && top.map_or(false, |v| !v.is_null()) {
        fmt = top;
        where_ = "output_format";
    }
    let Some(fmt) = fmt.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    // `if not isinstance(fmt, dict) or fmt.get("type") != "json_schema"`
    if fmt.as_object().and_then(|o| o.get("type")).and_then(Value::as_str) != Some("json_schema") {
        return Err(format!("{where_}.type must be json_schema"));
    }
    let mut json_schema = serde_json::Map::new();
    json_schema.insert("name".into(), json!("output"));
    json_schema.insert("schema".into(), fmt.get("schema").cloned().unwrap_or(Value::Null));
    let response_format = json!({ "type": "json_schema", "json_schema": Value::Object(json_schema) });

    // `check_format(response_format)`, rewriting the message to name the request's own field.
    if let Err(message) = check_format(Some(&response_format)) {
        return Err(rewrite(message, where_));
    }
    Ok(Some(response_format))
}

/// `str(e).replace("response_format.json_schema", where).replace("response_format", where)`: the
/// longer member first so it is not half-replaced by the shorter one.
fn rewrite(message: String, where_: &str) -> String {
    message.replace("response_format.json_schema", where_).replace("response_format", where_)
}

#[cfg(test)]
#[path = "../test/test_structured.rs"]
mod tests;
