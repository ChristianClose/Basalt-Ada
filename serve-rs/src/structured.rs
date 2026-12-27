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
mod tests {
    use super::*;

    fn text() -> Value {
        json!({ "type": "string" })
    }
    fn object_schema(properties: Value) -> Value {
        let required: Vec<Value> = properties
            .as_object()
            .unwrap()
            .keys()
            .map(|k| json!(k))
            .collect();
        json!({
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false
        })
    }
    fn story_schema() -> Value {
        object_schema(json!({
            "title": text(),
            "sheet": text(),
            "cast": { "type": "array", "items": object_schema(json!({ "name": text(),
                "references": { "type": "array", "items": text(), "maxItems": 0 } })) },
            "boxes": { "type": "array", "minItems": 1, "maxItems": 1, "items": object_schema(json!({
                "box": { "type": "integer", "minimum": 1, "maximum": 1 },
                "duration_ms": { "type": "integer", "minimum": 1, "maximum": 15000 },
                "new_shot": { "type": "boolean" },
                "beat": text(),
                "on_screen": { "type": "array", "items": text() },
                "references": { "type": "array", "items": text(), "maxItems": 0 },
                "ends": text() })) },
            "suggestions": { "type": "array", "items": object_schema(json!({ "what": text(), "why": text(),
                "boxes": { "type": "array", "items": { "type": "integer" } }, "description": text() })) }
        }))
    }
    fn json_schema_format(strict: bool) -> Value {
        let mut spec = json!({ "name": "h3_story", "schema": story_schema() });
        if strict {
            spec.as_object_mut().unwrap().insert("strict".into(), json!(true));
        }
        json!({ "type": "json_schema", "json_schema": spec })
    }

    // ---- check_format --------------------------------------------------------

    #[test]
    fn absent_and_text_formats_are_false() {
        assert!(!check_format(None).unwrap());
        assert!(!check_format(Some(&json!({ "type": "text" }))).unwrap());
    }

    #[test]
    fn a_json_object_or_valid_schema_is_true() {
        assert!(check_format(Some(&json!({ "type": "json_object" }))).unwrap());
        assert!(check_format(Some(&json_schema_format(true))).unwrap());
        assert!(check_format(Some(&json_schema_format(false))).unwrap());
    }

    #[test]
    fn malformed_formats_are_rejected() {
        // Mirrors test_malformed_formats_are_rejected_before_loading plus the direct unit cases.
        let cases: Vec<(Value, &str)> = vec![
            (json!("text"), "response_format must be an object"),
            (json!([]), "response_format must be an object"),
            (json!({ "type": "unsupported" }), "response_format.type must be text, json_object or json_schema"),
            (
                json!({ "type": "json_schema", "json_schema": { "schema": { "type": "object" } } }),
                "response_format.json_schema needs a name",
            ),
            (
                json!({ "type": "json_schema", "json_schema": { "name": "x", "strict": "true", "schema": { "type": "object" } } }),
                "response_format.json_schema.strict must be boolean",
            ),
        ];
        for (value, want) in cases {
            let err = check_format(Some(&value)).expect_err("must be rejected");
            assert_eq!(err, want, "for {value}");
        }
        // A missing/invalid schema object.
        assert_eq!(
            check_format(Some(&json!({ "type": "json_schema", "json_schema": { "name": "x" } }))).unwrap_err(),
            "response_format.json_schema needs a schema object"
        );
        assert_eq!(
            check_format(Some(&json!({ "type": "json_schema" }))).unwrap_err(),
            "response_format.json_schema needs a schema object"
        );
        // A schema whose root is not type object.
        assert_eq!(
            check_format(Some(&json!({ "type": "json_schema", "json_schema": { "name": "x", "schema": { "type": "string" } } })))
                .unwrap_err(),
            "response_format schema must have type object at its root"
        );
    }

    #[test]
    fn remote_refs_are_rejected_and_local_refs_work() {
        // Mirrors test_remote_refs_are_400_and_local_refs_work.
        let remote = json!({ "type": "object", "$ref": "https://other.example/schema" });
        let fmt = json!({ "type": "json_schema", "json_schema": { "name": "test", "strict": true, "schema": remote } });
        assert_eq!(
            check_format(Some(&fmt)).unwrap_err(),
            "response_format supports only local schema references (#...)"
        );
        // A local ref (#...) is fine, even nested deep in the schema.
        let mut schema = object_schema(json!({ "answer": { "$ref": "#/$defs/n" } }));
        schema.as_object_mut().unwrap().insert("$defs".into(), json!({ "n": { "type": "integer" } }));
        let fmt = json!({ "type": "json_schema", "json_schema": { "name": "local", "schema": schema } });
        assert!(check_format(Some(&fmt)).unwrap());
        // A $dynamicRef is checked the same way.
        let dyn_ref = json!({ "type": "object", "$dynamicRef": "other.example" });
        let fmt = json!({ "type": "json_schema", "json_schema": { "name": "t", "schema": dyn_ref } });
        assert_eq!(
            check_format(Some(&fmt)).unwrap_err(),
            "response_format supports only local schema references (#...)"
        );
        // A non-string $ref is not judged (only strings are checked).
        let num_ref = json!({ "type": "object", "$ref": 5 });
        let fmt = json!({ "type": "json_schema", "json_schema": { "name": "t", "schema": num_ref } });
        assert!(check_format(Some(&fmt)).unwrap());
    }

    // ---- anthropic_format -----------------------------------------------------

    #[test]
    fn anthropic_output_config_format_maps_to_the_chat_shape() {
        let req = json!({
            "output_config": { "format": { "type": "json_schema", "schema": { "type": "object" } } }
        });
        let got = anthropic_format(&req).unwrap().unwrap();
        assert_eq!(
            got,
            json!({ "type": "json_schema", "json_schema": { "name": "output", "schema": { "type": "object" } } })
        );
    }

    #[test]
    fn the_older_top_level_output_format_is_an_alias() {
        let req = json!({ "output_format": { "type": "json_schema", "schema": { "type": "object" } } });
        let got = anthropic_format(&req).unwrap().unwrap();
        assert_eq!(
            got,
            json!({ "type": "json_schema", "json_schema": { "name": "output", "schema": { "type": "object" } } })
        );
    }

    #[test]
    fn no_format_is_none_and_a_bad_type_names_the_field() {
        assert!(anthropic_format(&json!({})).unwrap().is_none());
        assert!(anthropic_format(&json!({ "output_config": { "effort": "low" } })).unwrap().is_none());
        // A non-json_schema type is refused, naming output_config.format.
        let req = json!({ "output_config": { "format": { "type": "text" } } });
        assert_eq!(anthropic_format(&req).unwrap_err(), "output_config.format.type must be json_schema");
        // The top-level alias names output_format.
        let req = json!({ "output_format": { "type": "text" } });
        assert_eq!(anthropic_format(&req).unwrap_err(), "output_format.type must be json_schema");
    }

    #[test]
    fn a_bad_schema_renames_response_format_to_the_request_field() {
        // anthropic_format supplies name:"output", so the name rule never fires here; exercise the
        // root-type rule instead: a schema whose root is not type object.
        let req = json!({
            "output_config": { "format": { "type": "json_schema", "schema": { "type": "string" } } }
        });
        assert_eq!(
            anthropic_format(&req).unwrap_err(),
            "output_config.format schema must have type object at its root"
        );
        // The json_schema member rewrite: a schema that is not an object.
        let req = json!({
            "output_config": { "format": { "type": "json_schema", "schema": 5 } }
        });
        assert_eq!(
            anthropic_format(&req).unwrap_err(),
            "output_config.format needs a schema object"
        );
        // The top-level alias renames to output_format.
        let req = json!({ "output_format": { "type": "json_schema", "schema": 5 } });
        assert_eq!(
            anthropic_format(&req).unwrap_err(),
            "output_format needs a schema object"
        );
    }
}