#[allow(unused_imports)]
use super::*;

/// A client's `tool_choice` resolved to a kind and (for a named choice) the tool name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolChoiceKind {
    Auto,
    None,
    Required,
    Named,
}

pub(super) fn kind_of_str(s: &str) -> ToolChoiceKind {
    match s {
        "auto" => ToolChoiceKind::Auto,
        "none" => ToolChoiceKind::None,
        "required" => ToolChoiceKind::Required,
        _ => unreachable!("only auto/none/required reach kind_of_str"),
    }
}

pub(super) fn unsupported_tool_choice(value: &Value) -> String {
    let dumped = serde_json::to_string(value).unwrap_or_else(|_| value.to_string());
    let truncated: String = dumped.chars().take(120).collect();
    format!(
        "tool_choice: unsupported value {}; use auto, none, required (Anthropic: any) or a named tool",
        truncated
    )
}

/// Parse a `tool_choice` in any API's shape into (kind, name).
///
/// OpenAI: `"auto"` / `"none"` / `"required"`, `{"type":"function","function":{"name":N}}`,
/// or the flat `{"type":"function","name":N}` (Responses). Anthropic: `{"type":"auto"|"any"|"none"}`
/// and `{"type":"tool","name":N}`. An unknown value is an error.
pub fn tool_choice_of(value: &Value) -> Result<(ToolChoiceKind, Option<String>), String> {
    match value {
        Value::Null => Ok((ToolChoiceKind::Auto, None)),
        Value::String(s) => match s.as_str() {
            "auto" | "none" | "required" => Ok((kind_of_str(s), None)),
            _ => Err(unsupported_tool_choice(value)),
        },
        Value::Object(obj) => {
            let kind = obj.get("type").and_then(|t| t.as_str());
            match kind {
                Some("auto") | Some("none") => Ok((kind_of_str(kind.unwrap()), None)),
                Some("any") | Some("required") => Ok((ToolChoiceKind::Required, None)),
                Some("function") | Some("tool") | Some("custom") => {
                    let fn_name =
                        obj.get("function").and_then(|f| f.get("name")).and_then(|n| n.as_str());
                    let flat_name = obj.get("name").and_then(|n| n.as_str());
                    // Python's `fn_name or flat_name`: the first truthy (non-empty) value wins.
                    let name = match fn_name {
                        Some(n) if !n.is_empty() => Some(n),
                        _ => flat_name,
                    };
                    match name {
                        Some(n) if !n.is_empty() => {
                            let space = obj.get("namespace").and_then(|n| n.as_str());
                            let full = match space {
                                Some(sp) if !sp.is_empty() => format!("{}.{}", sp, n),
                                _ => n.to_string(),
                            };
                            Ok((ToolChoiceKind::Named, Some(full)))
                        }
                        _ => Err("tool_choice: a named choice needs the tool's name".to_string()),
                    }
                }
                _ => Err(unsupported_tool_choice(value)),
            }
        }
        _ => Err(unsupported_tool_choice(value)),
    }
}

/// `tool_choice` -> (the tools to offer, the text that opens the forced call, or None).
///
/// `"none"` offers no tools. There is no grammar: the server writes the opening itself, so
/// the model can only continue with a call. `"required"` / Anthropic `"any"`: any tool (the
/// only one is named). A named tool: that one. A forced choice with no tools, or naming a
/// tool the request lacks, is an error.
pub fn forced_call(
    tool_choice: &Value,
    tools: Option<&Vec<Value>>,
    opening: Option<&dyn Fn(&str) -> String>,
) -> Result<(Option<Vec<Value>>, Option<String>), String> {
    let (kind, mut name) = tool_choice_of(tool_choice)?;
    if kind == ToolChoiceKind::None {
        return Ok((None, None));
    }
    if kind == ToolChoiceKind::Auto {
        return Ok((tools.cloned(), None));
    }

    let names: Vec<Option<String>> = tools
        .map(|ts| {
            ts.iter()
                .map(|t| t.get("name").and_then(|n| n.as_str()).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    if kind == ToolChoiceKind::Required {
        if names.is_empty() {
            return Err("tool_choice: required needs at least one tool in the request".to_string());
        }
        if names.len() == 1 {
            name = names[0].clone();
        }
    } else {
        // Named: the request must carry that tool.
        let wanted = name.clone().unwrap_or_default();
        if !names.contains(&Some(wanted)) {
            return Err(format!("tool_choice: the request has no tool named {:?}", name));
        }
    }

    let opening_text = match opening {
        Some(f) => Some(f(name.as_deref().unwrap_or(""))),
        None => {
            let n = name.as_deref().unwrap_or("");
            Some(format!(
                "{}{}",
                CALL_START,
                if n.is_empty() {
                    "\n".to_string()
                } else {
                    format!("\n<function={}>{}\n", n, "")
                }
            ))
        }
    };
    Ok((tools.cloned(), opening_text))
}
// ─── Schema helpers ──────────────────────────────────────────────────────────

/// Maximum `$ref` hops followed when dereferencing a schema.
pub(super) const DEREF_MAX_HOPS: usize = 32;
/// Maximum recursion depth when collecting object leaf types.
pub(super) const OBJECT_TYPES_MAX_DEPTH: usize = 16;
/// Maximum recursion depth when flattening union variants.
pub(super) const UNION_VARIANTS_MAX_DEPTH: usize = 8;

/// The leaf-type set that marks a string-or-object mixed union.
pub(super) fn string_object_leaf_types() -> HashSet<String> {
    ["string", "object"].iter().map(|s| s.to_string()).collect()
}

/// Whether a schema is one of a finite set of string choices writable as raw tool text
/// (matches schema_tool_params.cpp's finite string choices).
pub(super) fn is_string_choice_union(schema: &Value) -> bool {
    let Some(obj) = schema.as_object() else {
        return false;
    };
    let forms: Vec<&String> = obj.keys().filter(|k| *k == "oneOf" || *k == "anyOf").collect();
    if forms.len() != 1 {
        return false;
    }
    // Only oneOf/anyOf/title/description keys are allowed at the top level.
    for key in obj.keys() {
        if !matches!(key.as_str(), "oneOf" | "anyOf" | "title" | "description") {
            return false;
        }
    }
    let form = forms[0].as_str();
    let Some(branches) = obj.get(form).and_then(|v| v.as_array()) else {
        return false;
    };
    if branches.is_empty() {
        return false;
    }
    let mut seen: HashSet<String> = HashSet::new();
    for branch in branches {
        let Some(b) = branch.as_object() else {
            return false;
        };
        for key in b.keys() {
            if !matches!(key.as_str(), "type" | "enum" | "const" | "title" | "description") {
                return false;
            }
        }
        let btype = b.get("type").and_then(|t| t.as_str()).unwrap_or("string");
        if btype != "string" {
            return false;
        }
        let has_enum = b.get("enum").is_some();
        let has_const = b.get("const").is_some();
        if has_enum == has_const {
            return false; // exactly one of enum/const
        }
        let values: Vec<&Value> = if has_enum {
            match b.get("enum").and_then(|v| v.as_array()) {
                Some(v) if !v.is_empty() => v.iter().collect(),
                _ => return false,
            }
        } else {
            vec![b.get("const").unwrap()]
        };
        for value in values {
            let Some(s) = value.as_str() else {
                return false;
            };
            if s.is_empty() || s.chars().any(|c| (c as u32) < 32 || c == '\u{7f}' || c == '<') {
                return false;
            }
            if form == "oneOf" && !seen.insert(s.to_string()) {
                return false; // duplicate value across oneOf branches
            }
        }
    }
    true
}

/// A oneOf/anyOf union whose branches carry only type/title/description and include
/// "string"; returns (text, null) like the type list it spells.
pub(super) fn is_bare_type_union(schema: &Value) -> (bool, bool) {
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    let forms: Vec<&String> = obj.keys().filter(|k| *k == "oneOf" || *k == "anyOf").collect();
    if forms.len() != 1 {
        return (false, false);
    }
    for key in ["type", "enum", "const", "properties", "items", "allOf"] {
        if obj.get(key).is_some() {
            return (false, false);
        }
    }
    let Some(branches) = obj.get(forms[0].as_str()).and_then(|v| v.as_array()) else {
        return (false, false);
    };
    if branches.is_empty() {
        return (false, false);
    }
    let mut text = false;
    let mut null = false;
    for branch in branches {
        let Some(b) = branch.as_object() else {
            return (false, false);
        };
        for key in b.keys() {
            if !matches!(key.as_str(), "type" | "title" | "description") {
                return (false, false);
            }
        }
        let types: Vec<&str> = match b.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(arr)) if !arr.is_empty() => {
                let mut out = Vec::with_capacity(arr.len());
                for x in arr {
                    match x.as_str() {
                        Some(s) => out.push(s),
                        None => return (false, false),
                    }
                }
                out
            }
            _ => return (false, false),
        };
        text |= types.contains(&"string");
        null |= types.contains(&"null");
    }
    if text {
        (true, null)
    } else {
        (false, false)
    }
}

/// (text, null) for a parameter schema: whether the grammar lets the model write it as raw
/// text, and whether null is one of its types.
pub fn text_kinds(schema: Option<&Value>) -> (bool, bool) {
    let Some(schema) = schema else {
        return (false, false);
    };
    let Some(obj) = schema.as_object() else {
        return (false, false);
    };
    if let Some(enum_val) = obj.get("enum").and_then(|e| e.as_array()) {
        if !enum_val.is_empty() {
            let all_str = enum_val.iter().all(Value::is_string);
            return (all_str, false);
        }
    }
    let type_val = obj.get("type");
    if let Some(t) = type_val.and_then(|t| t.as_str()) {
        return (t == "string", t == "null");
    }
    if let Some(arr) = type_val.and_then(|t| t.as_array()) {
        let has_string = arr.iter().any(|v| v.as_str() == Some("string"));
        let has_null = arr.iter().any(|v| v.as_str() == Some("null"));
        return (has_string, has_null);
    }
    let has_structural = ["enum", "const", "properties", "items"]
        .iter()
        .any(|k| obj.get(*k).is_some());
    if type_val.is_some() || has_structural {
        return (false, false);
    }
    if is_string_choice_union(schema) {
        return (true, false);
    }
    let (bare_text, bare_null) = is_bare_type_union(schema);
    if bare_text {
        return (true, bare_null);
    }
    // A single anyOf/oneOf/allOf union of plain string/null branches.
    let unions: Vec<&Value> = ["anyOf", "oneOf", "allOf"]
        .iter()
        .filter_map(|k| obj.get(*k))
        .filter(|v| v.is_array())
        .collect();
    if unions.len() != 1 {
        return (false, false);
    }
    let branches = unions[0].as_array().unwrap();
    if branches.is_empty() || (obj.get("allOf").is_some() && branches.len() != 1) {
        return (false, false);
    }
    let mut text = false;
    let mut null = false;
    for branch in branches {
        let bt = branch.as_object().and_then(|b| b.get("type"));
        let types: Vec<&str> = match bt {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(arr)) => arr.iter().filter_map(|v| v.as_str()).collect(),
            _ => vec![],
        };
        if types.is_empty() || types.iter().any(|t| *t != "string" && *t != "null") {
            return (false, false);
        }
        if let Some(b) = branch.as_object() {
            for key in ["enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"] {
                if b.get(key).is_some() {
                    return (false, false);
                }
            }
        }
        text |= types.contains(&"string");
        null |= types.contains(&"null");
    }
    (text, null)
}

/// Whether a parameter value begins a JSON object (`{` followed by `"` or `}`, whitespace aside).
pub(super) fn starts_json_object(value: &str) -> bool {
    let s = value.trim_start_matches([' ', '\t', '\r', '\n']);
    if !s.starts_with('{') {
        return false;
    }
    let rest = s[1..].trim_start_matches([' ', '\t', '\r', '\n']);
    rest.starts_with('"') || rest.starts_with('}')
}

/// Text may contain a repeated parameter tag; a JSON object may not.
pub fn may_reopen(schema: Option<&Value>, value: &str) -> bool {
    let text = text_kinds(schema).0;
    schema.is_none()
        || text
        || (is_string_object_union(schema.unwrap()) && !starts_json_object(value))
}
