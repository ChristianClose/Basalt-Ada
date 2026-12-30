#[allow(unused_imports)]
use super::*;

/// Follow local `$ref` links ("#/a/b") to the schema they name; None if one does not resolve.
pub(super) fn deref<'a>(root: &'a Value, schema: &'a Value) -> Option<&'a Value> {
    let mut current: &'a Value = schema;
    for _ in 0..DEREF_MAX_HOPS {
        let Some(ref_str) = current.get("$ref").and_then(|r| r.as_str()) else {
            return Some(current);
        };
        if !ref_str.starts_with("#/") {
            return None;
        }
        let mut cur: &'a Value = root;
        for part in ref_str[2..].split('/') {
            let part = part.replace("~1", "/").replace("~0", "~");
            let next: Option<&Value> = if let Some(map) = cur.as_object() {
                map.get(&part)
            } else if let Some(arr) = cur.as_array() {
                let idx: usize = part.parse().ok()?;
                arr.get(idx)
            } else {
                return None;
            };
            cur = next?;
        }
        current = cur;
    }
    Some(current)
}

/// Resolve refs in a string-or-object union and collect its leaf types; empty for an
/// ambiguous branch. Returns the resolved schema and the set of leaf type names.
pub(super) fn object_text_types<'a>(
    root: &'a Value,
    schema: &'a Value,
    depth: usize,
) -> (Option<&'a Value>, HashSet<String>) {
    let schema = match deref(root, schema) {
        Some(s) => s,
        None => return (None, HashSet::new()),
    };
    if depth > OBJECT_TYPES_MAX_DEPTH {
        return (Some(schema), HashSet::new());
    }
    let t = schema.get("type").and_then(|t| t.as_str());
    if t == Some("object") {
        return (Some(schema), ["object"].into_iter().map(String::from).collect());
    }
    let structural = ["enum", "const", "anyOf", "oneOf", "allOf", "properties", "items"];
    if t == Some("string") && !structural.iter().any(|k| schema.get(*k).is_some()) {
        return (Some(schema), ["string"].into_iter().map(String::from).collect());
    }
    if let Some(arr) = schema.get("type").and_then(|t| t.as_array()) {
        let has_string = arr.iter().any(|v| v.as_str() == Some("string"));
        let all_str_or_obj =
            arr.iter().all(|v| matches!(v.as_str(), Some("string") | Some("object")));
        let no_structural = !["enum", "const", "anyOf", "oneOf", "allOf"]
            .iter()
            .any(|k| schema.get(*k).is_some());
        if has_string && all_str_or_obj && no_structural {
            let types: HashSet<String> =
                arr.iter().filter_map(|v| v.as_str()).map(String::from).collect();
            return (Some(schema), types);
        }
    }
    if schema.get("type").is_some()
        || ["enum", "const", "properties", "items"].iter().any(|k| schema.get(*k).is_some())
    {
        return (Some(schema), HashSet::new());
    }
    for key in ["oneOf", "anyOf", "allOf"] {
        let branches = match schema.get(key).and_then(|v| v.as_array()) {
            Some(b) if !b.is_empty() && !(key == "allOf" && b.len() != 1) => b,
            _ => continue,
        };
        let mut found: Vec<(Option<&Value>, HashSet<String>)> =
            Vec::with_capacity(branches.len());
        for branch in branches {
            found.push(object_text_types(root, branch, depth + 1));
        }
        if found.iter().all(|(_, types)| !types.is_empty()) {
            // Rebuild the schema with this union key replaced by the resolved branches. The
            // rebuild is only hit for mixed string-or-object unions (rare), so the one leak
            // per such schema is bounded and small.
            let mut resolved = schema.clone();
            if let Some(map) = resolved.as_object_mut() {
                let new_branches: Vec<Value> = found
                    .iter()
                    .map(|(b, _)| b.cloned().unwrap_or(Value::Null))
                    .collect();
                map.insert(key.to_string(), Value::Array(new_branches));
            }
            let all_types: HashSet<String> =
                found.iter().flat_map(|(_, types)| types.iter().cloned()).collect();
            return (Some(Box::leak(Box::new(resolved))), all_types);
        }
        return (Some(schema), HashSet::new());
    }
    (Some(schema), HashSet::new())
}

/// Whether a schema is a string-or-object union that is NOT writable as raw text.
pub(super) fn is_string_object_union(schema: &Value) -> bool {
    let null_root = Value::Null;
    let (_, types) = object_text_types(&null_root, schema, 0);
    types == string_object_leaf_types() && !text_kinds(Some(schema)).0
}

/// Resolve nested refs for mixed-parameter decoding, retaining the union's structure.
pub(super) fn resolve_mixed_parameter<'a>(root: &'a Value, schema: &'a Value) -> &'a Value {
    let (mixed, types) = object_text_types(root, schema, 0);
    if types == string_object_leaf_types() && !text_kinds(mixed).0 {
        return mixed.unwrap_or(schema);
    }
    schema
}

/// The object variants of a oneOf/anyOf union, nested unions flattened.
pub(super) fn union_variants<'a>(root: &'a Value, schema: &'a Value, out: &mut Vec<&'a Value>, depth: usize) {
    let schema = match deref(root, schema) {
        Some(s) if s.is_object() => s,
        _ => return,
    };
    if depth > UNION_VARIANTS_MAX_DEPTH {
        return;
    }
    let unions: Vec<&Value> = ["oneOf", "anyOf"]
        .iter()
        .filter_map(|k| schema.get(*k))
        .filter(|v| v.is_array())
        .collect();
    for alts in &unions {
        if let Some(alts) = alts.as_array() {
            for alt in alts {
                union_variants(root, alt, out, depth + 1);
            }
        }
    }
    if unions.is_empty() && schema.get("properties").is_some_and(|p| p.is_object()) {
        out.push(schema);
    }
}

/// Merge one variant's property value into the merged map, following Python's merge rules:
/// first write, equal skip, string-enum union, anyOf append, else wrap in anyOf.
pub(super) fn merge_property(merged: &mut Map<String, Value>, name: &str, value: Value) {
    let Some(cur) = merged.get(name) else {
        merged.insert(name.to_string(), value);
        return;
    };
    if cur == &value {
        return;
    }
    let cur_enum = cur.get("enum").and_then(|e| e.as_array());
    let val_enum = value.get("enum").and_then(|e| e.as_array());
    if let (Some(ce), Some(ve)) = (cur_enum, val_enum) {
        if ce.iter().all(Value::is_string) && ve.iter().all(Value::is_string) {
            let mut united = ce.clone();
            for e in ve {
                if !united.contains(e) {
                    united.push(e.clone());
                }
            }
            let mut new_entry = cur.clone();
            if let Some(map) = new_entry.as_object_mut() {
                map.insert("enum".to_string(), Value::Array(united));
            }
            merged.insert(name.to_string(), new_entry);
            return;
        }
    }
    // A lone {"anyOf": [...]} entry grows by appending; anything else wraps both in anyOf.
    let cur_is_anyof = cur
        .as_object()
        .map(|m| m.len() == 1 && m.contains_key("anyOf"))
        .unwrap_or(false);
    if cur_is_anyof {
        if let Some(cur_alts) = cur.get("anyOf").and_then(|a| a.as_array()) {
            let mut alts = cur_alts.clone();
            if !alts.contains(&value) {
                alts.push(value.clone());
            }
            merged.insert(
                name.to_string(),
                Value::Object([("anyOf".to_string(), Value::Array(alts))].into_iter().collect()),
            );
            return;
        }
    }
    merged.insert(
        name.to_string(),
        Value::Object(
            [("anyOf".to_string(), Value::Array(vec![cur.clone(), value.clone()]))]
                .into_iter()
                .collect(),
        ),
    );
}

/// A tool's parameter schemas by name. Parameters sent as a union take the properties of
/// every variant, string enums united, as the tool-call grammar does.
pub fn tool_properties(tool: Option<&Value>) -> Map<String, Value> {
    let Some(tool) = tool else {
        return Map::new();
    };
    let params = match tool.get("parameters") {
        Some(p) if p.is_object() && !p.as_object().unwrap().is_empty() => p,
        _ => return Map::new(),
    };
    // A non-empty "properties" object is resolved directly.
    if let Some(props) = params.get("properties") {
        if let Some(props_map) = props.as_object() {
            if !props_map.is_empty() {
                return props_map
                    .iter()
                    .map(|(k, v)| (k.clone(), resolve_mixed_parameter(params, v).clone()))
                    .collect();
            }
        } else {
            // Present but not an object.
            return Map::new();
        }
    }
    // Otherwise merge the object variants of any oneOf/anyOf.
    let mut variants: Vec<&Value> = Vec::new();
    for key in ["oneOf", "anyOf"] {
        if let Some(alts) = params.get(key).and_then(|v| v.as_array()) {
            for alt in alts {
                union_variants(params, alt, &mut variants, 0);
            }
        }
    }
    let mut merged: Map<String, Value> = Map::new();
    for variant in &variants {
        if let Some(var_props) = variant.get("properties").and_then(|p| p.as_object()) {
            for (name, prop) in var_props {
                let value =
                    deref(params, prop).cloned().unwrap_or_else(|| Value::Object(Map::new()));
                merge_property(&mut merged, name, value);
            }
        }
    }
    merged
        .iter()
        .map(|(k, v)| (k.clone(), resolve_mixed_parameter(params, v).clone()))
        .collect()
}

// ─── parse_tool_call / decode_param ──────────────────────────────────────────

/// `<function=NAME>…</function>` -> ToolCall. Values are JSON-decoded when the schema says
/// non-string (without a schema: when they parse as JSON objects, arrays, numbers or booleans).
pub fn parse_tool_call(body: &str, schema: Option<&Value>) -> Result<ToolCall, String> {
    let body = body.trim();
    if !body.starts_with(FUNC_START) || !body.contains('>') {
        let preview: String = body.chars().take(MALFORMED_PREVIEW_LEN).collect();
        return Err(format!("malformed tool call: {}", preview));
    }
    let name_end = body.find('>').unwrap();
    let name = body[FUNC_START.len()..name_end].to_string();
    let mut rest = &body[name_end + 1..];
    let props = tool_properties(schema);

    let mut args: Map<String, Value> = Map::new();
    while let Some(param_at) = rest.find(PARAM_START) {
        rest = &rest[param_at + PARAM_START.len()..];
        let gt = rest.find('>').ok_or_else(|| "malformed tool call".to_string())?;
        let pname = &rest[..gt];
        rest = &rest[gt + 1..];
        let prop = props.get(pname);
        let keep_reopen = may_reopen(prop, rest);
        // The body stops before its </tool_call>: put it back, so a quoted whole close inside
        // a value is told from the real one. A repeated <parameter=X> ends the first one
        // instead of merging them into a string (#523).
        let probe = format!("{}\n{}", rest, CALL_END);
        let end_raw = param_end(&probe, true, if keep_reopen { Some(pname.trim()) } else { None });
        let end = if end_raw < rest.len() as i64 { end_raw } else { CLOSE_NONE };
        let value: &str = if end >= 0 { &rest[..end as usize] } else { rest };
        rest = if end >= 0 {
            let consumed = end as usize + PARAM_END.len();
            if consumed <= rest.len() {
                &rest[consumed..]
            } else {
                ""
            }
        } else {
            ""
        };
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        let decoded = decode_param(value, props.get(pname));
        args.insert(pname.to_string(), decoded);
    }
    Ok(ToolCall::new(name, args))
}

/// A parameter's raw text as its declared value: kept as text when the schema allows a
/// string (`null` is None only where null is a type), else JSON-decoded when it parses
/// (text when it does not).
pub fn decode_param(value: &str, schema: Option<&Value>) -> Value {
    let (text, null) = text_kinds(schema);
    if text {
        if null && value.trim() == "null" {
            return Value::Null;
        }
        return Value::String(value.to_string());
    }
    match serde_json::from_str::<Value>(value) {
        Ok(decoded) => {
            if let Some(s) = schema {
                if is_string_object_union(s) && !decoded.is_object() && !decoded.is_string() {
                    return Value::String(value.to_string());
                }
            }
            decoded
        }
        Err(_) => Value::String(value.to_string()),
    }
}

// ─── hold_back / hold_prefixes ───────────────────────────────────────────────

/// Proper non-empty prefixes of `tags`, grouped by their last character and ordered
/// longest first. Used by the streaming output parser.
pub fn hold_prefixes(tags: &[&str]) -> HashMap<char, Vec<String>> {
    let mut buckets: HashMap<char, HashSet<String>> = HashMap::new();
    for tag in tags {
        let chars: Vec<char> = tag.chars().collect();
        for n in 1..chars.len() {
            let prefix: String = chars[..n].iter().collect();
            if let Some(last) = prefix.chars().last() {
                buckets.entry(last).or_default().insert(prefix);
            }
        }
    }
    buckets
        .into_iter()
        .map(|(ch, set)| {
            let mut prefixes: Vec<String> = set.into_iter().collect();
            prefixes.sort_by_key(|p| std::cmp::Reverse(p.chars().count()));
            (ch, prefixes)
        })
        .collect()
}

/// Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a
/// streaming parser holds back until it knows whether a tag follows. The held suffix is
/// always ASCII (a prefix of an ASCII tag), so the result is a safe byte offset.
pub fn hold_back(text: &str, tags: &[&str]) -> usize {
    let text_bytes = text.as_bytes();
    let mut best = 0;
    for tag in tags {
        let tag_bytes = tag.as_bytes();
        let max_prefix = tag_bytes.len().saturating_sub(1);
        for n in (1..=max_prefix).rev() {
            if text_bytes.len() >= n && &text_bytes[text_bytes.len() - n..] == &tag_bytes[..n] {
                if n > best {
                    best = n;
                }
                break; // longest proper prefix of this tag that matches
            }
        }
    }
    best
}

// ─── Tests ───────────────────────────────────────────────────────────────────
