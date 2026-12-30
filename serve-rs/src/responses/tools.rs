#[allow(unused_imports)]
use super::*;

/// The tools a Responses request declares, as the chat path takes them.
#[derive(Debug, Clone)]
pub struct ToolOutcome {
    /// The template tools (None: none declared or `tool_choice` "none").
    pub tools: Option<Vec<Value>>,
    /// `{template name: (namespace, name, kind)}` — what a flat name resolves to.
    pub names: HashMap<String, ToolDecl>,
    /// The hosted tool types left out.
    pub skipped: Vec<String>,
}

/// Flatten a tool declaration into the template's tool form and record what its flat name resolves
/// to. Mirrors the nested `add` in `request_tools`.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_tool(
    tools: &mut Vec<Value>,
    names: &mut HashMap<String, ToolDecl>,
    tool: &Value,
    param: &str,
    namespace: Option<&str>,
    ns_description: &str,
) -> Result<(), ResponseError> {
    let Some(obj) = tool.as_object() else {
        return Err(ResponseError::new("expected a tool object", Some(param), None));
    };
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
    let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Err(ResponseError::new("a tool needs a name", Some(&format!("{param}.name")), None));
    };
    let flat = match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}.{name}"),
        _ => name.to_string(),
    };
    if names.get(&flat) == Some(&tool_search_decl()) {
        return Err(ResponseError::new(
            "tool_search conflicts with a declared tool",
            Some(&format!("{param}.name")),
            None,
        ));
    }
    let description_raw = obj.get("description");
    if let Some(description) = description_raw {
        if !description.is_null() && !description.is_string() {
            return Err(ResponseError::new(
                "tool description must be a string",
                Some(&format!("{param}.description")),
                None,
            ));
        }
    }
    let mut description = description_raw
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    if !ns_description.is_empty() {
        description = format!(
            "{ns_description}{}",
            if description.is_empty() {
                String::new()
            } else {
                format!("\n\n{description}")
            }
        );
    }
    let params_out;
    if kind == "function" {
        let params = obj.get("parameters");
        if let Some(params) = params {
            if !params.is_null() && !params.is_object() {
                return Err(ResponseError::new(
                    format!("tool \"{name}\": \"parameters\" must be an object (its JSON schema)"),
                    Some(&format!("{param}.parameters")),
                    None,
                ));
            }
        }
        if let Some(params) = params.and_then(Value::as_object) {
            if let Some(properties) = params.get("properties").filter(|value| !value.is_null()) {
                if !properties.is_object() {
                    return Err(ResponseError::new(
                        format!("tool \"{name}\": \"parameters.properties\" must be an object"),
                        Some(&format!("{param}.parameters.properties")),
                        None,
                    ));
                }
            }
        }
        params_out = match params {
            Some(params) if params.is_object() && !params.as_object().unwrap().is_empty() => params.clone(),
            _ => json!({"type": "object", "properties": {}}),
        };
    } else {
        let fmt = obj.get("format").and_then(Value::as_object);
        if let Some(fmt) = fmt {
            let is_grammar = fmt.get("type").and_then(Value::as_str) == Some("grammar");
            let definition = fmt.get("definition").filter(|value| is_truthy(value));
            if is_grammar {
                if let Some(definition) = definition {
                    let definition = definition.as_str().ok_or_else(|| {
                        ResponseError::new(
                            "custom tool grammar definition and syntax must be strings",
                            Some(&format!("{param}.format")),
                            None,
                        )
                    })?;
                    let syntax_display = match fmt.get("syntax") {
                        None => String::new(),
                        Some(value) if value.is_null() => String::new(),
                        Some(value) => value
                            .as_str()
                            .ok_or_else(|| {
                                ResponseError::new(
                                    "custom tool grammar definition and syntax must be strings",
                                    Some(&format!("{param}.format")),
                                    None,
                                )
                            })?
                            .to_string(),
                    };
                    description.push_str(&format!(
                        "\n\nThe input must follow this {syntax_display} grammar:\n{definition}"
                    ));
                }
            }
        }
        params_out = json!({
            "type": "object",
            "properties": {"input": {"type": "string", "description": "the raw input"}},
            "required": ["input"],
        });
    }
    tools.push(json!({"name": flat, "description": description, "parameters": params_out}));
    names.insert(
        flat,
        (
            namespace.map(str::to_string),
            name.to_string(),
            kind.to_string(),
        ),
    );
    Ok(())
}

/// Re-advertise a tool an earlier `tool_search_output` found. Mirrors the nested `redeclare` in
/// `request_tools`.
pub(super) fn redeclare(
    entry: &Value,
    namespace: Option<&str>,
    ns_description: &str,
    tools: &mut Vec<Value>,
    names: &mut HashMap<String, ToolDecl>,
) -> Result<(), ResponseError> {
    let Some(obj) = entry.as_object() else {
        return Ok(());
    };
    if obj.get("type").and_then(Value::as_str) == Some("namespace") {
        let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
        let members = obj.get("tools").and_then(Value::as_array);
        let description = obj.get("description").and_then(Value::as_str).unwrap_or("");
        if namespace.is_none() {
            if let (Some(name), Some(members)) = (name, members) {
                for member in members {
                    redeclare(member, Some(name), description, tools, names)?;
                }
            }
        }
        return Ok(());
    }
    let type_ok = match obj.get("type") {
        None | Some(Value::Null) => true,
        Some(value) => value.as_str() == Some("function"),
    };
    if !type_ok {
        return Ok(());
    }
    let name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
    let Some(name) = name else {
        return Ok(());
    };
    let flat = match namespace {
        Some(namespace) if !namespace.is_empty() => format!("{namespace}.{name}"),
        _ => name.to_string(),
    };
    if names.contains_key(&flat) {
        return Ok(());
    }
    let params = obj.get("parameters").filter(|params| params.is_object()).cloned();
    let description = obj.get("description").and_then(Value::as_str).unwrap_or("");
    let synth = json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": params.unwrap_or(Value::Null),
    });
    add_tool(tools, names, &synth, "input.tool_search_output.tools", namespace, ns_description)
}

/// The tools a Responses request declares. Mirrors `request_tools` in `api/responses.py`.
pub fn request_tools(req: &Value) -> Result<ToolOutcome, ResponseError> {
    let mut tools: Vec<Value> = Vec::new();
    let mut names: HashMap<String, ToolDecl> = HashMap::new();
    let mut skipped: Vec<String> = Vec::new();
    let given: Vec<Value> = match req.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) if !is_truthy(value) => Vec::new(),
        Some(value) => value
            .as_array()
            .ok_or_else(|| ResponseError::new("tools must be an array", Some("tools"), None))?
            .clone(),
    };
    let mut declared: Vec<(Value, String)> = given
        .iter()
        .enumerate()
        .map(|(index, tool)| (tool.clone(), format!("tools[{index}]")))
        .collect();
    if req.get("tools").is_none() {
        let mut seen: Vec<Value> = Vec::new();
        if let Some(Value::Array(input_items)) = req.get("input") {
            for (i, item) in input_items.iter().enumerate() {
                let Some(obj) = item.as_object() else { continue };
                if obj.get("type").and_then(Value::as_str) != Some("additional_tools") {
                    continue;
                }
                let extra = obj
                    .get("tools")
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        ResponseError::new(
                            "additional_tools tools must be an array",
                            Some(&format!("input[{i}].tools")),
                            None,
                        )
                    })?;
                for (j, tool) in extra.iter().enumerate() {
                    if seen.contains(tool) {
                        continue;
                    }
                    seen.push(tool.clone());
                    declared.push((tool.clone(), format!("input[{i}].tools[{j}]")));
                }
            }
        }
    }

    for (tool, param) in &declared {
        let Some(obj) = tool.as_object() else {
            return Err(ResponseError::new("expected a tool object", Some(param), None));
        };
        let type_value = obj.get("type");
        let kind = type_value.and_then(Value::as_str);
        if kind == Some("function") || kind == Some("custom") {
            add_tool(&mut tools, &mut names, tool, param, None, "")?;
        } else if kind == Some("namespace") {
            let ns_name = obj.get("name").and_then(Value::as_str).filter(|name| !name.is_empty());
            let Some(ns_name) = ns_name else {
                return Err(ResponseError::new(
                    "a namespace needs a name",
                    Some(&format!("{param}.name")),
                    None,
                ));
            };
            let ns_desc = obj.get("description");
            if let Some(ns_desc) = ns_desc {
                if !ns_desc.is_null() && !ns_desc.is_string() {
                    return Err(ResponseError::new(
                        "namespace description must be a string",
                        Some(&format!("{param}.description")),
                        None,
                    ));
                }
            }
            let ns_tools = obj.get("tools");
            if let Some(ns_tools) = ns_tools {
                if !ns_tools.is_null() && !ns_tools.is_array() {
                    return Err(ResponseError::new(
                        "namespace tools must be an array",
                        Some(&format!("{param}.tools")),
                        None,
                    ));
                }
            }
            let ns_description = ns_desc.and_then(Value::as_str).unwrap_or("");
            if let Some(members) = obj.get("tools").and_then(Value::as_array) {
                for (j, member) in members.iter().enumerate() {
                    let member_obj = member.as_object();
                    let type_ok = member_obj.map_or(false, |member| {
                        match member.get("type") {
                            None => true,
                            Some(value) => {
                                value.as_str() == Some("function") || value.as_str() == Some("custom")
                            }
                        }
                    });
                    if !type_ok {
                        return Err(ResponseError::new(
                            "a namespace holds function tools",
                            Some(&format!("{param}.tools[{j}]")),
                            None,
                        ));
                    }
                    let mut merged = json!({"type": "function"});
                    if let Some(obj) = merged.as_object_mut() {
                        if let Some(member) = member_obj {
                            for (key, value) in member {
                                obj.insert(key.clone(), value.clone());
                            }
                        }
                    }
                    add_tool(
                        &mut tools,
                        &mut names,
                        &merged,
                        &format!("{param}.tools[{j}]"),
                        Some(ns_name),
                        ns_description,
                    )?;
                }
            }
        } else if kind == Some("tool_search") {
            let execution_ok = match obj.get("execution") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("client"),
            };
            if !execution_ok {
                skipped.push("tool_search".to_string());
                continue;
            }
            let name_ok = match obj.get("name") {
                None | Some(Value::Null) => true,
                Some(value) => value.as_str() == Some("tool_search"),
            };
            if !name_ok {
                return Err(ResponseError::new(
                    "the hosted tool_search has a fixed name",
                    Some(&format!("{param}.name")),
                    None,
                ));
            }
            if names.contains_key("tool_search") {
                return Err(ResponseError::new(
                    "tool_search conflicts with a declared tool",
                    Some(&format!("{param}.name")),
                    None,
                ));
            }
            let params = match obj.get("parameters") {
                Some(params) if params.is_object() => params.clone(),
                _ => json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query for deferred tools."},
                        "limit": {"type": "number", "description": "Maximum number of tools to return."},
                    },
                    "required": ["query"],
                }),
            };
            let description = obj
                .get("description")
                .and_then(Value::as_str)
                .filter(|description| !description.is_empty())
                .unwrap_or("Search the available deferred tools (apps, namespaces) by keyword");
            let synth = json!({
                "type": "function",
                "name": "tool_search",
                "description": description,
                "parameters": params,
            });
            add_tool(&mut tools, &mut names, &synth, param, None, "")?;
            names.insert("tool_search".to_string(), tool_search_decl());
        } else if type_value.map_or(false, |value| value.is_string()) {
            skipped.push(type_value.and_then(Value::as_str).unwrap_or("").to_string());
        } else {
            return Err(ResponseError::new("a tool needs a type", Some(&format!("{param}.type")), None));
        }
    }

    let tool_search_declared = names.get("tool_search") == Some(&tool_search_decl());
    if tool_search_declared {
        if let Some(Value::Array(input_items)) = req.get("input") {
            for item in input_items {
                if let Some(obj) = item.as_object() {
                    if obj.get("type").and_then(Value::as_str) == Some("tool_search_output") {
                        if let Some(found) = obj.get("tools").and_then(Value::as_array) {
                            for entry in found {
                                redeclare(entry, None, "", &mut tools, &mut names)?;
                            }
                        }
                    }
                }
            }
        }
    }

    if req.get("tool_choice").and_then(Value::as_str) == Some("none") {
        return Ok(ToolOutcome {
            tools: None,
            names,
            skipped,
        });
    }
    let ordered = if tools.is_empty() {
        None
    } else {
        Some(crate::openai::stable_tool_order_global(&tools))
    };
    Ok(ToolOutcome {
        tools: ordered,
        names,
        skipped,
    })
}
