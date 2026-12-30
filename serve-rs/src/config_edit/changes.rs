#[allow(unused_imports)]
use super::*;

/// `config_edit.by_hand_text`: the refusal of `by_hand` keys, with where a person sets the first of them.
pub fn by_hand_text(keys: &[String]) -> String {
    let key = &keys[0];
    let command_line_scope = flag_table::load()
        .get("server")
        .and_then(|s| s.get(key))
        .and_then(flag_table::facts)
        .and_then(|f| f.get("scope"))
        .and_then(|s| s.as_str())
        == Some("command-line");
    let where_to = if API_KEYS.contains(&key.as_str()) {
        "only on the command line, with --api-key or --api-key-file; a config file can't hold an API key"
    } else if command_line_scope {
        "on the command line only"
    } else {
        let block = if SERVER_KEYS.contains(key) {
            "under \"server\""
        } else {
            "in the model's entry or under \"engine\""
        };
        return format!(
            "{} can't be changed from the chat. Tell the user to set it by hand in the config file {block}, \
or on the command line with --{key}",
            keys.join(", ")
        );
    };
    format!(
        "{} can't be changed from the chat. Tell the user to set it by hand {where_to}",
        keys.join(", ")
    )
}

/// `config_edit.checked_changes`: the proposed changes under the table's spelling of each key; `Err`,
/// worded for the model that proposed them, for a key or value the block does not take. `block`:
/// "engine", "server" or "entry".
pub fn checked_changes(block: &str, changes: &Value) -> Result<Vec<(String, Value)>, String> {
    let obj = match changes.as_object() {
        Some(obj) if !obj.is_empty() => obj,
        _ => return Err(format!("changes must be an object of config keys and their new values, {EXAMPLE}")),
    };
    if obj.len() > MAX_CHANGES {
        return Err(format!("at most {MAX_CHANGES} keys in one call"));
    }
    let allowed: &HashSet<String> = match block {
        "server" => &SERVER_KEYS,
        "engine" => &ENGINE_KEYS,
        _ => &ENTRY_KEYS,
    };
    let mut out: Vec<(String, Value)> = Vec::new();
    for (given, value) in obj {
        let key = config_name(given);
        if BY_HAND.contains(&key) {
            return Err(by_hand_text(&[key]));
        }
        if !allowed.contains(&key) {
            if SERVER_KEYS.contains(&key) || ENTRY_KEYS.contains(&key) {
                let which = if SERVER_KEYS.contains(&key) {
                    "the whole server: use target server"
                } else if entry_options().contains(&key) {
                    "one model: use its name as target"
                } else {
                    "a model: use target engine, or the name of one model"
                };
                return Err(format!("{key} is a setting of {which}"));
            }
            let mut candidates: Vec<String> = Vec::new();
            let mut seen = HashSet::new();
            for candidate in allowed.iter().chain(SERVER_KEYS.iter()).chain(ENTRY_KEYS.iter()) {
                if !BY_HAND.contains(candidate) && seen.insert(candidate.clone()) {
                    candidates.push(candidate.clone());
                }
            }
            candidates.sort();
            let near = get_close_matches(&key, &candidates, 3, 0.6);
            let shown = py_repr(&Value::String(key.chars().take(80).collect()));
            return Err(if near.is_empty() {
                format!("{shown} is not a setting: look the key up with search_docs")
            } else {
                format!("{shown} is not a setting; did you mean {}?", near.join(" or "))
            });
        }
        if out.iter().any(|(already, _)| *already == key) {
            return Err(format!("{key} is given twice"));
        }
        if key == "model" && value.is_null() {
            return Err(
                "an entry needs its model: to remove the whole entry send remove: true and no changes".to_string(),
            );
        }
        if !value.is_null() {
            checked_value(&key, value)?;
        }
        out.push((key, value.clone()));
    }
    Ok(out)
}

/// `models[N]`, as [`find_target`] reads a place.
pub(super) static MODELS_PLACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^models\[(\d{1,4})\]$").unwrap());

/// The last `/`- or `\`-separated piece of an entry's model path.
pub(super) fn model_base(entry: &Value) -> String {
    let text = match entry.get("model") {
        Some(value) => py_str_of(value),
        None => String::new(),
    };
    text.rsplit(|c| c == '/' || c == '\\').next().unwrap_or("").to_string()
}

/// `config_edit.entry_name`: the alias when the entry has one, else the model file's name.
pub(super) fn entry_name(entry: &Value) -> String {
    let alias = match entry.get("alias") {
        Some(value) if py_truthy(value) => py_str_of(value),
        _ => String::new(),
    };
    if !alias.is_empty() {
        return alias;
    }
    model_base(entry)
}

/// `config_edit.find_target`: the block a proposal names: "engine", "server", "new", or a model entry's
/// index, by its alias, its file, the name the server lists it under (`served`: (name, file name) of
/// each entry at start) or its place, models[N].
pub fn find_target(target: &Value, models: &[Value], served: &[(String, String)]) -> Result<Target, String> {
    if let Some(name) = target.as_str() {
        if BLOCKS.contains(&name) {
            return Ok(Target::Block(name.to_string()));
        }
        if name == "new" {
            return Ok(Target::New);
        }
    }
    let want = match target.as_str() {
        Some(name) if !py_trim(name).is_empty() => py_trim(name).to_string(),
        _ => return Err("target must be \"engine\", \"server\", \"new\" or a model's name".to_string()),
    };
    if let Some(caps) = MODELS_PLACE.captures(&want) {
        if let Ok(index) = caps[1].parse::<usize>() {
            if index < models.len() {
                return Ok(Target::Index(index));
            }
        }
    }
    let base: Vec<String> = models.iter().map(model_base).collect();
    let same_length = served.len() == models.len();
    let mut listed: Vec<Option<String>> = Vec::new();
    for ((name, file), file_base) in served.iter().zip(base.iter()) {
        listed.push(if same_length && file == file_base {
            Some(name.clone())
        } else {
            None
        });
    }
    if listed.is_empty() {
        listed = vec![None; models.len()];
    }
    let want_lower = want.to_lowercase();
    let lists: Vec<Vec<Option<String>>> = vec![
        models
            .iter()
            .map(|m| m.get("alias").and_then(|v| v.as_str()).map(str::to_string))
            .collect(),
        models
            .iter()
            .map(|m| m.get("model").and_then(|v| v.as_str()).map(str::to_string))
            .collect(),
        listed,
        base.iter().map(|b| Some(b.clone())).collect(),
        base.iter()
            .map(|b| Some(b.rsplit_once('.').map_or(b.as_str(), |(head, _)| head).to_string()))
            .collect(),
    ];
    for names in lists {
        let found: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| name.as_ref().map_or(false, |name| name.to_lowercase() == want_lower))
            .map(|(index, _)| index)
            .collect();
        if found.len() == 1 {
            return Ok(Target::Index(found[0]));
        }
        if !found.is_empty() {
            let parts: Vec<String> = found
                .iter()
                .map(|index| format!("models[{index}] ({})", entry_name(&models[*index])))
                .collect();
            return Err(format!(
                "{} entries are called {want}. Use one of these as target: {}",
                found.len(),
                parts.join(", ")
            ));
        }
    }
    let mut names: Vec<String> = vec!["engine".to_string(), "server".to_string()];
    let mut seen: HashSet<String> = names.iter().cloned().collect();
    for model in models {
        let name = entry_name(model);
        if seen.insert(name.clone()) {
            names.push(name);
        }
    }
    let shown = py_repr(&Value::String(want.chars().take(80).collect()));
    Err(format!(
        "no model is called {shown}. Use one of these as target: {}, or \"new\" to add one",
        names.join(", ")
    ))
}


