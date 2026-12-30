use super::*;

// ---------------------------------------------------------------------------
// The engine-flag validation + startup-items cluster (`serve/config.py`). These check the words a config file or
// the command line carries against the flag table and render them as the engine's startup line. The CLI half that
// calls them (`config_check.problems`, the server's start-up) is not ported yet, so for now they are exercised
// only by the tests below.
// ---------------------------------------------------------------------------

/// `config.ENGINE_FLAGS`: the engine section of the flag table, `{key: entry}`.
pub(super) fn engine_flags() -> Option<&'static BTreeMap<String, Toml>> {
    flag_table::load().get("engine")
}

/// One field of an engine flag's `flag` table, `None` when absent: `flag_table.facts(entry).get(key)`.
pub(super) fn engine_fact<'a>(entry: &'a Toml, key: &str) -> Option<&'a Toml> {
    flag_table::facts(entry)
        .and_then(|facts| facts.as_table())
        .and_then(|table| table.get(key))
}

/// The whole-number word test of `check_engine_values`: `re.fullmatch(r"-?[0-9]+", text)`.
pub(super) static WHOLE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A-?[0-9]+\z").unwrap());

/// `config.INTEGER_RANGES[kind]`: the bounds a `--flag N` whole number must fall inside.
pub(super) fn integer_range(kind: &str) -> (i64, i64) {
    match kind {
        "int" => (-(1i64 << 31), (1i64 << 31) - 1),
        _ => (i64::MIN, i64::MAX), // "i64"
    }
}

/// `config.COUNT_LIMITS.get(limit, (1 << 63) - 1)`: the ceiling of a `count` flag's value.
pub(super) fn count_limit(limit: Option<&str>) -> i64 {
    match limit {
        Some("i32") => (1i64 << 31) - 1,
        Some("mib") => i64::MAX / (1024i64 * 1024),
        _ => i64::MAX,
    }
}

/// ValueError naming the first flag (a word starting with `--`) the engine rejects; value words are not names
/// (unchecked when the binary is unreadable). `check_engine_flags` in `serve/config.py`.
pub fn check_engine_flags(
    words: &[String],
    known: Option<&HashSet<String>>,
    where_: &str,
) -> Result<(), String> {
    for word in words {
        if matches!(word.as_str(), "--gpu" | "--gpu-mode" | "--gpu-share") {
            let bare = word.get(2..).unwrap_or("");
            return Err(format!(
                "{where_}: {bare} is a server setting ({word}, or \"{bare}\" in a model entry)"
            ));
        }
        if let Some(known) = known {
            if word.starts_with("--") && !known.contains(word) {
                let flag_name = word.get(2..).unwrap_or("");
                let models: Vec<String> = engine_flags()
                    .and_then(|engine| engine.get(flag_name))
                    .and_then(|entry| engine_fact(entry, "models"))
                    .and_then(|models| models.as_array())
                    .map(|models| {
                        models
                            .iter()
                            .filter_map(|model| model.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                if !models.is_empty() {
                    // a flag of the table whose models this build left out (BASALT_MODELS)
                    return Err(format!(
                        "{where_}: {word} is for {}, which this engine build left out",
                        models.join(", ")
                    ));
                }
                return Err(format!("{where_}: {word} is not an engine flag"));
            }
        }
    }
    Ok(())
}

/// ValueError for an engine flag whose whole-number word the engine would refuse, worded as the engine words it;
/// `group` is one [flag, value, ...] from engine_groups. A value below an int flag's minimum is accepted: the
/// engine raises it to that minimum. `check_engine_values` in `serve/config.py`.
pub fn check_engine_values(group: &[String], where_: &str) -> Result<(), String> {
    let entry = if !group.is_empty() && group[0].starts_with("--") {
        let flag_name = group[0].get(2..).unwrap_or("");
        engine_flags().and_then(|engine| engine.get(flag_name))
    } else {
        None
    };
    let kind = entry
        .and_then(|entry| engine_fact(entry, "type"))
        .and_then(|kind| kind.as_str())
        .unwrap_or("");
    if !matches!(kind, "int" | "i64" | "count") || group.len() != 2 {
        return Ok(());
    }
    let flag = &group[0];
    let text = &group[1];
    let limit = entry
        .and_then(|entry| engine_fact(entry, "limit"))
        .and_then(|limit| limit.as_str());
    let ok = if !WHOLE_WORD.is_match(text) {
        false
    } else {
        match text.parse::<i64>() {
            // a word past i64 is past every range above, so a parse failure is out of range, not a syntax error
            Ok(number) => {
                if kind == "count" {
                    0 <= number && number <= count_limit(limit)
                } else {
                    let (low, high) = integer_range(kind);
                    low <= number && number <= high
                }
            }
            Err(_) => false,
        }
    };
    if ok {
        return Ok(());
    }
    let reason = if kind == "count" {
        "needs a nonnegative integer within range"
    } else {
        "needs an integer within range"
    };
    Err(format!("{where_}: {flag} {reason}"))
}

/// `words` as [flag, value, ...] groups, each starting at a word that begins with `--`. `engine_groups` in
/// `serve/config.py`.
pub fn engine_groups(words: &[String]) -> Vec<Vec<String>> {
    let mut groups: Vec<Vec<String>> = Vec::new();
    for word in words {
        if word.starts_with("--") || groups.is_empty() {
            groups.push(vec![word.clone()]);
        } else if let Some(last) = groups.last_mut() {
            last.push(word.clone());
        }
    }
    groups
}

/// The names the start line shows some engine flags under: `{key: label}` for every engine flag the table labels.
/// `config.ENGINE_NAMES`.
pub(super) fn engine_names() -> &'static HashMap<String, String> {
    static NAMES: OnceLock<HashMap<String, String>> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut names = HashMap::new();
        if let Some(engine) = engine_flags() {
            for (key, entry) in engine {
                if let Some(label) = engine_fact(entry, "label").and_then(|label| label.as_str()) {
                    names.insert(key.clone(), label.to_string());
                }
            }
        }
        names
    })
}

/// A -mib or -gib flag's unit follows its value. `config.UNIT_SUFFIXES`.
pub(super) const UNIT_SUFFIXES: [(&str, &str); 2] = [("-mib", "MiB"), ("-gib", "GiB")];

/// One engine flag with its values as `name=value`; a switch is its bare name. `engine_item` in `serve/config.py`.
pub fn engine_item(group: &[String]) -> String {
    let flag = group[0].get(2..).unwrap_or("");
    let values = &group[1..];
    let unit = UNIT_SUFFIXES
        .iter()
        .find(|(suffix, _)| flag.ends_with(suffix) && values.len() == 1)
        .map(|(_, unit)| *unit)
        .unwrap_or("");
    // an unlabelled -mib/-gib flag is shown under its name less the unit suffix
    let default_name = if unit.is_empty() {
        flag
    } else {
        flag.get(..flag.len().saturating_sub(4)).unwrap_or("")
    };
    let name = engine_names().get(flag).map(String::as_str).unwrap_or(default_name);
    if values.is_empty() {
        name.to_string()
    } else {
        format!("{}={}{}", name, values.join(","), unit)
    }
}

/// The engine words from --config and the command line as key=value items for a model's startup line, a flag given
/// twice shown once with the value that wins. `grammar` is (on, origin), None when left at its default. The
/// conversation folder shows only with --debug. `start_items` in `serve/config.py`.
pub fn start_items(
    file_words: &[String],
    cli_words: &[String],
    grammar: Option<(bool, String)>,
    debug: bool,
) -> Vec<String> {
    let mut groups = engine_groups(file_words);
    groups.extend(engine_groups(cli_words));
    let mut last: HashMap<String, usize> = HashMap::new();
    for (position, group) in groups.iter().enumerate() {
        last.insert(group[0].clone(), position);
    }
    let mut items: Vec<String> = Vec::new();
    for (position, group) in groups.iter().enumerate() {
        let flag = group[0].as_str();
        let last_position = last.get(flag).copied().unwrap_or(position + 1);
        if last_position != position || (flag == "--conversation-cache-dir" && !debug) {
            continue;
        }
        items.push(engine_item(group));
    }
    if let Some((on, _origin)) = grammar {
        items.push(format!("grammar={}", if on { "on" } else { "off" }));
    }
    items
}





