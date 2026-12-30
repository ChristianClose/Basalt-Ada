use super::*;

// ---------------------------------------------------------------------------
// Pure config helpers (serve/config.py): the config-key naming, the secret-hiding surface and the argparse value
// converters. These are the dependency-free half of config.py's command-line machinery; the argparse parser itself
// (`build_parser` / `parse_settings` / `model_settings` / `server_options`) is a later slice.
// ---------------------------------------------------------------------------

/// `config_name` in `serve/config.py`: a setting's key as its flag-table name.
pub fn config_name(key: &str) -> String {
    let s = key.trim().to_lowercase().replace('_', "-");
    match s.strip_prefix("--") {
        Some(rest) => rest.to_string(),
        None => s,
    }
}

/// Settings whose name may hold a secret, as `config.SECRET_WORDS`.
pub(super) const SECRET_WORDS: [&str; 6] = ["key", "apikey", "token", "secret", "password", "passwd"];
/// Stands for a secret's value wherever a person or a model reads the settings, as `config.HIDDEN`.
pub const HIDDEN: &str = "(hidden)";

/// A `&str` as Python's `repr()` prints it (single quotes), the `{value!r}` of these converters' messages.
pub(super) fn py_repr_str(text: &str) -> String {
    py_repr(&Value::String(text.to_string()))
}

/// `([a-z0-9])([A-Z])` -> `\1-\2`, the camelCase boundary split of `secret_name`.
pub(super) static CAMEL_BOUNDARY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([a-z0-9])([A-Z])").unwrap());
/// `[^a-z0-9]+`, the word separator of `secret_name`.
pub(super) static NON_ALNUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^a-z0-9]+").unwrap());

/// A setting whose name may hold a secret (api-key, key, token, password, in any spelling): its value is never shown.
/// The engine's own flags hold none (`turn-token` is a token's number), so they are exempt. `secret_name` in
/// `serve/config.py`.
pub fn secret_name(name: &str) -> bool {
    let dashed = CAMEL_BOUNDARY.replace_all(name, "$1-$2").to_lowercase();
    let has_secret_word = NON_ALNUM
        .split(&dashed)
        .any(|word| SECRET_WORDS.contains(&word));
    let engine_exempts = flag_table::load()
        .get("engine")
        .map_or(false, |engine| engine.contains_key(&config_name(name)));
    has_secret_word && !engine_exempts
}

/// `value` with the value of every field whose name may hold a secret hidden, at any depth.
/// `without_secrets` in `serve/config.py`.
pub fn without_secrets(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut out = Map::new();
            for (key, v) in map {
                let hidden = if secret_name(key) {
                    Value::String(HIDDEN.to_string())
                } else {
                    without_secrets(v)
                };
                out.insert(key.clone(), hidden);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(without_secrets).collect()),
        other => other.clone(),
    }
}

/// Command-line words with the value of every flag whose name may hold a secret hidden.
/// `words_without_secrets` in `serve/config.py`.
pub fn words_without_secrets(words: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let word = &words[i];
        // Python's `words[i].partition("=")`
        let (flag, has_eq) = match word.split_once('=') {
            Some((flag, _)) => (flag, true),
            None => (word.as_str(), false),
        };
        out.push(word.clone());
        if flag.starts_with('-') && secret_name(flag.trim_start_matches('-')) {
            if has_eq {
                let last = out.last_mut().expect("just pushed");
                *last = format!("{flag}={HIDDEN}");
            } else if i + 1 < words.len() && !words[i + 1].starts_with("--") {
                out.push(HIDDEN.to_string());
                i += 1;
            }
        }
        i += 1;
    }
    out
}

/// The engine words that make grammar enforcement available, as `config.grammar_words`: `--grammar on` whenever the
/// engine binary has the flag, else nothing.
#[allow(dead_code)] // staged: the engine command builder adds grammar enforcement with these words.
pub fn grammar_words(known: Option<&[String]>) -> Vec<String> {
    match known {
        Some(words) if words.iter().any(|word| word == "--grammar") => {
            vec!["--grammar".to_string(), "on".to_string()]
        }
        _ => Vec::new(),
    }
}

/// The unknown command-line words, which go to the engine as typed: it parses its own flags and their values. A
/// `--flag=VALUE` word is split in two, as the engine has no `=` form. A leading word that is not a flag is a
/// `ValueError` (the `Err`). `split_engine_extras` in `serve/config.py`.
pub fn split_engine_extras(extras: &[String]) -> Result<Vec<String>, String> {
    if let Some(first) = extras.first() {
        if !(first.starts_with("--") && first.chars().count() > 2) {
            return Err(format!("unexpected {}", py_repr_str(first)));
        }
    }
    let mut out: Vec<String> = Vec::new();
    for word in extras {
        match word.split_once('=') {
            // an `=` form of a `--flag`: the engine has no `=` form, so split it in two
            Some((flag, value)) if word.starts_with("--") && flag.chars().count() > 2 => {
                out.push(flag.to_string());
                out.push(value.to_string());
            }
            _ => out.push(word.clone()),
        }
    }
    Ok(out)
}

/// An `answer-room` value: `auto`, or a whole number of tokens. The counterpart of `config.answer_room`'s `str | int`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnswerRoom {
    Auto,
    Tokens(i64),
}

/// argparse type: a token count, a whole number >= 0 (0: none). `budget_count` in `serve/config.py`; the
/// `ArgumentTypeError` is the `Err`.
pub fn budget_count(text: &str) -> Result<i64, String> {
    match text.trim().parse::<i64>() {
        Ok(n) if n >= 0 => Ok(n),
        Ok(n) => Err(format!("expected a whole number >= 0, not {n}")),
        Err(_) => Err(format!("expected a whole number >= 0, not {}", py_repr_str(text))),
    }
}

/// argparse type: auto, or a whole number of tokens >= 0 (0: none). `answer_room` in `serve/config.py`.
pub fn answer_room(text: &str) -> Result<AnswerRoom, String> {
    if text == "auto" {
        return Ok(AnswerRoom::Auto);
    }
    match text.trim().parse::<i64>() {
        Ok(n) if n >= 0 => Ok(AnswerRoom::Tokens(n)),
        Ok(n) => Err(format!("expected auto or a whole number of tokens >= 0, not {n}")),
        Err(_) => Err(format!(
            "expected auto or a whole number of tokens >= 0, not {}",
            py_repr_str(text)
        )),
    }
}

/// argparse type: a per-million-token price in USD, a finite number >= 0. `cost_rate` in `serve/config.py`.
pub fn cost_rate(text: &str) -> Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Ok(v),
        _ => Err(format!("expected a non-negative number, not {}", py_repr_str(text))),
    }
}

/// argparse type: a video's token budget, a whole number from 64 to 262144. `video_tokens` in `serve/config.py`.
pub fn video_tokens(text: &str) -> Result<i64, String> {
    match text.trim().parse::<i64>() {
        Ok(n) if (64..=262_144).contains(&n) => Ok(n),
        Ok(n) => Err(format!("expected a whole number from 64 to 262144, not {n}")),
        Err(_) => Err(format!(
            "expected a whole number from 64 to 262144, not {}",
            py_repr_str(text)
        )),
    }
}

/// argparse type: on, full, or a count of tokens: a whole number, with k (x1000) or M (x1000000).
/// `kv_pool_setting` in `serve/config.py`. The count is `[1-9][0-9]{0,11}` (no leading zero, at most 12 digits)
/// with an optional `k`/`K`/`M`; surrounding whitespace is stripped.
pub fn kv_pool_setting(text: &str) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed == "on" || trimmed == "full" || KV_POOL_TOKEN.is_match(trimmed) {
        return Ok(trimmed.to_string());
    }
    Err(format!(
        "expected on, full or a count of tokens (300000, 300k, 1M; k is x1000, M is x1000000), not {}",
        py_repr_str(text)
    ))
}

/// A count of tokens with an optional k/M multiplier, `config.KV_POOL_TOKENS`.
pub(super) static KV_POOL_TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[1-9][0-9]{0,11}[kKM]?\z").unwrap());

/// `running_count`'s result: one slot count stays a plain number, one per pool card is a list (Python's
/// `int` vs `tuple`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunningCount {
    /// A single whole number of request slots.
    One(i64),
    /// One count per pool card, in the order of `--gpu`.
    Many(Vec<i64>),
}

/// `config.RUNNING_MAX`: the most slots, the flag table's `max-running` `max` (each engine refuses a start above
/// its own).
pub fn running_max() -> i64 {
    flag_table::load()
        .get("server")
        .and_then(|server| server.get("max-running"))
        .and_then(|entry| flag_table::facts(entry))
        .and_then(|facts| facts.as_table())
        .and_then(|table| table.get("max"))
        .and_then(|max| max.as_integer())
        .unwrap_or(64)
}

/// argparse type: a whole number of request slots, 1..RUNNING_MAX; or, for `gpu-mode pool`, one such number per
/// card in the order of `gpu` ("16,8"), returned as a list. `running_count` in `serve/config.py`. Deviation: a
/// part with underscores parses in Python's `int` but not in Rust's integer parse; slot counts never carry them.
pub fn running_count(text: &str) -> Result<RunningCount, String> {
    let max = running_max();
    let mut counts: Vec<i64> = Vec::new();
    for part in text.split(',') {
        let number = match part.trim().parse::<i64>() {
            Ok(number) => number,
            Err(_) => {
                return Err(format!(
                    "expected a whole number 1..{max}, or one per pool card (16,8), not {}",
                    py_repr_str(text)
                ))
            }
        };
        if !(1..=max).contains(&number) {
            return Err(format!("expected 1..{max}, not {number}"));
        }
        counts.push(number);
    }
    Ok(if counts.len() == 1 {
        RunningCount::One(counts[0])
    } else {
        RunningCount::Many(counts)
    })
}

// ---------------------------------------------------------------------------
// `engine_words`: a config entry to engine CLI words (`serve/config.py`). Booleans toggle switches; strings and
// numbers take one word; lists match the flag's argument count or are nonnegative integers joined by commas; the
// `ENGINE_PATHS` values resolve against the config file's directory. The CLI half that calls them is not ported
// yet, so for now they are exercised only by the tests below.
// ---------------------------------------------------------------------------

/// `config.ENGINE_PATHS`: engine flag values that are files relative to the config file.
pub(super) const ENGINE_PATHS: [&str; 1] = ["ablate"];

/// `config.ENGINE_COMMA_LISTS`: the engine flags whose list value is joined with commas.
pub(super) fn engine_comma_lists() -> &'static HashSet<String> {
    static LISTS: OnceLock<HashSet<String>> = OnceLock::new();
    LISTS.get_or_init(|| {
        let mut lists = HashSet::new();
        if let Some(engine) = engine_flags() {
            for (key, entry) in engine {
                if engine_fact(entry, "form").and_then(|form| form.as_str()) == Some("list") {
                    lists.insert(key.clone());
                }
            }
        }
        lists
    })
}

/// `config.ENGINE_VALUE_FORMS`: `{name: parts}` for the engine flags that take a fixed list of named values.
pub(super) fn engine_value_forms() -> &'static HashMap<String, Vec<String>> {
    static FORMS: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    FORMS.get_or_init(|| {
        let mut forms = HashMap::new();
        if let Some(engine) = engine_flags() {
            for (key, entry) in engine {
                if engine_fact(entry, "form").and_then(|form| form.as_str()) == Some("two") {
                    if let Some(parts) = engine_fact(entry, "parts").and_then(|parts| parts.as_array()) {
                        forms.insert(
                            key.clone(),
                            parts.iter().filter_map(|part| part.as_str().map(str::to_string)).collect(),
                        );
                    }
                }
            }
        }
        forms
    })
}

/// A value as a Python `int` (not a float, not a bool), else `None`. A float is told from an int by the `.` or
/// exponent in its JSON text, which serde_json keeps for floats and drops for ints.
pub(super) fn as_py_int(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    let text = number.to_string();
    if text.contains('.') || text.contains('e') || text.contains('E') {
        return None;
    }
    number.as_i64()
}

/// A value as Python's `str` of it: a string as it is, a number in its JSON text (which matches Python's `str`
/// for whole numbers, `x.0` for whole floats and the shortest round-trip for the rest).
pub(super) fn py_value_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// `json.dumps` with Python's default separators (`, ` and `: `), for the error messages that quote a value.
pub(super) fn py_json_dumps(value: &Value) -> String {
    match value {
        Value::Array(items) => format!("[{}]", items.iter().map(py_json_dumps).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!("{}: {}", serde_json::to_string(key).unwrap_or_default(), py_json_dumps(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// `os.path.expanduser` for the `~` forms a config path uses: `~` and `~/...` become the home directory.
pub(super) fn expand_user(path: &str) -> String {
    let home = match std::env::var_os("HOME") {
        Some(home) => home.to_string_lossy().into_owned(),
        None => return path.to_string(),
    };
    if path == "~" {
        home
    } else if let Some(rest) = path.strip_prefix("~/") {
        format!("{home}/{rest}")
    } else {
        path.to_string()
    }
}

/// A config entry to engine CLI words. `here` is the config file's directory, where the `ENGINE_PATHS` values
/// resolve; `None` leaves them as they are. `engine_words` in `serve/config.py`.
pub fn engine_words(key: &str, value: &Value, here: Option<&Path>) -> Result<Vec<String>, String> {
    let name = config_name(key);
    let flag = format!("--{name}");
    if let Value::Bool(on) = value {
        return Ok(if *on { vec![flag] } else { Vec::new() });
    }
    if engine_comma_lists().contains(&name) {
        if let Some(items) = value.as_array() {
            let all_nonnegative = items
                .iter()
                .all(|item| match as_py_int(item) {
                    Some(number) => number >= 0,
                    None => false,
                });
            if items.is_empty() || !all_nonnegative {
                return Err(format!(
                    "engine.{key}: expected a nonnegative integer or list of nonnegative integers, not {}",
                    py_repr(value)
                ));
            }
            return Ok(vec![flag, items.iter().map(py_value_str).collect::<Vec<_>>().join(",")]);
        }
        // not a list: falls through to the one-value path below
    }
    match engine_value_forms().get(name.as_str()) {
        Some(form) => {
            let matches = match value.as_array() {
                Some(items) => items.len() == form.len(),
                None => false,
            };
            if !matches {
                return Err(format!("{name} must be a list [{}], got {}", form.join(", "), py_json_dumps(value)));
            }
        }
        None => {
            if value.is_array() {
                return Err(format!("{name} takes one value, got {}", py_json_dumps(value)));
            }
        }
    }
    let items: Vec<&Value> = match value.as_array() {
        Some(items) => items.iter().collect(),
        None => vec![value],
    };
    for item in &items {
        let blank = py_value_str(item).trim().is_empty();
        if item.is_boolean() || !(item.is_string() || item.is_number()) || blank {
            return Err(format!(
                "engine.{key}: expected a string or number, or true/false for a switch, not {}",
                py_repr(value)
            ));
        }
    }
    let words = if ENGINE_PATHS.contains(&name.as_str()) {
        items
            .iter()
            .map(|item| match here {
                Some(here) => here.join(expand_user(&py_value_str(item))).to_string_lossy().into_owned(),
                None => py_value_str(item),
            })
            .collect::<Vec<_>>()
    } else {
        items.iter().map(|item| py_value_str(item)).collect()
    };
    let mut out = vec![flag];
    out.extend(words);
    Ok(out)
}

