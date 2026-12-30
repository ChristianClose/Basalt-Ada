use super::*;

// ===========================================================================
// The v2 config CLI half, config-FILE stack (serve/config.py): the flag-table
// path/scope sets, `config_dir` / `read_config` / `option_words` /
// `load_config_file` / `settings_view` and the `ModelEntry` / `ConfigFile` they
// produce. `engine_flags_of` / `engine_build_of` (which run the engine binary)
// and `model_settings` / `config_check` are later slices. Deviations: an
// unreadable file is reported as `cannot read: <io error>` (Python's
// `e.strerror or e`); `option_words` resolves a `CONFIG_PATHS` value with the
// same `here / expanduser(item)` as Python's `Path.__truediv__`.
// ===========================================================================

pub(super) fn scope_options(scope: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    if let Some(server) = flag_table::load().get("server") {
        for (key, entry) in server {
            if let Some(facts) = flag_table::facts(entry) {
                if facts.get("scope").and_then(|s| s.as_str()) == Some(scope) {
                    out.insert(key.clone());
                }
            }
        }
    }
    out
}

/// `config.CONFIG_PATHS`: the server options whose value is a file relative to the config file.
pub(super) static CONFIG_PATHS: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let mut out = HashSet::new();
    if let Some(server) = flag_table::load().get("server") {
        for (key, entry) in server {
            if let Some(facts) = flag_table::facts(entry) {
                if facts.get("path").and_then(|p| p.as_bool()).unwrap_or(false) {
                    out.insert(key.clone());
                }
            }
        }
    }
    out
});

/// `config.ENTRY_OPTIONS`: server options set inside a model entry (`scope = "model-entry"`).
pub(super) static ENTRY_OPTIONS: LazyLock<HashSet<String>> = LazyLock::new(|| scope_options("model-entry"));
/// `config.MODEL_OPTIONS`: server options an entry or the shared "engine" may set (`scope = "entry"`).
pub(super) static MODEL_OPTIONS: LazyLock<HashSet<String>> = LazyLock::new(|| scope_options("entry"));

/// `config.ENTRY_OPTIONS` as a set — `config_edit`'s key tables are built from it.
pub(crate) fn entry_options() -> &'static HashSet<String> {
    &ENTRY_OPTIONS
}

/// `config.MODEL_OPTIONS` as a set — `config_edit`'s key tables are built from it.
pub(crate) fn model_options() -> &'static HashSet<String> {
    &MODEL_OPTIONS
}

/// `os.path.abspath` then normalise: absolute against the cwd, `.`/`..` collapsed, symlinks left alone.
pub(super) fn norm_abs(path: &str) -> PathBuf {
    let p = Path::new(path);
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(p)
    };
    let mut norm = PathBuf::new();
    for comp in abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                norm.pop();
            }
            other => norm.push(other.as_os_str()),
        }
    }
    norm
}

/// `config.config_dir`: the directory a config file's relative paths resolve against.
pub fn config_dir(path: &str) -> PathBuf {
    norm_abs(path).parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
}

/// A JSON value as Python's `str()` renders it (a string as itself, a number as its text).
pub(super) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// A JSON number holding a whole value (Python's `isinstance(value, int)`, booleans excluded).
pub(super) fn is_int_value(v: &Value) -> bool {
    matches!(v, Value::Number(n) if n.is_i64() || n.is_u64())
}

/// An `answer-room` as the command line carries it: `auto` or the token count.
pub(super) fn answer_room_text(room: AnswerRoom) -> String {
    match room {
        AnswerRoom::Auto => "auto".to_string(),
        AnswerRoom::Tokens(n) => n.to_string(),
    }
}

/// `config.read_config`: the file's object, of this format and version; `Err` for anything else.
/// `text` stands for what the file holds: a change is checked before it is written.
pub fn read_config(path: &str, text: Option<&str>) -> Result<Value, String> {
    let raw: Value = match text {
        None => {
            let bytes = std::fs::read(path).map_err(|e| format!("cannot read: {e}"))?;
            let body: &[u8] = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
                &bytes[3..]
            } else {
                &bytes
            };
            let body = std::str::from_utf8(body).map_err(|e| format!("cannot read: {e}"))?;
            serde_json::from_str(&crate::config_json::without_comments(body))
                .map_err(|e| format!("not valid JSON: {e}"))?
        }
        Some(t) => serde_json::from_str(&crate::config_json::without_comments(t))
            .map_err(|e| format!("not valid JSON: {e}"))?,
    };
    if !raw.is_object() {
        return Err(format!(
            "expected {{\"version\": {CONFIG_VERSION}, \"server\": {{...}}, \"engine\": {{...}}, \"models\": [...]}}"
        ));
    }
    let raw_obj = raw.as_object().unwrap();
    let version = raw_obj.get("version").cloned().unwrap_or_else(|| Value::from(CONFIG_VERSION));
    if version.is_boolean() || !is_int_value(&version) {
        return Err("\"version\" must be a whole number".to_string());
    }
    let version = version.as_i64().unwrap_or(CONFIG_VERSION);
    if version > CONFIG_VERSION {
        return Err(format!("this is a v{version} config; this Basalt reads v{CONFIG_VERSION}"));
    }
    if version < CONFIG_VERSION || !raw_obj.contains_key("models") || raw_obj.contains_key("v") {
        let old = norm_abs(path);
        let stem = old.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let suffix = old.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
        let new = old.with_file_name(format!("{stem}.v{CONFIG_VERSION}{suffix}"));
        let script = root().join("tools/migrations/config_v1_to_v2.py");
        return Err(format!(
            "Basalt requires v{CONFIG_VERSION} config, please upgrade: python3 {} {} -o {}",
            script.display(),
            old.display(),
            new.display()
        ));
    }
    let mut extra: Vec<&String> = raw_obj
        .keys()
        .filter(|k| !matches!(k.as_str(), "version" | "server" | "engine" | "models"))
        .collect();
    if !extra.is_empty() {
        extra.sort();
        return Err(format!("unexpected key {}", py_repr_str(extra[0].as_str())));
    }
    Ok(raw)
}

/// `config.option_words`: the command-line words of one server option from a config file, so every
/// command-line check applies. `act` is the option's action; `here` the config file's directory.
pub fn option_words(where_: &str, key: &str, value: &Value, act: Action, here: &Path) -> Result<Vec<String>, String> {
    let name = config_name(key);
    let flag = format!("--{name}");
    if name == "vision" {
        return crate::vision::vision_mode(value)
            .map(|m| vec![flag, m])
            .map_err(|e| format!("{where_}.{key}: {e}"));
    }
    if name == "vision-exe" {
        return match value {
            Value::String(s) => Ok(vec![flag, s.clone()]),
            _ => Err(format!("{where_}.{key}: expected a string path")),
        };
    }
    if name == "answer-room" {
        if value.is_boolean() || !(matches!(value, Value::String(_)) || is_int_value(value)) {
            return Err(format!(
                "{where_}.{key}: \"auto\" or a whole number of tokens (0 = none), not {}",
                py_repr(value)
            ));
        }
        let text = py_str(value);
        return answer_room(&text)
            .map(|room| vec![flag, answer_room_text(room)])
            .map_err(|e| format!("{where_}.{key}: {e}"));
    }
    if (name == "gpu" || name == "gpu-share") && value.is_array() {
        let arr = value.as_array().unwrap();
        for x in arr {
            if !matches!(x, Value::Number(_)) {
                return Err(format!("{where_}.{key}: a number, a list of numbers or a string"));
            }
        }
        let joined = arr.iter().map(py_str).collect::<Vec<_>>().join(",");
        return Ok(vec![flag, joined]);
    }
    if name == "kv-pool" {
        if value.as_bool() == Some(true) {
            return Ok(vec![flag, "on".to_string()]);
        }
        if !(matches!(value, Value::String(_)) || is_int_value(value)) {
            return Err(format!(
                "{where_}.{key}: true, \"full\" or a count of tokens (300000, \"300k\", \"1M\"), not {}",
                py_repr(value)
            ));
        }
        let text = py_str(value);
        return kv_pool_setting(&text)
            .map(|s| vec![flag, s])
            .map_err(|e| format!("{where_}.{key}: {e}"));
    }
    if matches!(act, Action::Switch | Action::OnOff) {
        let b = match value {
            Value::Bool(b) => *b,
            _ => return Err(format!("{where_}.{key}: true or false")),
        };
        if b {
            return Ok(vec![flag]);
        }
        return Ok(if act == Action::OnOff {
            vec![format!("--no-{name}")]
        } else {
            vec![]
        });
    }
    let (items, is_list) = match value {
        Value::Array(arr) => (arr.iter().collect::<Vec<_>>(), true),
        other => (vec![other], false),
    };
    if is_list && act != Action::Append {
        return Err(format!("{where_}.{key}: one value, not a list"));
    }
    let mut words: Vec<String> = Vec::new();
    for item in items {
        if item.is_boolean() || !matches!(item, Value::String(_) | Value::Number(_)) {
            return Err(format!(
                "{where_}.{key}: expected a string or number, not {}",
                py_repr(item)
            ));
        }
        let mut item_text = py_str(item);
        if CONFIG_PATHS.contains(&name) && !item_text.is_empty() {
            item_text = here.join(expand_user(&item_text)).to_string_lossy().into_owned();
        }
        words.push(flag.clone());
        words.push(item_text);
    }
    Ok(words)
}

/// `config.ModelEntry`: one entry of "models" — its server options as command-line words, the engine
/// words of the top-level "engine" taken where the model has the flag, and its own. The word lists are
/// read by `model_settings` / `config_check` (a later slice); only `path` is asserted here for now.
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct ModelEntry {
    pub path: String,
    pub argv: Vec<String>,
    pub shared_words: Vec<String>,
    pub own_words: Vec<String>,
    pub vision_exe: Option<String>,
}

/// `config.ConfigFile`: the server words every model shares, and one entry per model.
#[derive(Debug, Clone)]
pub struct ConfigFile {
    pub server_argv: Vec<String>,
    pub models: Vec<ModelEntry>,
}

/// `config.load_config_file`: a --config JSON file. Given `errors`, a setting that is wrong adds its
/// message there and the rest is still read; without it the first one is returned as `Err`.
pub fn load_config_file(
    path: &str,
    parser: &Parser,
    mut errors: Option<&mut Vec<String>>,
    text: Option<&str>,
) -> Result<ConfigFile, String> {
    macro_rules! refuse {
        ($e:expr) => {
            match errors.as_deref_mut() {
                Some(list) => {
                    list.push($e);
                }
                None => return Err($e),
            }
        };
    }
    let raw = read_config(path, text)?;
    let raw_obj = raw.as_object().unwrap();
    let server = raw_obj.get("server").cloned().unwrap_or_else(|| Value::Object(Map::new()));
    let shared = raw_obj.get("engine").cloned().unwrap_or_else(|| Value::Object(Map::new()));
    if !server.is_object() {
        return Err("\"server\" must be an object".to_string());
    }
    if !shared.is_object() {
        return Err("\"engine\" must be an object".to_string());
    }
    let entries: Vec<Value> = match raw_obj.get("models") {
        Some(v) if v.is_array() && !v.as_array().unwrap().is_empty() && v.as_array().unwrap().iter().all(|e| e.is_object()) => {
            v.as_array().unwrap().clone()
        }
        _ => return Err("\"models\" must be a list of at least one {\"model\": FILE, ...}".to_string()),
    };
    // An api-key cannot be set in a file; it is a command-line-only setting.
    for section in [server.as_object().unwrap(), shared.as_object().unwrap()]
        .into_iter()
        .chain(entries.iter().map(|e| e.as_object().unwrap()))
    {
        for key in section.keys() {
            let normalized: String = key.to_lowercase().chars().filter(|c| c.is_ascii_lowercase()).collect();
            if normalized.starts_with("apikey") {
                refuse!("api-key can't be set in a config file; pass --api-key or --api-key-file on the command line".to_string());
            }
        }
    }
    let here = config_dir(path);
    let known = server_options(parser);
    let mut server_argv: Vec<String> = Vec::new();
    for (key, value) in server.as_object().unwrap() {
        let name = config_name(key);
        let outcome: Result<Vec<String>, String> = if name == "engine-bin" {
            Err("server.engine-bin: engine-bin is set by basalt serve".to_string())
        } else if ENTRY_OPTIONS.contains(&name) || MODEL_OPTIONS.contains(&name) {
            Err(format!("server.{key}: a model setting, set it under \"engine\" or in a model entry"))
        } else {
            match known.get(&name) {
                Some(&act) => option_words("server", key, value, act, &here),
                None => Err(format!("server.{key}: not a server option (engine flags go under \"engine\")")),
            }
        };
        match outcome {
            Ok(words) => server_argv.extend(words),
            Err(e) => refuse!(e),
        }
    }
    let mut shared_model: Vec<(String, Vec<String>)> = Vec::new();
    let mut shared_engine: Vec<(String, Vec<String>)> = Vec::new();
    for (key, value) in shared.as_object().unwrap() {
        let name = config_name(key);
        let outcome: Result<(), String> = if ENTRY_OPTIONS.contains(&name) {
            Err(format!("engine.{key}: set it in a model entry"))
        } else if MODEL_OPTIONS.contains(&name) {
            match known.get(&name) {
                Some(&act) => option_words("engine", key, value, act, &here)
                    .map(|w| shared_model.push((name.clone(), w))),
                None => Err(format!("engine.{key}: a server option, set it under \"server\"")),
            }
        } else if known.contains_key(&name) {
            Err(format!("engine.{key}: a server option, set it under \"server\""))
        } else {
            engine_words(key, value, Some(&here)).map(|w| shared_engine.push((name.clone(), w)))
        };
        if let Err(e) = outcome {
            refuse!(e);
        }
    }
    let mut models: Vec<ModelEntry> = Vec::new();
    for (i, entry) in entries.iter().enumerate() {
        let where_ = format!("models[{i}]");
        let entry_obj = entry.as_object().unwrap();
        let model_name = match entry_obj.get("model") {
            Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
            _ => {
                refuse!(format!("{where_}: \"model\" names the model file"));
                "?".to_string()
            }
        };
        let mut entry_items = entry_obj.clone();
        entry_items.insert("model".to_string(), Value::String(model_name.clone()));
        let mut entry_model: Vec<(String, Vec<String>)> = Vec::new();
        let mut entry_engine: Vec<(String, Vec<String>)> = Vec::new();
        for (key, value) in &entry_items {
            let name = config_name(key);
            // The entry's `sampling` block is a server-side setting: `from_text` reads it into
            // `ConfiguredModel.sampling` and server.py:404 applies it at request time. It is
            // neither an engine flag nor a server option, so it produces no words here.
            if name == KEY_SAMPLING {
                continue;
            }
            let is_model_opt = ENTRY_OPTIONS.contains(&name) || MODEL_OPTIONS.contains(&name);
            let outcome: Result<Vec<String>, String> = if is_model_opt {
                match known.get(&name) {
                    Some(&act) => option_words(&where_, key, value, act, &here),
                    None => Err(format!("{where_}.{key}: not a server option")),
                }
            } else if known.contains_key(&name) {
                Err(format!("{where_}.{key}: a server option, set it under \"server\""))
            } else {
                engine_words(key, value, Some(&here))
            };
            match outcome {
                Ok(words) => {
                    if is_model_opt {
                        entry_model.push((name.clone(), words));
                    } else {
                        entry_engine.push((name.clone(), words));
                    }
                }
                Err(e) => refuse!(e),
            }
        }
        let mut argv: Vec<String> = Vec::new();
        for (k, words) in &shared_model {
            if !entry_model.iter().any(|(ek, _)| ek == k) {
                argv.extend(words.clone());
            }
        }
        for (_, words) in &entry_model {
            argv.extend(words.clone());
        }
        let mut s_words: Vec<String> = Vec::new();
        for (k, words) in &shared_engine {
            if !entry_engine.iter().any(|(ek, _)| ek == k) {
                s_words.extend(words.clone());
            }
        }
        let mut own_words: Vec<String> = Vec::new();
        for (_, words) in &entry_engine {
            own_words.extend(words.clone());
        }
        let vision_exe = entry_obj
            .get("vision-exe")
            .filter(|v| py_truthy(v))
            .or_else(|| entry_obj.get("vision_exe"))
            .cloned();
        let vision_exe = match vision_exe {
            None => None,
            Some(v) => match &v {
                Value::String(s) => Some(s.clone()),
                _ => {
                    refuse!(format!("{where_}.vision-exe: expected a string path"));
                    None
                }
            },
        };
        let model_path = here.join(expand_user(&model_name)).to_string_lossy().into_owned();
        models.push(ModelEntry {
            path: model_path,
            argv,
            shared_words: s_words,
            own_words,
            vision_exe,
        });
    }
    Ok(ConfigFile { server_argv, models })
}

/// `config.settings_view`: what the server was started with, for the console chat — the --config file as
/// written and the command line as typed, with every secret's value hidden.
pub fn settings_view(config: Option<&str>, cli: &[String]) -> Result<Value, String> {
    let mut view = Map::new();
    view.insert(
        "command_line".to_string(),
        Value::Array(words_without_secrets(cli).into_iter().map(Value::String).collect()),
    );
    if let Some(config_path) = config {
        view.insert("config_path".to_string(), Value::String(norm_abs(config_path).to_string_lossy().into_owned()));
        let cfg = read_config(config_path, None)?;
        view.insert("config".to_string(), without_secrets(&cfg));
    }
    Ok(Value::Object(view))
}


