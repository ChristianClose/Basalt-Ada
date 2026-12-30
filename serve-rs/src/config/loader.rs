use super::*;

/// Config key naming the `.basalt` model pack.
pub(super) const KEY_MODEL: &str = "model";
/// Config key naming the model on the wire (the `/v1/models` id); server-side, never an engine flag.
pub(super) const KEY_ALIAS: &str = "alias";
/// Config key selecting the GPU(s); becomes `--gpu <value>`.
pub(super) const KEY_GPU: &str = "gpu";
/// Config key selecting image input; becomes `--vision` or `--vision-external`.
pub(super) const KEY_VISION: &str = "vision";
/// Config key holding a model entry's generation defaults. Server-side: the service applies them
/// to the fields a request leaves out (server.py:404), they are never an engine flag. Python's
/// per-model sampling defaults come from the model file's metadata instead (config.py:665-667);
/// this block is where the port keeps them (`from_text` reads it into `ConfiguredModel`).
pub(super) const KEY_SAMPLING: &str = "sampling";
/// Config keys handled server-side (never forwarded to the engine as flags).
pub(super) const SERVER_SIDE_KEYS: [&str; 5] = [KEY_MODEL, KEY_ALIAS, KEY_GPU, KEY_VISION, KEY_SAMPLING];
/// The `vision` value that runs the encoder inside the engine process.
pub(super) const VISION_DYNAMIC: &str = "dynamic";
/// Engine flag for the in-engine image encoder.
pub(super) const FLAG_VISION: &str = "--vision";
/// Engine flag for an external (sidecar) image encoder.
pub(super) const FLAG_VISION_EXTERNAL: &str = "--vision-external";
/// Engine flag group enabling grammar enforcement, appended whenever the engine knows `--grammar`.
pub(super) const GRAMMAR_ON: [&str; 2] = ["--grammar", "on"];
/// Engine flag whose disk budget triggers a default conversation directory.
pub(super) const FLAG_CONV_DISK_MIB: &str = "--conversation-cache-disk-mib";
/// Engine flag naming the conversation-cache directory.
pub(super) const FLAG_CONV_DIR: &str = "--conversation-cache-dir";

/// One entry of the config's `models` list, resolved far enough to build its engine command line.
#[derive(Clone)]
pub struct ConfiguredModel {
    /// Absolute path to the `.basalt` pack.
    pub pack: PathBuf,
    /// The name this model answers as (`alias`, else the pack file name).
    pub model_name: String,
    pub gpu: Option<String>,
    pub vision: Option<String>,
    /// The entry's engine-scoped keys, in config order, with the server-side keys removed.
    pub engine_entries: Map<String, Value>,
    /// The entry's `sampling` block: the model's generation defaults, for the fields a request
    /// leaves out (Python's `cfg["sampling"]`, read at server.py:404). Empty when the entry sets none.
    pub sampling: Map<String, Value>,
}

/// A parsed `basalt_config.json`.
pub struct Config {
    #[allow(dead_code)] // staged: the config console reports the parsed config's version.
    pub version: u64,
    pub models: Vec<ConfiguredModel>,
    /// The shared top-level `engine` section, in config order.
    pub engine: Map<String, Value>,
}

/// What a model's `vision` setting means for the encoder the server builds for it: no encoder, the
/// engine's own (`--vision dynamic`), or a `basalt-vision` sidecar with its spawn already resolved.
/// Resolving the sidecar at config time — as Python's `vision_config` runs inside `model_config` —
/// is what lets a missing projector or sidecar binary fail before any engine is spawned.
#[derive(Clone, Debug)]
pub enum VisionPlan {
    /// `vision` is off or absent: the service carries no encoder.
    Off,
    /// `--vision dynamic`: the engine encodes over its own pipe; the engine is attached later.
    Dynamic,
    /// `--vision cpu` or a GPU number: a `basalt-vision` sidecar, ready to start.
    Sidecar(crate::vision::SpawnSpec),
}

/// What one model's `vision` implies for its encoder: server.py's `check_model` building
/// `modelfile.ModelSpec` (`vision=False if ... mode == "off" else mode`) and `model_config`'s
/// vision branch. `vision_mode` reads the setting, so a malformed value is refused here just as it
/// is at config load; a sidecar's spec resolves now so its faults surface before any engine starts.
pub fn vision_plan(model: &ConfiguredModel, engine_bin: &Path) -> Result<VisionPlan, String> {
    let mode = match &model.vision {
        None => return Ok(VisionPlan::Off),
        Some(raw) => crate::vision::vision_mode(&Value::String(raw.clone()))?,
    };
    match mode.as_str() {
        "off" => Ok(VisionPlan::Off),
        "dynamic" => Ok(VisionPlan::Dynamic),
        // cpu or a GPU number: the sidecar, whose command line and environment resolve here.
        _ => Ok(VisionPlan::Sidecar(sidecar_spawn(model, engine_bin, &mode)?)),
    }
}

/// The GPU card a model's numbered vision sidecar runs on (server.py:489's `vision_card`): the card
/// number when `vision` names one, `None` for off, dynamic, cpu and an absent setting.
pub fn vision_card_of(model: &ConfiguredModel) -> Option<u64> {
    let raw = model.vision.as_deref()?;
    crate::vision::vision_card(&Value::String(raw.to_string()))
}

/// The `basalt-vision` sidecar's spawn spec for one model: `modelfile.vision_config`'s resolution
/// (the pack must carry the `vision/mmproj` projector the sidecar opens, and the sidecar binary
/// must exist) plus the command line and environment `Vision.__init__` and server.py assemble from
/// it — `[vision_bin, "--model", <pack>]`, `--gpu` for anything but `cpu`, and the engine's
/// environment with a numbered card pinned so the sidecar runs on it alone.
pub(super) fn sidecar_spawn(
    model: &ConfiguredModel,
    engine_bin: &Path,
    mode: &str,
) -> Result<crate::vision::SpawnSpec, String> {
    // The entry's own `vision-exe` override, else `basalt-vision` beside the engine — carrying the
    // engine's suffix, so it is `basalt-vision.exe` on Windows (modelfile.py:80).
    let vision_exe = model
        .engine_entries
        .get("vision-exe")
        .or_else(|| model.engine_entries.get("vision_exe"))
        .and_then(Value::as_str);
    let pack = crate::model_file::ModelFile::open(&model.pack)?;
    if !pack.has("vision/mmproj") {
        return Err("this model file has no vision projector (vision/mmproj); drop --vision".to_string());
    }
    let side = match vision_exe {
        Some(exe) => PathBuf::from(exe),
        None => {
            let suffix = engine_bin
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            engine_bin
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(format!("basalt-vision{suffix}"))
        }
    };
    if !side.is_file() {
        return Err(format!(
            "{} not found (build the vision sidecar), or drop --vision",
            side.display()
        ));
    }
    // model_config:139 — `v["gpu"] = vision != "cpu"`: a numbered mode runs the sidecar on a GPU.
    let mut args = vec![
        side.to_string_lossy().into_owned(),
        "--model".to_string(),
        model.pack.to_string_lossy().into_owned(),
    ];
    if mode != "cpu" {
        args.push("--gpu".to_string());
    }
    // server.py:421 — `vision_env(child_env(cfg), mode)`: the engine's environment, with the
    // numbered card pinned. `child_env` reads the model's cards and its RAM-table share.
    let base: BTreeMap<String, String> = std::env::vars().collect();
    let mut cfg_value = Map::new();
    if let Some(cards) = &model.gpu {
        cfg_value.insert("gpu".to_string(), Value::String(cards.clone()));
    }
    for key in ["ram_table_share", "ram-table-share"] {
        if let Some(share) = model.engine_entries.get(key) {
            cfg_value.insert("ram_table_share".to_string(), share.clone());
            break;
        }
    }
    let env = crate::vision::vision_env(
        &crate::vision::child_env(&Value::Object(cfg_value), &base),
        &Value::String(mode.to_string()),
    );
    Ok(crate::vision::SpawnSpec {
        args,
        env: Some(env),
    })
}

/// Strip `//` and `/* */` comments that appear outside JSON strings, leaving the JSON payload.
///
/// The engine's config is JSONC; `serde_json` itself rejects comments, so they are removed here. A `//` or
/// `/*` inside a quoted string (including an escaped quote) is data, not a comment, and is preserved.
pub fn strip_jsonc_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut in_string = false;
    let mut escaped = false;
    let mut index = 0;

    while index < bytes.len() {
        let c = bytes[index] as char;
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }

        match c {
            '"' => {
                in_string = true;
                out.push(c);
                index += 1;
            }
            '/' if bytes.get(index + 1) == Some(&b'/') => {
                // Line comment: skip to (but not past) the next newline.
                while index < bytes.len() && bytes[index] != b'\n' {
                    index += 1;
                }
            }
            '/' if bytes.get(index + 1) == Some(&b'*') => {
                // Block comment: skip through the closing delimiter.
                index += 2;
                while index < bytes.len() && !(bytes[index] == b'*' && bytes.get(index + 1) == Some(&b'/')) {
                    index += 1;
                }
                index = (index + 2).min(bytes.len());
            }
            other => {
                out.push(other);
                index += 1;
            }
        }
    }
    out
}

/// Resolve a config-supplied path against the config file's directory, then normalise it (mirroring
/// Python's `os.path.abspath`: relative paths join the base, `.`/`..` collapse, symlinks are not followed).
pub(super) fn resolve_against(base: &Path, path: &str) -> PathBuf {
    let candidate = Path::new(path);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        base.join(candidate)
    };

    let mut normalised = PathBuf::new();
    for component in joined.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalised.pop() {
                    normalised.push(component.as_os_str());
                }
            }
            other => normalised.push(other.as_os_str()),
        }
    }
    normalised
}

/// Format a JSON scalar the way the engine expects it on the command line.
pub(super) fn scalar_to_word(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Append one config entry to the engine words, mirroring `serve/config.py::engine_words`: a boolean toggles a
/// switch, a scalar takes one word, and a list of non-negative integers is comma-joined (any other list is
/// rejected, as the engine flags it feeds take a single value).
pub(super) fn push_engine_word(words: &mut Vec<String>, key: &str, value: &Value) -> Result<(), String> {
    let name = key
        .trim()
        .to_lowercase()
        .replace('_', "-")
        .trim_start_matches('-')
        .to_string();
    let flag = format!("--{name}");

    match value {
        Value::Bool(flag_on) => {
            if *flag_on {
                words.push(flag);
            }
            Ok(())
        }
        Value::Array(items) => {
            let all_integers = !items.is_empty()
                && items
                    .iter()
                    .all(|item| item.as_i64().is_some_and(|n| n >= 0));
            if all_integers {
                let joined = items
                    .iter()
                    .map(|item| item.as_i64().expect("checked above").to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                words.push(flag);
                words.push(joined);
                Ok(())
            } else {
                Err(format!("engine.{key}: expected a string or number, or true/false for a switch"))
            }
        }
        scalar => match scalar_to_word(scalar) {
            Some(word) => {
                words.push(flag);
                words.push(word);
                Ok(())
            }
            None => Err(format!("engine.{key}: expected a string or number, or true/false for a switch")),
        },
    }
}

/// Whether `--conversation-cache-dir` should be added: a disk tier is configured (budget > 0) and no directory
/// is named yet. Mirrors `modelfile.with_conversation_dir`.
pub(super) fn wants_default_conversation_dir(words: &[String]) -> bool {
    let budget = words
        .iter()
        .position(|w| w == FLAG_CONV_DISK_MIB)
        .and_then(|i| words.get(i + 1))
        .and_then(|v| v.parse::<u64>().ok());
    let names_dir = words.iter().any(|w| w == FLAG_CONV_DIR);
    budget.is_some_and(|mib| mib > 0) && !names_dir
}

/// Build the engine command line (everything after `--serve`) for one configured model.
///
/// `engine_section` is the shared top-level `engine` map; the model's own entries override keys it repeats.
pub fn engine_args(model: &ConfiguredModel, engine_section: &Map<String, Value>) -> Result<Vec<String>, String> {
    let mut words: Vec<String> = Vec::new();

    words.push("--model".to_string());
    words.push(model.pack.to_string_lossy().into_owned());

    // Shared engine-section words, skipping keys the model entry overrides.
    for (key, value) in engine_section {
        if model.engine_entries.contains_key(key) {
            continue;
        }
        push_engine_word(&mut words, key, value)?;
    }
    // The model's own engine words, in config order.
    for (key, value) in &model.engine_entries {
        push_engine_word(&mut words, key, value)?;
    }

    // Vision, GPU and grammar are appended in the engine's order (model_config, then check_model, then
    // grammar_words).
    if let Some(vision) = &model.vision {
        words.push(if vision == VISION_DYNAMIC {
            FLAG_VISION.to_string()
        } else {
            FLAG_VISION_EXTERNAL.to_string()
        });
    }
    if let Some(gpu) = &model.gpu {
        words.push("--gpu".to_string());
        words.push(gpu.clone());
    }
    words.extend(GRAMMAR_ON.iter().map(|s| s.to_string()));

    if wants_default_conversation_dir(&words) {
        // The default directory lives inside the model cache; the cache root is derived from the pack path's
        // identity in Python. For a configured disk tier the engine accepts an explicit directory, so point it
        // beside the pack until the cache-root hashing is ported.
        let cache_dir = model
            .pack
            .parent()
            .map(|p| p.join("conversations"))
            .unwrap_or_else(|| PathBuf::from("conversations"));
        words.push(FLAG_CONV_DIR.to_string());
        words.push(cache_dir.to_string_lossy().into_owned());
    }

    Ok(words)
}

/// Parse a `basalt_config.json` file. `config_path` is the file's location; relative model paths resolve
/// against its directory.
pub fn load(config_path: &Path) -> Result<Config, String> {
    let raw = std::fs::read_to_string(config_path)
        .map_err(|e| format!("could not read {}: {e}", config_path.display()))?;
    let config_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    from_text(&raw, &config_dir)
}

/// Parse configuration text. JSONC (comments allowed). Split out from `load` so the whole config → engine
/// mapping is testable without a file on disk; `config_dir` is the directory relative model paths resolve
/// against.
pub fn from_text(raw: &str, config_dir: &Path) -> Result<Config, String> {
    let json = strip_jsonc_comments(raw);
    let root: Value = serde_json::from_str(&json)
        .map_err(|e| format!("invalid config: {e}"))?;

    let version = root.get("version").and_then(Value::as_u64).unwrap_or(0);

    let engine = match root.get("engine") {
        Some(Value::Object(map)) => map.clone(),
        None | Some(_) => Map::new(),
    };

    let models_value = root
        .get("models")
        .and_then(Value::as_array)
        .ok_or_else(|| "config has no \"models\" list".to_string())?;

    let mut models = Vec::with_capacity(models_value.len());
    for (index, entry) in models_value.iter().enumerate() {
        let obj = entry
            .as_object()
            .ok_or_else(|| format!("models[{index}]: expected an object"))?;

        let relative = obj
            .get(KEY_MODEL)
            .and_then(Value::as_str)
            .ok_or_else(|| format!("models[{index}]: missing \"{KEY_MODEL}\""))?;
        let pack = resolve_against(config_dir, relative);

        let model_name = obj
            .get(KEY_ALIAS)
            .and_then(Value::as_str)
            .map(str::to_string)
            .or_else(|| pack.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .unwrap_or_else(|| "basalt".to_string());

        // The entry's `sampling` block, read before the loop below consumes `obj`: the model's
        // generation defaults, which the service applies to the fields a request leaves out.
        let sampling = obj
            .get("sampling")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();

        // Engine-scoped keys: everything except the server-side / specially-handled ones. Rebuilt by filtering
        // in document order rather than clone-and-remove, because `Map::remove` is a swap-remove that reorders
        // the surviving keys; iterating in order keeps the engine flags in config order, as the Python server
        // emits them.
        let mut engine_entries = Map::new();
        for (key, value) in obj {
            if SERVER_SIDE_KEYS.contains(&key.as_str()) {
                continue;
            }
            engine_entries.insert(key.clone(), value.clone());
        }

        models.push(ConfiguredModel {
            pack,
            model_name,
            gpu: obj.get(KEY_GPU).and_then(scalar_to_word),
            vision: obj.get(KEY_VISION).and_then(Value::as_str).map(str::to_string),
            engine_entries,
            sampling,
        });
    }

    if models.is_empty() {
        return Err("config lists no models".to_string());
    }

    Ok(Config {
        version,
        models,
        engine,
    })
}

// ─── sampling validation (serve/config.py) ──────────────────────────────────
//
// The model file, the launch options and every request share one set of sampling rules. These are the pure
// validators; the request gate (`checked_sampling`) and the `--more-samplers on` switch list (`more_samplers_on`)
// are consumed by the service and handler ports (p4-router-service / p4-handler).
