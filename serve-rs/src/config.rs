//! Parsing of `basalt_config.json` (JSONC) and construction of the engine command line.
//!
//! This is the Rust counterpart of `serve/config.py` (`engine_words`) and
//! `serve/engine/modelfile.py` (`model_config` / `with_conversation_dir`). The mapping it reproduces:
//!
//! * the `model` key becomes `--model <absolute pack path>` (resolved against the config's directory);
//! * `alias` is server-side only (the name `/v1/models` and completions use) and is not an engine flag;
//! * `gpu`, `vision` and every other engine-scoped key become `--<key> <value>` words, booleans toggling a
//!   switch, with the top-level `engine` section shared by all models and a model entry overriding it;
//! * `--vision` / `--vision-external`, `--gpu <n>` and `--grammar on` are appended in the engine's order;
//! * `--conversation-cache-dir` is added only when a disk conversation tier is configured.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};
use std::sync::{LazyLock, OnceLock};

use regex::Regex;
use serde_json::{Map, Value};
use toml::Value as Toml;

use crate::flag_table;
use crate::qwen4::py_repr;
use crate::text::{valid_think_close, valid_think_close_seq, THINK_CLOSE_MAX};

/// Config key naming the `.basalt` model pack.
const KEY_MODEL: &str = "model";
/// Config key naming the model on the wire (the `/v1/models` id); server-side, never an engine flag.
const KEY_ALIAS: &str = "alias";
/// Config key selecting the GPU(s); becomes `--gpu <value>`.
const KEY_GPU: &str = "gpu";
/// Config key selecting image input; becomes `--vision` or `--vision-external`.
const KEY_VISION: &str = "vision";
/// Config key holding a model entry's generation defaults. Server-side: the service applies them
/// to the fields a request leaves out (server.py:404), they are never an engine flag. Python's
/// per-model sampling defaults come from the model file's metadata instead (config.py:665-667);
/// this block is where the port keeps them (`from_text` reads it into `ConfiguredModel`).
const KEY_SAMPLING: &str = "sampling";
/// Config keys handled server-side (never forwarded to the engine as flags).
const SERVER_SIDE_KEYS: [&str; 5] = [KEY_MODEL, KEY_ALIAS, KEY_GPU, KEY_VISION, KEY_SAMPLING];
/// The `vision` value that runs the encoder inside the engine process.
const VISION_DYNAMIC: &str = "dynamic";
/// Engine flag for the in-engine image encoder.
const FLAG_VISION: &str = "--vision";
/// Engine flag for an external (sidecar) image encoder.
const FLAG_VISION_EXTERNAL: &str = "--vision-external";
/// Engine flag group enabling grammar enforcement, appended whenever the engine knows `--grammar`.
const GRAMMAR_ON: [&str; 2] = ["--grammar", "on"];
/// Engine flag whose disk budget triggers a default conversation directory.
const FLAG_CONV_DISK_MIB: &str = "--conversation-cache-disk-mib";
/// Engine flag naming the conversation-cache directory.
const FLAG_CONV_DIR: &str = "--conversation-cache-dir";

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
fn sidecar_spawn(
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
fn resolve_against(base: &Path, path: &str) -> PathBuf {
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
fn scalar_to_word(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Append one config entry to the engine words, mirroring `serve/config.py::engine_words`: a boolean toggles a
/// switch, a scalar takes one word, and a list of non-negative integers is comma-joined (any other list is
/// rejected, as the engine flags it feeds take a single value).
fn push_engine_word(words: &mut Vec<String>, key: &str, value: &Value) -> Result<(), String> {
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
fn wants_default_conversation_dir(words: &[String]) -> bool {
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

/// Python's `config._num`: a JSON number, booleans excluded; a float must be finite.
pub(crate) fn num(v: &Value) -> bool {
    match v {
        Value::Bool(_) => false,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                n.as_f64().is_some_and(f64::is_finite)
            }
        }
        _ => false,
    }
}

/// Python's `config._whole`: a JSON number holding a whole value, booleans excluded.
fn whole(v: &Value) -> bool {
    match v {
        Value::Bool(_) => false,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                n.as_f64().is_some_and(|f| f.is_finite() && f.fract() == 0.0)
            }
        }
        _ => false,
    }
}

/// The number behind a value already known to be [`num`], for the range comparisons below.
fn num_f64(v: &Value) -> Option<f64> {
    if num(v) {
        v.as_f64()
    } else {
        None
    }
}

/// The engine's penalty window holds at most this many tokens. Python's `config.PENALTY_WINDOW_MAX`
/// (src/program/serve/state.hpp, kPenaltyWindowCap).
pub const PENALTY_WINDOW_MAX: i64 = 4096;

fn num_ge0(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f >= 0.0)
}
fn num_0_lt_1(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f > 0.0 && f <= 1.0)
}
fn num_0_to_1(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| (0.0..=1.0).contains(&f))
}
fn num_pos(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f > 0.0)
}
fn num_0_to_half(v: &Value) -> bool {
    num_f64(v).is_some_and(|f| f >= 0.0 && f <= 0.5)
}
fn whole_ge_m1(v: &Value) -> bool {
    whole(v) && v.as_f64().is_some_and(|f| f >= -1.0)
}
fn whole_0_to_pen(v: &Value) -> bool {
    whole(v) && v.as_f64().is_some_and(|f| f >= 0.0 && f <= PENALTY_WINDOW_MAX as f64)
}
fn whole_seed(v: &Value) -> bool {
    if !whole(v) {
        return false;
    }
    // Every integer JSON value fits -2^63..2^64; a float holding a whole number is compared as a number.
    if v.is_i64() || v.is_u64() {
        return true;
    }
    v.as_f64()
        .is_some_and(|f| f >= -((1u64 << 63) as f64) && f < ((1u64 << 63) as f64) * 2.0)
}

/// One `config.SAMPLING_KEYS` entry: the request key, its converter, its range test and what the refusal names.
pub struct SamplingKey {
    pub key: &'static str,
    pub convert: fn(&Value) -> Value,
    pub ok: fn(&Value) -> bool,
    pub expected: &'static str,
}

/// Python's `float` converter for a sampling key that has passed its check.
fn convert_float(v: &Value) -> Value {
    Value::from(v.as_f64().unwrap_or(0.0))
}
/// Python's `int` converter: truncate toward zero, keeping the widest integer the value needs.
fn convert_int(v: &Value) -> Value {
    if let Some(i) = v.as_i64() {
        return Value::from(i);
    }
    if let Some(u) = v.as_u64() {
        return Value::from(u);
    }
    Value::from(v.as_f64().unwrap_or(0.0) as i64)
}

/// Python's `config.SAMPLING_KEYS`, in insertion order — the first key out of range is the one a refusal names.
/// The model file, the launch options and every request share it; the `convert` half normalizes a value that has
/// passed its check to the type the engine's sampling code expects.
pub const SAMPLING_KEYS: &[SamplingKey] = &[
    SamplingKey { key: "temperature", convert: convert_float, ok: num_ge0, expected: "a number >= 0 (0 = greedy)" },
    SamplingKey { key: "top_p", convert: convert_float, ok: num_0_lt_1, expected: "0 < top_p <= 1" },
    SamplingKey { key: "min_p", convert: convert_float, ok: num_0_to_1, expected: "0 <= min_p <= 1" },
    SamplingKey {
        key: "top_k",
        convert: convert_int,
        ok: whole_ge_m1,
        expected: "an integer >= -1 (0 or -1 = off: every token)",
    },
    SamplingKey { key: "presence_penalty", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey { key: "frequency_penalty", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey { key: "repetition_penalty", convert: convert_float, ok: num_pos, expected: "a number > 0 (1 = off)" },
    SamplingKey {
        key: "penalty_last_n",
        convert: convert_int,
        ok: whole_0_to_pen,
        expected: "an integer 0..4096 (the engine's penalty window)",
    },
    SamplingKey { key: "seed", convert: convert_int, ok: whole_seed, expected: "an integer" },
    SamplingKey { key: "tfs", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 or 1 = off)" },
    SamplingKey { key: "typical", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 or 1 = off)" },
    SamplingKey { key: "top_a", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 = off)" },
    SamplingKey { key: "xtc_threshold", convert: convert_float, ok: num_0_to_half, expected: "a number 0..0.5" },
    SamplingKey { key: "xtc_probability", convert: convert_float, ok: num_0_to_1, expected: "a number 0..1 (0 = off)" },
    SamplingKey { key: "dynatemp_min", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey { key: "dynatemp_max", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey { key: "dynatemp_exponent", convert: convert_float, ok: num_ge0, expected: "a number >= 0" },
    SamplingKey {
        key: "smoothing_factor",
        convert: convert_float,
        ok: num_ge0,
        expected: "a number >= 0 (0 = off)",
    },
    SamplingKey { key: "smoothing_curve", convert: convert_float, ok: num, expected: "a number" },
    SamplingKey {
        key: "thinking_temperature",
        convert: convert_float,
        ok: num_ge0,
        expected: "a number >= 0 (the thinking block's temperature; temperature applies after </think>)",
    },
];

/// Python's `config.SAMPLING_NAMES`: the console's short names for a few keys; the rest print under their own name.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; these shorten the keys it prints.
pub const SAMPLING_NAMES: [(&str, &str); 5] = [
    ("temperature", "temp"),
    ("presence_penalty", "pres"),
    ("frequency_penalty", "freq"),
    ("repetition_penalty", "rep"),
    ("thinking_temperature", "think_temp"),
];

/// Python's `config.SAMPLING_OFF`: the value each key holds when it changes nothing, so the startup line leaves it out.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; these are the no-op values it leaves out.
pub const SAMPLING_OFF: [(&str, f64); 5] = [
    ("min_p", 0.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("repetition_penalty", 1.0),
    ("top_k", -1.0),
];

/// Python's `config.checked_sampling`: a request's sampling fields against [`SAMPLING_KEYS`] (the model file's
/// rules), plus the per-key special checks. A field left out or null takes the defaults; a value is never changed —
/// what passes reaches the engine as sent. `Err` carries the message the 400 names.
pub fn checked_sampling(req: &Map<String, Value>) -> Result<(), String> {
    for spec in SAMPLING_KEYS {
        if let Some(value) = req.get(spec.key) {
            if !value.is_null() && !(spec.ok)(value) {
                return Err(format!("{}: expected {}, not {}", spec.key, spec.expected, py_repr(value)));
            }
        }
    }
    if let Some(tc) = req.get("think_close") {
        if !tc.is_null() && !valid_think_close(tc) {
            return Err(format!("think_close: expected an integer -1..{THINK_CLOSE_MAX}, not {}", py_repr(tc)));
        }
    }
    if let Some(tcs) = req.get("think_close_seq") {
        if !tcs.is_null() && !valid_think_close_seq(tcs) {
            return Err(format!(
                "think_close_seq: expected 1 to 4 comma-separated token ids 0..{THINK_CLOSE_MAX}, not {}",
                py_repr(tcs)
            ));
        }
    }
    if let Some(rd) = req.get("relaxed_drafting") {
        // `rd is not None and rd is not False and not (_num(rd) and 0 <= rd <= 1)`
        let is_false = rd.as_bool() == Some(false);
        if !rd.is_null() && !is_false && !(num(rd) && rd.as_f64().is_some_and(|f| f >= 0.0 && f <= 1.0)) {
            return Err(format!("relaxed_drafting: expected false or a number 0..1, not {}", py_repr(rd)));
        }
    }
    if let Some(sf) = req.get("script_filter") {
        if !sf.is_null() && !sf.as_str().is_some_and(|s| matches!(s, "off" | "auto" | "ban-cjk" | "ban-latin")) {
            return Err(format!(
                "script_filter: expected 'off', 'auto', 'ban-cjk' or 'ban-latin', not {}",
                py_repr(sf)
            ));
        }
    }
    if let Some(m) = req.get("mirostat") {
        if !m.is_null() && num(m) && m.as_f64().is_some_and(|f| f > 0.0) {
            return Err(
                "mirostat: not supported (its state spans the reply, which the speculative windows cannot \
                 follow); use top_k/top_p/min_p or the horde list filters"
                    .to_string(),
            );
        }
    }
    if let Some(order) = req.get("samplers_order") {
        if !order.is_null() {
            // koboldcpp's KCPP_SAMPLER_* enum (top_k=0, top_a=1, top_p=2, tfs=3, typ=4, temp=5, rep_pen=6) or names
            let kcpp = ["top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"];
            let default = ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"];
            let names: Option<Vec<String>> = order.as_array().and_then(|arr| {
                let idx = |v: &Value| -> Option<usize> {
                    v.as_i64().and_then(|n| if (0..=6).contains(&n) { Some(n as usize) } else { None })
                };
                match arr.iter().map(idx).collect::<Option<Vec<_>>>() {
                    Some(idxs) => Some(idxs.iter().map(|&i| kcpp[i].to_string()).collect()),
                    None if arr.iter().all(|v| v.is_string()) => Some(
                        arr.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect(),
                    ),
                    None => None,
                }
            });
            let is_default = match &names {
                Some(n) => {
                    n.len() == default.len() && n.iter().zip(default.iter()).all(|(a, b)| a.as_str() == *b)
                }
                None => false,
            };
            if !is_default {
                return Err(
                    "samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = rep_pen,top_k,top_a,\
                     tfs,typical,top_p,temp) is supported; the engine's chain is fixed"
                        .to_string(),
                );
            }
        }
    }
    if let Some(slope) = req.get("rep_pen_slope") {
        if num(slope) && !slope.as_f64().is_some_and(|f| f == 0.0 || f == 1.0) {
            // Python prints the warning and carries on; it is not a refusal.
            println!(
                "[server] warning: rep_pen_slope is ignored (the engine's repetition penalty has no slope)"
            );
        }
    }
    Ok(())
}

/// One `config.MORE_SAMPLERS` entry: the sampler `--more-samplers on` lets a request set, and the value that
/// switches it on. `None` = `dynatemp_min`, which is on when it differs from `dynatemp_max`.
pub struct MoreSampler {
    pub key: &'static str,
    pub on: Option<fn(Option<&Value>) -> bool>,
}

fn more_num_0_lt_1(v: Option<&Value>) -> bool {
    v.is_some_and(|v| num(v) && v.as_f64().is_some_and(|f| f > 0.0 && f < 1.0))
}
fn more_num_pos(v: Option<&Value>) -> bool {
    v.is_some_and(|v| num(v) && v.as_f64().is_some_and(|f| f > 0.0))
}

/// Python's `config.MORE_SAMPLERS`, in order.
pub const MORE_SAMPLERS: &[MoreSampler] = &[
    MoreSampler { key: "tfs", on: Some(more_num_0_lt_1) },
    MoreSampler { key: "typical", on: Some(more_num_0_lt_1) },
    MoreSampler { key: "top_a", on: Some(more_num_pos) },
    MoreSampler { key: "xtc_probability", on: Some(more_num_pos) },
    MoreSampler { key: "dynatemp_min", on: None },
    MoreSampler { key: "smoothing_factor", on: Some(more_num_pos) },
];

/// Python's `config.more_samplers_on`: the [`MORE_SAMPLERS`] names the request (or a defaults dict) switches on,
/// in table order; `[]` when none.
pub fn more_samplers_on(req: &Map<String, Value>) -> Vec<String> {
    let mut on: Vec<String> = MORE_SAMPLERS
        .iter()
        .filter(|s| s.on.is_some_and(|ok| ok(req.get(s.key))))
        .map(|s| s.key.to_string())
        .collect();
    let lo = req.get("dynatemp_min");
    let hi = req.get("dynatemp_max");
    if lo.is_some_and(|v| num(v))
        && hi.is_some_and(|v| num(v))
        && lo.unwrap().as_f64() != hi.unwrap().as_f64()
        && !on.iter().any(|k| k == "dynatemp_min")
    {
        let pos = MORE_SAMPLERS.iter().position(|s| s.key == "dynatemp_min").unwrap_or(0);
        // Python's `list.insert` appends when the index is past the end; `Vec::insert` panics instead.
        on.insert(pos.min(on.len()), "dynatemp_min".to_string());
    }
    on
}

/// The number behind a defaults entry, or `default` when the key is absent or not a number. Python's
/// `defaults.get(key, default)` over a dict the config and launch options only ever fill with numbers.
#[allow(dead_code)] // staged: the sampling-config feature rides the config-console wiring; this reads its defaults.
fn num_default(map: &Map<String, Value>, key: &str, default: f64) -> f64 {
    map.get(key).and_then(|v| v.as_f64()).unwrap_or(default)
}

/// Python's `config.unfiltered_penalty`: the effective defaults ask for a repetition penalty with nothing else
/// filtering (a temperature above greedy, an open top-k, top_p 1 and min_p 0).
pub fn unfiltered_penalty(defaults: &Map<String, Value>) -> bool {
    num_default(defaults, "repetition_penalty", 1.0) > 1.0
        && num_default(defaults, "penalty_last_n", 64.0) > 0.0
        && num_default(defaults, "temperature", 1.0) > 0.0
        && num_default(defaults, "top_k", 0.0) <= 0.0
        && num_default(defaults, "top_p", 1.0) == 1.0
        && num_default(defaults, "min_p", 0.0) == 0.0
}

/// Python's `config.sampling_items`: the effective sampling defaults as startup items, leaving out those that change
/// nothing. Each key prints under its console short name ([`SAMPLING_NAMES`]) or its own.
pub fn sampling_items(effective: &Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for (key, value) in effective {
        let off = SAMPLING_OFF.iter().any(|(name, want)| name == key && value.as_f64() == Some(*want));
        let top_k_zero = key == "top_k" && value.as_f64() == Some(0.0);
        if off || top_k_zero {
            continue;
        }
        let name = SAMPLING_NAMES
            .iter()
            .find(|(full, _)| full == key)
            .map(|(_, short)| *short)
            .unwrap_or(key.as_str());
        out.push(format!("{name}={}", py_repr(value)));
    }
    out
}

/// Python's `config.sampling_defaults_from_config`: the model file's sampling defaults (its `sampling` block) —
/// defaults for fields a request omits. A bad value refuses to start; unknown keys are named and ignored. `Err` is
/// the message the start aborts on (Python's `SystemExit`).
#[allow(dead_code)] // staged: the entry-map form the launch-option port calls once the --temperature-class flags exist; the start reads the block it carries directly.
pub fn sampling_defaults_from_config(cfg: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    match cfg.get("sampling").and_then(|v| v.as_object()) {
        Some(items) => sampling_defaults_of(items),
        None => Ok(Map::new()),
    }
}

/// The same check over a model entry's `sampling` block on its own. `ConfiguredModel` carries the
/// block rather than the whole entry, so the start reads its defaults through this (Python's
/// `sampling_defaults_from_config(cfg)` at server.py:404, whose `cfg` is the entry).
pub fn sampling_defaults_of(items: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    let mut out = Map::new();
    for (key, value) in items {
        // `value is None or (key == "top_k" and value == 0)`: a top_k of 0 means no cut, so it is left out.
        if value.is_null() || (key == "top_k" && value.as_f64() == Some(0.0)) {
            continue;
        }
        if let Some(spec) = SAMPLING_KEYS.iter().find(|s| s.key == key.as_str()) {
            if !(spec.ok)(value) {
                return Err(format!("[server] error: sampling.{key}={}: expected {}", py_repr(value), spec.expected));
            }
            out.insert(key.clone(), (spec.convert)(value));
        } else if key == "experimental_speed_projection" {
            if !value.is_boolean() {
                return Err(format!(
                    "[server] error: sampling.{key}={}: expected true or false (the default for requests that \
                     leave it out, when the engine has the vector)",
                    py_repr(value)
                ));
            }
            out.insert(key.clone(), value.clone());
        } else {
            println!("[server] warning: sampling.{key} is not a known key, ignored");
        }
    }
    Ok(out)
}

// ─── startup-line helpers (serve/config.py) ─────────────────────────────────
//
// The pure string builders of a model's startup line. `engine_item`/`start_items`/`engine_groups` come with the
// flag-table port (they read the console labels from data/flags.toml).

/// Python's `config.model_line`: a model's startup line — its name padded to the column of the longest name, then its
/// items. A name longer than `width` is kept whole; trailing whitespace is dropped.
pub fn model_line(name: &str, width: usize, items: &[String]) -> String {
    // Python's `{name:<{width}}` pads by character count, not bytes.
    let name_chars = name.chars().count();
    let padded = if name_chars < width {
        format!("{}{}", name, " ".repeat(width - name_chars))
    } else {
        name.to_string()
    };
    // Python's trailing `.rstrip()` drops the padding when there are no items.
    format!("[server] {padded} {}", items.join(" "))
        .trim_end()
        .to_string()
}

/// Python's `config.slots_text`: the startup slot line — the slots and the context each one can reach (the KV pool) or
/// holds (`--kv-pool full`). `requested` appends a note when it asked for more slots than there are.
#[allow(dead_code)] // staged: the server's startup banner prints the slot line with this.
pub fn slots_text(slots: i64, per_slot: i64, kv_pool: &str, requested: Option<i64>) -> String {
    let reach = if kv_pool == "full" { "" } else { "up to " };
    let mut line = format!("slots {slots} \u{d7} {reach}{per_slot} ctx");
    // Python's `if requested and requested > slots`: a zero or absent request says nothing.
    if let Some(req) = requested {
        if req != 0 && req > slots {
            line += &format!(" (requested --max-running {req}, check KV capacity with --kv-pool {kv_pool})");
        }
    }
    line
}

/// Python's `config.with_spec`: a model's items with `verify-window=N` the window the engine will run (its --gpu-plan
/// answer) in place of the flag as given, and `requested-spec=M` when an explicit --spec differs from it. `None` spec
/// is an engine with no answer: the items are left exactly as they are.
pub fn with_spec(items: &[String], spec: Option<i64>) -> Vec<String> {
    let spec = match spec {
        Some(spec) => spec,
        None => return items.to_vec(),
    };
    // the last "spec=" item's value, if any (Python's `next(... for x in reversed(items) ...)`)
    let requested: Option<&str> = items
        .iter()
        .rev()
        .find(|x| x.starts_with("spec="))
        .and_then(|x| x.split_once('='))
        .map(|(_, value)| value);
    let mut kept: Vec<String> = items.iter().filter(|x| !x.starts_with("spec=")).cloned().collect();
    kept.push(format!("verify-window={spec}"));
    // Python's `if not requested`: an empty value is as good as none.
    let requested = match requested {
        Some(value) if !value.is_empty() => value,
        _ => return kept,
    };
    // a --spec that is not a number counts as differing (Python's `except ValueError: differs = True`)
    let differs = requested.parse::<i64>().map_or(true, |n| n != spec);
    if differs {
        let mut out = kept;
        out.push(format!("requested-spec={requested}"));
        out
    } else {
        kept
    }
}

/// Python's `config.shared_line`: the items every model shares, with the idle sleep when all of several models sleep
/// after the same time; and whether it took the sleep (the models then do not say it each). The sleeps are the
/// `--idle-sleep` seconds, which data/flags.toml (:627) types as float, printed under Python's `:g` general format.
pub fn shared_line(shared: &[String], sleeps: &[Option<f64>]) -> (String, bool) {
    // `s = {x or 0 for x in sleeps}`: a missing or zero sleep collapses to 0. Python's set compares
    // by equality, so the values are collected and compared that way (f64 is not Ord).
    let values: Vec<f64> = sleeps.iter().map(|x| x.unwrap_or(0.0)).collect();
    let sleep = sleeps.len() > 1
        && values.iter().all(|v| *v == values[0])
        && values.first().is_some_and(|v| *v > 0.0);
    let mut parts: Vec<String> = shared.to_vec();
    if sleep {
        if let Some(value) = values.first() {
            parts.push(format!("sleep={}s", py_g(*value)));
        }
    }
    (parts.join(" "), sleep)
}

/// Python's `:g` general format for the sleep seconds: up to six significant digits with the trailing zeros
/// dropped, and the exponent form (`1e+06`) outside that. A whole number of seconds prints bare, which is the
/// case every real `--idle-sleep` lands in.
fn py_g(value: f64) -> String {
    // A whole number within the range prints bare: `300.0:g` is "300".
    if value == value.trunc() && value.abs() < 1e6 {
        return format!("{}", value as i64);
    }
    let exponent = value.abs().log10().floor() as i32;
    if exponent < -4 || exponent >= 6 {
        // Six significant digits in exponent form; Python drops the mantissa's trailing zeros.
        let mantissa = value / 10f64.powi(exponent);
        let rounded = (mantissa * 1e5).round() / 1e5;
        return format!(
            "{}e{}{:02}",
            rounded,
            if exponent < 0 { '-' } else { '+' },
            exponent.abs()
        );
    }
    // Fixed notation with the exponent's worth of decimals dropped, as `:g` does.
    let decimals = (5 - exponent).max(0) as usize;
    let text = format!("{:.*}", decimals, value);
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}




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
const SECRET_WORDS: [&str; 6] = ["key", "apikey", "token", "secret", "password", "passwd"];
/// Stands for a secret's value wherever a person or a model reads the settings, as `config.HIDDEN`.
pub const HIDDEN: &str = "(hidden)";

/// A `&str` as Python's `repr()` prints it (single quotes), the `{value!r}` of these converters' messages.
fn py_repr_str(text: &str) -> String {
    py_repr(&Value::String(text.to_string()))
}

/// `([a-z0-9])([A-Z])` -> `\1-\2`, the camelCase boundary split of `secret_name`.
static CAMEL_BOUNDARY: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"([a-z0-9])([A-Z])").unwrap());
/// `[^a-z0-9]+`, the word separator of `secret_name`.
static NON_ALNUM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[^a-z0-9]+").unwrap());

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
static KV_POOL_TOKEN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[1-9][0-9]{0,11}[kKM]?\z").unwrap());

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
const ENGINE_PATHS: [&str; 1] = ["ablate"];

/// `config.ENGINE_COMMA_LISTS`: the engine flags whose list value is joined with commas.
fn engine_comma_lists() -> &'static HashSet<String> {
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
fn engine_value_forms() -> &'static HashMap<String, Vec<String>> {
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
fn as_py_int(value: &Value) -> Option<i64> {
    let number = value.as_number()?;
    let text = number.to_string();
    if text.contains('.') || text.contains('e') || text.contains('E') {
        return None;
    }
    number.as_i64()
}

/// A value as Python's `str` of it: a string as it is, a number in its JSON text (which matches Python's `str`
/// for whole numbers, `x.0` for whole floats and the shortest round-trip for the rest).
fn py_value_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// `json.dumps` with Python's default separators (`, ` and `: `), for the error messages that quote a value.
fn py_json_dumps(value: &Value) -> String {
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
fn expand_user(path: &str) -> String {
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

// ---------------------------------------------------------------------------
// The engine-flag validation + startup-items cluster (`serve/config.py`). These check the words a config file or
// the command line carries against the flag table and render them as the engine's startup line. The CLI half that
// calls them (`config_check.problems`, the server's start-up) is not ported yet, so for now they are exercised
// only by the tests below.
// ---------------------------------------------------------------------------

/// `config.ENGINE_FLAGS`: the engine section of the flag table, `{key: entry}`.
fn engine_flags() -> Option<&'static BTreeMap<String, Toml>> {
    flag_table::load().get("engine")
}

/// One field of an engine flag's `flag` table, `None` when absent: `flag_table.facts(entry).get(key)`.
fn engine_fact<'a>(entry: &'a Toml, key: &str) -> Option<&'a Toml> {
    flag_table::facts(entry)
        .and_then(|facts| facts.as_table())
        .and_then(|table| table.get(key))
}

/// The whole-number word test of `check_engine_values`: `re.fullmatch(r"-?[0-9]+", text)`.
static WHOLE_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A-?[0-9]+\z").unwrap());

/// `config.INTEGER_RANGES[kind]`: the bounds a `--flag N` whole number must fall inside.
fn integer_range(kind: &str) -> (i64, i64) {
    match kind {
        "int" => (-(1i64 << 31), (1i64 << 31) - 1),
        _ => (i64::MIN, i64::MAX), // "i64"
    }
}

/// `config.COUNT_LIMITS.get(limit, (1 << 63) - 1)`: the ceiling of a `count` flag's value.
fn count_limit(limit: Option<&str>) -> i64 {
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
fn engine_names() -> &'static HashMap<String, String> {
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
const UNIT_SUFFIXES: [(&str, &str); 2] = [("-mib", "MiB"), ("-gib", "GiB")];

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





// ===========================================================================
// The v2 config CLI half: the argparse server parser, `parse_known_args` and
// `parse_settings` (serve/config.py). The config-FILE stack (config_dir /
// read_config / load_config_file / model_settings / option_words /
// settings_view / bench_args / engine_flags_of / engine_build_of) is a later
// slice; these are exercised on the command line alone, which is what the
// `Precedence`, `SamplingOptions`, `ThinkingBudget` and `SlotContext` tests do
// with `cfg=None`. Deviations: an unknown option never consumes the word after
// it and a known one always does (argparse's negative-number / option-string
// edge cases collapse to this); `int`/`float` accept Rust's syntax (Python's
// `int` also takes `1_0`, slot counts and ports never carry them).
// ===========================================================================

/// The repository root — Python's `serve.ROOT`, which config.py resolves the
/// `{root}/` flag-table defaults against. Here it is the install root (bin/, serve/, data/ under one
/// directory, as the Dockerfile lays it out), found from the running executable; the parent of serve-rs under
/// `cargo test`. Never the build machine's source path: that does not exist on a deployed machine.
pub fn root() -> PathBuf {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(locate_root).clone()
}

#[cfg(test)]
fn locate_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The nearest directory above the executable holding both `serve/` and `data/` (an install root, or the repo
/// checkout when run from `serve-rs/target/...`); else the working directory.
#[cfg(not(test))]
fn locate_root() -> PathBuf {
    let from_exe = std::env::current_exe().ok().and_then(|exe| {
        exe.parent()?
            .ancestors()
            .find(|dir| dir.join("serve").is_dir() && dir.join("data").is_dir())
            .map(Path::to_path_buf)
    });
    from_exe
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The config file's "version" — `config.CONFIG_VERSION` (config.py:26). The
/// config-file stack (a later slice) reads it; the parser itself does not yet.
#[allow(dead_code)]
pub const CONFIG_VERSION: i64 = 2;

/// One argparse action of a server option (`config.ACTIONS` / `parser_arguments`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Takes one value (the flag table names no action).
    Store,
    /// `action = "switch"`: a bare flag that sets true (`store_true`).
    Switch,
    /// `action = "on-off"`: `--name` and `--no-name` (`BooleanOptionalAction`).
    OnOff,
    /// `action = "append"`: repeatable, accumulates into a list.
    Append,
    /// `action = "optional"` (`nargs = "?"`): the value may be left out.
    Optional,
}

/// A value converter the flag table's `type` names (`config.CONVERTERS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ConverterKind {
    Int,
    Float,
    Lower,
    RunningCount,
    KvPool,
    Vision,
    ImageUrlHost,
    Budget,
    AnswerRoom,
    Cost,
    VideoTokens,
    /// The sampling key this option names (`config.sampling_option`).
    Sampling,
}

/// One `--flag` the server parser accepts (`config.build_parser` / `parser_arguments`).
#[derive(Clone, Debug)]
pub struct OptionSpec {
    /// The flag-table key as typed after `--` ("port", "cors-origin").
    pub name: String,
    /// The namespace attribute: the name with `-` replaced by `_`.
    pub dest: String,
    pub action: Action,
    pub converter: Option<ConverterKind>,
    /// The value the namespace starts at (`Value::Null` when the table has none).
    pub default: Value,
    pub choices: Vec<String>,
    /// `Optional`'s value when the word is given with no value of its own (`const`).
    pub const_value: Option<Value>,
}

/// The server's options, in the flag table's order (`config.build_parser`).
#[derive(Clone, Debug, Default)]
pub struct Parser {
    pub options: Vec<OptionSpec>,
}

/// argparse's namespace: every option at its default, overridden by the words.
pub type Namespace = Map<String, Value>;

/// Convert a flag-table `Toml` to the JSON value the namespace holds.
fn toml_to_value(t: &Toml) -> Value {
    if let Some(s) = t.as_str() {
        return Value::String(s.to_string());
    }
    if let Some(i) = t.as_integer() {
        return Value::from(i);
    }
    if let Some(f) = t.as_float() {
        return Value::from(f);
    }
    if let Some(b) = t.as_bool() {
        return Value::from(b);
    }
    Value::Null
}

/// Python's truthiness of a parsed value, for the `if a.max_running:` guards.
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n
            .as_i64()
            .map(|x| x != 0)
            .or_else(|| n.as_u64().map(|x| x != 0))
            .unwrap_or_else(|| n.as_f64().map(|f| f != 0.0).unwrap_or(true)),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::String(s) => !s.is_empty(),
    }
}

/// `config.build_parser`: the [server] section of data/flags.toml, in its order.
pub fn build_parser() -> Parser {
    let mut options: Vec<OptionSpec> = Vec::new();
    let server = match flag_table::load().get("server") {
        Some(server) => server,
        None => return Parser { options },
    };
    for (key, entry) in server {
        let facts = flag_table::facts(entry);
        let action = match facts.and_then(|f| f.get("action")).and_then(|a| a.as_str()) {
            Some("optional") => Action::Optional,
            Some("switch") => Action::Switch,
            Some("append") => Action::Append,
            Some("on-off") => Action::OnOff,
            _ => Action::Store,
        };
        let converter = facts
            .and_then(|f| f.get("type"))
            .and_then(|t| t.as_str())
            .and_then(|t| match t {
                "int" => Some(ConverterKind::Int),
                "float" => Some(ConverterKind::Float),
                "lower" => Some(ConverterKind::Lower),
                "running-count" => Some(ConverterKind::RunningCount),
                "kv-pool" => Some(ConverterKind::KvPool),
                "vision" => Some(ConverterKind::Vision),
                "image-url-host" => Some(ConverterKind::ImageUrlHost),
                "budget" => Some(ConverterKind::Budget),
                "answer-room" => Some(ConverterKind::AnswerRoom),
                "cost" => Some(ConverterKind::Cost),
                "video-tokens" => Some(ConverterKind::VideoTokens),
                "sampling" => Some(ConverterKind::Sampling),
                _ => None,
            });
        let choices = facts
            .and_then(|f| f.get("choices"))
            .and_then(|c| c.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_default();
        let const_value = facts.and_then(|f| f.get("const")).map(toml_to_value);
        // parser_arguments: a "{root}/" default resolves against the repo root; an
        // append with no default starts as an empty list unless default_none.
        let default = match facts.and_then(|f| f.get("default")) {
            Some(t) => match t.as_str().and_then(|s| s.strip_prefix("{root}/")) {
                Some(rest) => Value::String(root().join(rest).to_string_lossy().into_owned()),
                None => toml_to_value(t),
            },
            None if action == Action::Append => {
                let default_none = facts
                    .and_then(|f| f.get("default_none"))
                    .and_then(|b| b.as_bool())
                    .unwrap_or(false);
                if default_none {
                    Value::Null
                } else {
                    Value::Array(Vec::new())
                }
            }
            None => Value::Null,
        };
        options.push(OptionSpec {
            name: key.clone(),
            dest: key.replace('-', "_"),
            action,
            converter,
            default,
            choices,
            const_value,
        });
    }
    Parser { options }
}

/// `config.server_options`: {name: action} of the server's own options under their
/// flag-table names, apart from --config.
pub fn server_options(parser: &Parser) -> HashMap<String, Action> {
    let mut out = HashMap::new();
    for spec in &parser.options {
        if spec.name != "config" {
            out.insert(spec.name.clone(), spec.action);
        }
    }
    out
}

/// `config.vision_setting`: one of the --vision modes.
fn vision_setting(text: &str) -> Result<String, String> {
    crate::vision::vision_mode(&Value::String(text.to_string()))
}

/// `config.image_url_host`: HOST or HOST:PORT an image URL from another machine may name.
fn image_url_host(text: &str) -> Result<String, String> {
    crate::image_source::parse_url_host(text)
        .map(|_| text.trim().to_string())
        .map_err(|e| e.to_string())
}

/// `config.sampling_option`: the model file's check on a sampling launch value.
fn apply_sampling(key: &str, text: &str) -> Result<Value, String> {
    let spec = SAMPLING_KEYS
        .iter()
        .find(|s| s.key == key)
        .ok_or_else(|| format!("unknown sampling key {key}"))?;
    let is_int = std::ptr::fn_addr_eq(
        spec.convert as fn(&Value) -> Value,
        convert_int as fn(&Value) -> Value,
    );
    let refuse = || format!("expected {}, not {}", spec.expected, py_repr_str(text));
    let value = if is_int {
        // Python's int(): the widest integers first. int() refuses floats and
        // exponents, so an i64/u64 miss is a refusal, never an f64 fallback (an
        // f64 fallback would round -(2^63)-1 back onto -2^63 and accept it).
        if let Ok(n) = text.trim().parse::<i64>() {
            Value::from(n)
        } else if let Ok(u) = text.trim().parse::<u64>() {
            Value::from(u)
        } else {
            return Err(refuse());
        }
    } else {
        match text.trim().parse::<f64>() {
            Ok(v) => Value::from(v),
            Err(_) => return Err(refuse()),
        }
    };
    if !(spec.ok)(&value) {
        return Err(refuse());
    }
    Ok((spec.convert)(&value))
}

/// The `config.CONVERTERS` dispatch: one option's value word to the value the namespace holds.
fn apply_converter(kind: Option<ConverterKind>, dest: &str, text: &str) -> Result<Value, String> {
    let kind = match kind {
        Some(kind) => kind,
        None => return Ok(Value::String(text.to_string())),
    };
    let result = match kind {
        ConverterKind::Int => match text.trim().parse::<i64>() {
            Ok(n) => Value::from(n),
            Err(_) => return Err(format!("invalid int value: {}", py_repr_str(text))),
        },
        ConverterKind::Float => match text.trim().parse::<f64>() {
            Ok(v) => Value::from(v),
            Err(_) => return Err(format!("invalid float value: {}", py_repr_str(text))),
        },
        ConverterKind::Lower => Value::String(text.to_lowercase()),
        ConverterKind::RunningCount => match running_count(text)? {
            RunningCount::One(n) => Value::from(n),
            RunningCount::Many(counts) => Value::Array(counts.into_iter().map(Value::from).collect()),
        },
        ConverterKind::KvPool => Value::String(kv_pool_setting(text)?),
        ConverterKind::Vision => Value::String(vision_setting(text)?),
        ConverterKind::ImageUrlHost => Value::String(image_url_host(text)?),
        ConverterKind::Budget => Value::from(budget_count(text)?),
        ConverterKind::AnswerRoom => match answer_room(text)? {
            AnswerRoom::Auto => Value::String("auto".to_string()),
            AnswerRoom::Tokens(n) => Value::from(n),
        },
        ConverterKind::Cost => Value::from(cost_rate(text)?),
        ConverterKind::VideoTokens => Value::from(video_tokens(text)?),
        ConverterKind::Sampling => apply_sampling(dest, text)?,
    };
    Ok(result)
}

/// argparse's `parse_known_args` with `allow_abbrev=False`: every option at its
/// default, overridden by the words; the unrecognised words come back as
/// `extras`. An unknown option does not consume the word after it; a known one
/// does. `Err` is an argparse error (SystemExit(2) in Python).
pub fn parse_known_args(parser: &Parser, words: &[String]) -> Result<(Namespace, Vec<String>), String> {
    let mut ns: Namespace = Namespace::new();
    for spec in &parser.options {
        ns.insert(spec.dest.clone(), spec.default.clone());
    }
    let mut index: HashMap<String, (usize, bool)> = HashMap::new();
    for (i, spec) in parser.options.iter().enumerate() {
        index.insert(format!("--{}", spec.name), (i, false));
        if spec.action == Action::OnOff {
            index.insert(format!("--no-{}", spec.name), (i, true));
        }
    }
    let mut extras: Vec<String> = Vec::new();
    let mut i = 0;
    while i < words.len() {
        let word = words[i].clone();
        if word == "--" {
            extras.extend_from_slice(&words[i + 1..]);
            break;
        }
        let (opt_part, inline) = match word.find('=') {
            Some(pos) => (word[..pos].to_string(), Some(word[pos + 1..].to_string())),
            None => (word.clone(), None),
        };
        let looks_like_option = opt_part.starts_with('-') && opt_part.len() >= 2;
        if !looks_like_option {
            extras.push(word);
            i += 1;
            continue;
        }
        let Some(&(spec_idx, negated)) = index.get(&opt_part) else {
            extras.push(word);
            i += 1;
            continue;
        };
        let spec = &parser.options[spec_idx];
        match spec.action {
            Action::Switch | Action::OnOff => {
                ns.insert(spec.dest.clone(), Value::Bool(!negated));
                i += 1;
            }
            Action::Store | Action::Append | Action::Optional => {
                let converted = if let Some(v) = inline {
                    apply_converter(spec.converter, &spec.dest, &v)
                        .map_err(|e| format!("argument --{}: {}", spec.name, e))?
                } else if i + 1 < words.len() {
                    let next = words[i + 1].clone();
                    let next_is_option = next.starts_with('-') && next.len() >= 2;
                    let consume = spec.action != Action::Optional || !next_is_option;
                    if consume {
                        i += 1;
                        apply_converter(spec.converter, &spec.dest, &next)
                            .map_err(|e| format!("argument --{}: {}", spec.name, e))?
                    } else if spec.action == Action::Optional {
                        spec.const_value.clone().unwrap_or(Value::Null)
                    } else {
                        return Err(format!("argument --{}: expected one argument", spec.name));
                    }
                } else if spec.action == Action::Optional {
                    spec.const_value.clone().unwrap_or(Value::Null)
                } else {
                    return Err(format!("argument --{}: expected one argument", spec.name));
                };
                if !spec.choices.is_empty() {
                    let ok = converted.as_str().is_some_and(|s| spec.choices.iter().any(|c| c.as_str() == s));
                    if !ok {
                        return Err(format!(
                            "argument --{}: invalid choice: {} (choose {})",
                            spec.name,
                            converted,
                            spec.choices.join(", ")
                        ));
                    }
                }
                match spec.action {
                    Action::Append => {
                        let mut items = match ns.get(&spec.dest) {
                            Some(Value::Array(a)) => a.clone(),
                            _ => Vec::new(),
                        };
                        items.push(converted);
                        ns.insert(spec.dest.clone(), Value::Array(items));
                    }
                    _ => {
                        ns.insert(spec.dest.clone(), converted);
                    }
                }
                i += 1;
            }
        }
    }
    Ok((ns, extras))
}

/// The four things `config.parse_settings` returns: the parsed options, the words
/// they came from, and the engine words from the file and the command line.
#[derive(Debug)]
pub struct Parsed {
    pub args: Namespace,
    /// The words the namespace's values came from — the config file's and the command
    /// line's combined. Python's `used_argv = settings[0][1]` (server.py:618); the API-key
    /// bootstrap scans it for an empty `--api-key` (server.py:619-623). The config console
    /// will echo the parsed command words through it too.
    pub argv: Vec<String>,
    pub file_words: Vec<String>,
    pub cli_words: Vec<String>,
}

/// `config.parse_settings`: (args, argv, file_words, cli_words). The engine reads
/// its flags in order and a later one wins, so file words then command-line words
/// keep command line > config file > defaults. `Err` is a SystemExit(2).
pub fn parse_settings(
    parser: &Parser,
    cli: &[String],
    server_argv: &[String],
    model_argv: &[String],
    words: &[String],
) -> Result<Parsed, String> {
    let (a_cli, extras) = parse_known_args(parser, cli)?;
    let mut cli_words = split_engine_extras(&extras)?;
    let mut file_argv: Vec<String> = server_argv.to_vec();
    file_argv.extend_from_slice(model_argv);
    let mut file_words = words.to_vec();
    let mut combined = file_argv.clone();
    combined.extend_from_slice(cli);
    let (mut a, _again) = parse_known_args(parser, &combined)?;
    a.insert("skipped".to_string(), Value::Array(Vec::new()));
    // The sampling keys that were given, and which of them came from the command line.
    let mut sampling_launch = Map::new();
    let mut sampling_cli = Vec::new();
    for spec in SAMPLING_KEYS {
        if let Some(v) = a.get(spec.key) {
            if !v.is_null() {
                sampling_launch.insert(spec.key.to_string(), v.clone());
                if matches!(a_cli.get(spec.key), Some(v) if !v.is_null()) {
                    sampling_cli.push(Value::String(spec.key.to_string()));
                }
            }
        }
    }
    a.insert("sampling_launch".to_string(), Value::Object(sampling_launch));
    a.insert("sampling_cli".to_string(), Value::Array(sampling_cli));
    // The cost settings given on the command line.
    let mut pricing_cli = Vec::new();
    for (flag, attr) in [
        ("--cost-in", "cost_in"),
        ("--cost-out", "cost_out"),
        ("--cost-cache-write", "cost_cache_write"),
        ("--cost-cache-hit", "cost_cache_hit"),
    ] {
        if cli.iter().any(|w| w == flag || w.starts_with(&format!("{flag}="))) {
            pricing_cli.push(Value::String(attr.to_string()));
        }
    }
    a.insert("pricing_cli".to_string(), Value::Array(pricing_cli));
    if a.get("vision_cache_mib").and_then(|v| v.as_i64()).is_some_and(|n| n < 0) {
        return Err("--vision-cache-mib must be nonnegative".to_string());
    }
    if a.get("vision").and_then(|v| v.as_str()) == Some("") {
        return Err(crate::vision::VISION_USAGE.to_string());
    }
    // A repeatable command-line option replaces the file's.
    for spec in &parser.options {
        if spec.action == Action::Append {
            if let Some(cli_val) = a_cli.get(&spec.dest) {
                if cli_val != &spec.default {
                    a.insert(spec.dest.clone(), cli_val.clone());
                }
            }
        }
    }
    // A per-card list ("16,8", pool only) is kept aside for the replicas; everything
    // else sees the largest count.
    a.insert("max_running_cards".to_string(), Value::Null);
    if let Some(Value::Array(cards)) = a.get("max_running").cloned() {
        let counts: Vec<Value> = cards;
        let largest = counts
            .iter()
            .filter_map(|v| v.as_i64().or_else(|| v.as_u64().map(|u| u as i64)))
            .max()
            .unwrap_or(0);
        a.insert("max_running_cards".to_string(), Value::Array(counts));
        a.insert("max_running".to_string(), Value::from(largest));
    }
    if py_truthy(a.get("max_running").unwrap_or(&Value::Null)) {
        let largest = a
            .get("max_running")
            .and_then(|v| v.as_i64().or_else(|| v.as_u64().map(|u| u as i64)))
            .unwrap_or(0);
        if py_truthy(a_cli.get("max_running").unwrap_or(&Value::Null)) {
            cli_words.push("--max-running".to_string());
            cli_words.push(largest.to_string());
        } else {
            file_words.push("--max-running".to_string());
            file_words.push(largest.to_string());
        }
    }
    if a.get("kv_pool").and_then(|v| v.as_str()) != Some("on") {
        let kv = a.get("kv_pool").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if a_cli.get("kv_pool").and_then(|v| v.as_str()) != Some("on") {
            cli_words.push("--kv-pool".to_string());
            cli_words.push(kv);
        } else {
            file_words.push("--kv-pool".to_string());
            file_words.push(kv);
        }
    }
    let mut argv = file_argv;
    argv.extend_from_slice(cli);
    Ok(Parsed {
        args: a,
        argv,
        file_words,
        cli_words,
    })
}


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

fn scope_options(scope: &str) -> HashSet<String> {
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
static CONFIG_PATHS: LazyLock<HashSet<String>> = LazyLock::new(|| {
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
static ENTRY_OPTIONS: LazyLock<HashSet<String>> = LazyLock::new(|| scope_options("model-entry"));
/// `config.MODEL_OPTIONS`: server options an entry or the shared "engine" may set (`scope = "entry"`).
static MODEL_OPTIONS: LazyLock<HashSet<String>> = LazyLock::new(|| scope_options("entry"));

/// `config.ENTRY_OPTIONS` as a set — `config_edit`'s key tables are built from it.
pub(crate) fn entry_options() -> &'static HashSet<String> {
    &ENTRY_OPTIONS
}

/// `config.MODEL_OPTIONS` as a set — `config_edit`'s key tables are built from it.
pub(crate) fn model_options() -> &'static HashSet<String> {
    &MODEL_OPTIONS
}

/// `os.path.abspath` then normalise: absolute against the cwd, `.`/`..` collapsed, symlinks left alone.
fn norm_abs(path: &str) -> PathBuf {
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
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// A JSON number holding a whole value (Python's `isinstance(value, int)`, booleans excluded).
fn is_int_value(v: &Value) -> bool {
    matches!(v, Value::Number(n) if n.is_i64() || n.is_u64())
}

/// An `answer-room` as the command line carries it: `auto` or the token count.
fn answer_room_text(room: AnswerRoom) -> String {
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


// ===========================================================================
// The v2 config CLI half, the engine probes and `config_check` (serve/config.py
// `engine_flags_of` / `engine_build_of` / `model_settings` / `bench_args`, serve/config_check.py
// `problems` and `main`). Deviations: the engine
// probes run `[bin, flag]` with a 30 s poll timeout (Python's subprocess timeout,
// OSError/timeout -> None); `problems` and `bench_args` take the engine-flags source as a closure
// (the Rust stand-in for mock.patch.object(config_check, "engine_flags_of", ...)).
// ===========================================================================

/// Runs `[engine_bin, flag]` and collects its output, or `None` when it cannot be run or does not
/// answer within 30 s (Python's `subprocess.run(..., timeout=30)`; OSError/SubprocessError -> None).
fn run_probe(engine_bin: &str, flag: &str) -> Option<std::process::Output> {
    use std::process::{Command, Stdio};
    // ETXTBSY: the engine binary was written moments ago and a child forked during
    // the write still holds it open for writing (only the parallel test suite sees
    // this; Python's serial tests never do). The holder exits in milliseconds —
    // wait briefly and retry, then give up as Python's OSError would.
    const ETXTBSY: i32 = 26;
    const SPAWN_ATTEMPTS: usize = 5;
    const SPAWN_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(20);
    let mut attempts = 0;
    let mut child = loop {
        match Command::new(engine_bin)
            .arg(flag)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(c) => break c,
            Err(e) if e.raw_os_error() == Some(ETXTBSY) && attempts < SPAWN_ATTEMPTS => {
                attempts += 1;
                std::thread::sleep(SPAWN_RETRY_DELAY);
            }
            Err(_) => return None,
        }
    };
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    child.wait_with_output().ok()
}

/// `config.engine_flags_of`: the long flags the engine binary accepts, as it lists them itself
/// (`--list-flags`, which touches no GPU); `Ok(None)` when it cannot be run. `Err` for a binary that
/// runs but does not list its flags: it predates the option.
pub fn engine_flags_of_bin(engine_bin: &str) -> Result<Option<HashSet<String>>, String> {
    let output = match run_probe(engine_bin, "--list-flags") {
        Some(o) => o,
        None => return Ok(None),
    };
    let stdout = String::from_utf8_lossy(&output.stdout).to_string();
    let flags: HashSet<String> = stdout
        .split_whitespace()
        .filter(|w| w.starts_with("--"))
        .map(|w| w.to_string())
        .collect();
    if !output.status.success() || flags.is_empty() {
        return Err(format!("{engine_bin} does not list its flags (--list-flags): rebuild the engine"));
    }
    Ok(Some(flags))
}

/// `config.engine_build_of`'s {"version", "commit"}: what the engine binary's `--version` says.
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)] // staged: the console shows the engine's build before any model loads.
pub struct EngineBuild {
    pub version: String,
    pub commit: Option<String>,
}

#[allow(dead_code)] // staged: the console shows the engine's build before any model loads.
static VERSION_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\Av(\S+)(?: \(([^()\s]+)\))?\z").unwrap());

/// `config.engine_build_of`: {"version", "commit"} of the engine binary as `--version` prints it
/// (v0.10.0 (2b6848c5cb); the version alone outside a git checkout); `None` when it cannot be run or
/// says neither.
#[allow(dead_code)] // staged: the console shows the engine's build before any model loads.
pub fn engine_build_of_bin(engine_bin: &str) -> Option<EngineBuild> {
    let output = run_probe(engine_bin, "--version")?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let caps = VERSION_RE.captures(&stdout)?;
    let version = caps.get(1)?.as_str().to_string();
    let commit = caps.get(2).map(|m| m.as_str().to_string());
    Some(EngineBuild { version, commit })
}

/// `config.model_settings`: parse_settings() for each model the server runs — the --config file's
/// entries, else the command line's one. `refused(path, group)` says a model has no such engine flag;
/// a top-level setting it refuses is left out of that model's words and named in `args["skipped"]`.
/// With --config the command line's settings apply to every entry. `text`: as in read_config.
pub fn model_settings(
    parser: &Parser,
    cli: &[String],
    refused: Option<&(dyn Fn(&str, &[String]) -> Result<bool, String> + Sync)>,
    text: Option<&str>,
) -> Result<Vec<Parsed>, String> {
    let (a_cli, _extras) = parse_known_args(parser, cli)?;
    let config_path: Option<String> = a_cli
        .get("config")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let config_path = match config_path {
        None => return Ok(vec![parse_settings(parser, cli, &[], &[], &[])?]),
        Some(p) => p,
    };
    let mut given: Vec<&str> = Vec::new();
    if py_truthy(a_cli.get("model").unwrap_or(&Value::Null)) {
        given.push("--model");
    }
    if py_truthy(a_cli.get("alias").unwrap_or(&Value::Null)) {
        given.push("--alias");
    }
    if !given.is_empty() {
        let verb = if given.len() == 1 { "is" } else { "are" };
        return Err(format!("{} {} not supported when using a config file", given.join(" and "), verb));
    }
    let cfg = load_config_file(&config_path, parser, None, text)?;
    // The engine probes of every entry run at once; one probe per distinct (model file, flag group).
    let mut probes: Vec<(String, Vec<String>)> = Vec::new();
    for entry in &cfg.models {
        for group in engine_groups(&entry.shared_words) {
            if !probes.iter().any(|(p, g)| p == &entry.path && *g == group) {
                probes.push((entry.path.clone(), group));
            }
        }
    }
    let mut answers: HashMap<(String, Vec<String>), bool> = HashMap::new();
    if let Some(refused_fn) = refused {
        let results = crate::parallel::parallel_map(|p: &(String, Vec<String>)| refused_fn(&p.0, &p.1), &probes)?;
        for (probe, answer) in probes.iter().cloned().zip(results) {
            answers.insert(probe, answer);
        }
    }
    let mut out: Vec<Parsed> = Vec::new();
    for entry in &cfg.models {
        let mut kept: Vec<String> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        for group in engine_groups(&entry.shared_words) {
            if answers.get(&(entry.path.clone(), group.clone())).copied().unwrap_or(false) {
                if let Some(first) = group.first() {
                    skipped.push(first.clone());
                }
            } else {
                kept.extend(group);
            }
        }
        let mut words = kept.clone();
        words.extend_from_slice(&entry.own_words);
        let mut settings = parse_settings(parser, cli, &cfg.server_argv, &entry.argv, &words)?;
        settings.args.insert(
            "skipped".to_string(),
            Value::Array(skipped.iter().map(|s| Value::String(s.clone())).collect()),
        );
        out.push(settings);
    }
    Ok(out)
}

/// `config.bench_args`: the engine arguments for a benchmark — the model's engine words and its GPU
/// selection. The server options and request settings stay with the server. `engine_flags_of` is the
/// engine-flags source (the Rust stand-in for the module's `engine_flags_of`, which production runs as
/// the engine binary): `Err` is a binary that runs but lists no flags, `Ok(None)` one it cannot run.
#[allow(dead_code)] // staged: basalt-bench builds its engine arguments with these.
pub fn bench_args(
    path: &str,
    engine_bin: &str,
    engine_flags_of: &dyn Fn(&str) -> Result<Option<HashSet<String>>, String>,
) -> Result<Vec<String>, String> {
    let parser = build_parser();
    let cli = [String::from("--config"), path.to_string()];
    let settings = model_settings(&parser, &cli, None, None)?;
    if settings.len() != 1 {
        return Err("basalt-bench needs exactly one model in the config file".to_string());
    }
    let parsed = &settings[0];
    let words = parsed.file_words.clone();
    let known = match engine_flags_of(engine_bin)? {
        Some(flags) => flags,
        None => return Err(format!("cannot run {engine_bin} --list-flags")),
    };
    check_engine_flags(&words, Some(&known), "engine")?;
    let model = parsed
        .args
        .get("model")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_default();
    let mut out = vec![String::from("--model"), model];
    for (flag, key) in [("--gpu", "gpu"), ("--gpu-mode", "gpu_mode"), ("--gpu-share", "gpu_share")] {
        if let Some(value) = parsed.args.get(key).and_then(|v| v.as_str()) {
            out.push(flag.to_string());
            out.push(value.to_string());
        }
    }
    out.extend_from_slice(&words);
    if out.iter().any(|word| word.is_empty() || word.contains('\0')) {
        return Err("empty argument or NUL in an engine argument".to_string());
    }
    Ok(out)
}

/// One `config_check.problems` error: the place in the file it is about (or `None`) and its message.
#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    pub path: Option<String>,
    pub message: String,
}

/// `config_check.WHERE`: a message that starts with the setting it is about (server.port, engine.kv,
/// models[1].gpu, models[0]) or an option the command-line parser refused (argument --port: ...).
static WHERE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:((?:server|engine|models\[\d+\])(?:\.[^\s:]+)?): |argument (--[\w-]+): )").unwrap()
});

fn parse_where(text: &str) -> Problem {
    match WHERE.captures(text) {
        Some(caps) => {
            let path = caps
                .get(1)
                .map(|m| m.as_str().to_string())
                .or_else(|| caps.get(2).map(|m| m.as_str().to_string()));
            let msg_start = caps.get(0).map(|m| m.end()).unwrap_or(0);
            Problem {
                path,
                message: text[msg_start..].to_string(),
            }
        }
        None => Problem {
            path: None,
            message: text.to_string(),
        },
    }
}

/// `config_check.problems`: the errors of the config file at `path`, each {path, message}; empty when
/// it is fine. `engine_flags_of` is the engine-flags source (production runs the engine binary; a
/// test returns a fixed set — the Rust stand-in for mock.patch.object of it). `text` stands for the
/// file's contents.
pub fn problems(
    path: &str,
    engine_bin: Option<&str>,
    text: Option<&str>,
    engine_flags_of: &dyn Fn(&str) -> Result<Option<HashSet<String>>, String>,
) -> Vec<Problem> {
    let mut messages: Vec<String> = Vec::new();
    let parser = build_parser();
    let mut cfg: Option<ConfigFile> = None;
    let mut outer_err: Option<String> = None;
    match load_config_file(path, &parser, Some(&mut messages), text) {
        Ok(c) => cfg = Some(c),
        Err(e) => outer_err = Some(e),
    }
    if outer_err.is_none() {
        let cfg = cfg.as_ref().unwrap();
        if messages.is_empty() {
            let model_cli = vec![String::from("--config"), path.to_string()];
            if let Err(e) = model_settings(&parser, &model_cli, None, text) {
                messages.push(e);
            }
        }
        // The "engine" flags are the same in every entry: say each unknown one once.
        let mut known: Option<HashSet<String>> = None;
        let mut flags_err: Option<String> = None;
        if let Some(bin) = engine_bin {
            match engine_flags_of(bin) {
                Ok(k) => known = k,
                Err(e) => flags_err = Some(e),
            }
        }
        if let Some(e) = flags_err {
            outer_err = Some(e);
        } else {
            let mut shared: Vec<Vec<String>> = Vec::new();
            for entry in &cfg.models {
                for g in engine_groups(&entry.shared_words) {
                    if !shared.contains(&g) {
                        shared.push(g);
                    }
                }
            }
            let mut checks: Vec<(String, Vec<String>)> = Vec::new();
            for g in &shared {
                checks.push((String::from("engine"), g.clone()));
            }
            for (i, entry) in cfg.models.iter().enumerate() {
                for g in engine_groups(&entry.own_words) {
                    checks.push((format!("models[{i}]"), g));
                }
            }
            for (where_, group) in &checks {
                if let Err(e) = check_engine_flags(group, known.as_ref(), where_.as_str()) {
                    messages.push(e);
                }
                if let Err(e) = check_engine_values(group, where_.as_str()) {
                    messages.push(e);
                }
            }
        }
    }
    if let Some(e) = outer_err {
        messages.push(e);
    }
    let mut seen: Vec<String> = Vec::new();
    let mut out: Vec<Problem> = Vec::new();
    for m in messages {
        if seen.contains(&m) {
            continue;
        }
        seen.push(m.clone());
        out.push(parse_where(&m));
    }
    out
}

/// `config_check.main`'s three arguments: the config file to check (required), the engine binary to
/// check its flags against (optional), and `--json` (report the errors as a JSON document).
struct CheckArgs {
    file: String,
    engine_bin: Option<String>,
    json: bool,
}

/// `config_check.main`'s front-door help (what argparse's `--help` prints for this parser).
fn check_help_text() -> String {
    let description = "Checks a --config file without starting the server: every setting the server would refuse, as its message and the place in";
    let mut s = String::new();
    s.push_str("usage: python -m serve.config_check [-h] [--engine-bin ENGINE_BIN] [--json] file\n");
    s.push('\n');
    s.push_str(description);
    s.push_str("\n\n");
    s.push_str("positional arguments:\n  file\n\n");
    s.push_str("options:\n");
    s.push_str("  -h, --help            show this help message and exit\n");
    s.push_str("  --engine-bin ENGINE_BIN\n");
    s.push_str("  --json\n");
    s
}

/// `config_check.main`'s argument parsing, as its own argparse parser would do it: `file` is a
/// required positional, `--engine-bin` takes a value, `--json` is a flag. `Ok(None)` is `--help`/`-h`
/// (exit 0); `Err` is the message of the failure that makes `main` exit 2 (SystemExit). The exact
/// argparse usage/error text is not reproduced — only the exit code and a short message.
fn parse_check_args(argv: &[String]) -> Result<Option<CheckArgs>, String> {
    let mut file: Option<String> = None;
    let mut engine_bin: Option<String> = None;
    let mut json = false;
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        if arg == "--help" || arg == "-h" {
            return Ok(None);
        } else if arg == "--json" {
            json = true;
        } else if arg == "--engine-bin" {
            i += 1;
            if i >= argv.len() {
                return Err("--engine-bin: expected one argument".to_string());
            }
            engine_bin = Some(argv[i].clone());
        } else if let Some(value) = arg.strip_prefix("--engine-bin=") {
            engine_bin = Some(value.to_string());
        } else if arg.starts_with('-') && arg != "-" {
            return Err(format!("unrecognized arguments: {arg}"));
        } else if file.is_none() {
            file = Some(arg.to_string());
        } else {
            return Err(format!("unrecognized arguments: {arg}"));
        }
        i += 1;
    }
    let file = match file {
        Some(f) => f,
        None => return Err("the following arguments are required: file".to_string()),
    };
    Ok(Some(CheckArgs { file, engine_bin, json }))
}

/// The result of a `config_check` run: the exit code (0 the file is fine, 1 it has errors, 2 the
/// arguments could not be parsed) and the text it would write to standard output (the `--json`
/// document) and standard error (one `FILE: PATH: MESSAGE` line per error).
#[derive(Debug, Clone, PartialEq)]
pub struct CheckOutcome {
    pub code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// `config_check.main`'s logic, pure. `engine_flags_of` is the engine-flags source handed to
/// `problems` (the Rust stand-in for the module's `engine_flags_of`, which production runs as the
/// engine binary). On arguments that cannot be parsed the exit code is 2 (Python's SystemExit).
pub fn run_config_check(
    argv: &[String],
    engine_flags_of: &dyn Fn(&str) -> Result<Option<HashSet<String>>, String>,
) -> CheckOutcome {
    let args = match parse_check_args(argv) {
        Ok(None) => {
            return CheckOutcome {
                code: 0,
                stdout: check_help_text(),
                stderr: String::new(),
            };
        }
        Ok(Some(args)) => args,
        Err(message) => {
            return CheckOutcome {
                code: 2,
                stdout: String::new(),
                stderr: format!("{message}\n"),
            };
        }
    };
    let errors = problems(&args.file, args.engine_bin.as_deref(), None, engine_flags_of);
    let code = if errors.is_empty() { 0 } else { 1 };
    if args.json {
        let mut errors_json: Vec<Value> = Vec::new();
        for e in &errors {
            let path = match &e.path {
                Some(p) => Value::String(p.clone()),
                None => Value::Null,
            };
            let mut obj = serde_json::Map::new();
            obj.insert("path".to_string(), path);
            obj.insert("message".to_string(), Value::String(e.message.clone()));
            errors_json.push(Value::Object(obj));
        }
        let mut doc = serde_json::Map::new();
        doc.insert("file".to_string(), Value::String(args.file.clone()));
        doc.insert("ok".to_string(), Value::Bool(errors.is_empty()));
        doc.insert("errors".to_string(), Value::Array(errors_json));
        let stdout = serde_json::to_string_pretty(&Value::Object(doc)).unwrap_or_default();
        CheckOutcome {
            code,
            stdout: format!("{stdout}\n"),
            stderr: String::new(),
        }
    } else {
        let mut stderr = String::new();
        for e in &errors {
            match &e.path {
                Some(p) => stderr.push_str(&format!("{}: {}: {}\n", args.file, p, e.message)),
                None => stderr.push_str(&format!("{}: {}\n", args.file, e.message)),
            }
        }
        CheckOutcome {
            code,
            stdout: String::new(),
            stderr,
        }
    }
}

/// `config_check.main`: run [`run_config_check`] against the production engine-flags probe
/// ([`engine_flags_of_bin`]) and write its output; returns the process exit code (0 fine, 1 errors,
/// 2 unparsable arguments).
///
/// Nothing calls this yet: the binary's CLI grows a `config_check` entry point with the start-up
/// wiring, the way `python -m serve.config_check` is its own front door.
#[allow(dead_code)]
pub fn config_check_main(argv: &[String]) -> i32 {
    let outcome = run_config_check(argv, &engine_flags_of_bin);
    if !outcome.stdout.is_empty() {
        print!("{}", outcome.stdout);
    }
    if !outcome.stderr.is_empty() {
        eprint!("{}", outcome.stderr);
    }
    outcome.code
}

#[cfg(test)]
#[path = "../test/test_config.rs"]
mod tests;
