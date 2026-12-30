//! `start_checks.py`: what the settings alone say about a start — the checks the server makes
//! before it listens, with no engine and no model file opened for its contents. An `Err` is a
//! Python `ValueError` naming what stops the start.

use std::path::Path;

use serde_json::Value;

use crate::config::{check_engine_flags, Namespace, Parsed};
use crate::qwen4::py_repr;
use crate::suspend;
use crate::vision::{check_gpu, gpu_text};

/// The text of a string field, `""` when absent — Python's `None` is falsy like `""`, so both
/// mean "not given" to these checks.
fn text_of(args: &Namespace, key: &str) -> String {
    match args.get(key) {
        Some(Value::String(s)) => s.clone(),
        _ => String::new(),
    }
}

fn flag_of(args: &Namespace, key: &str) -> bool {
    matches!(args.get(key), Some(Value::Bool(true)))
}

/// Python's `f"{a.config}"`: the path as given, or `None` when the key is absent.
fn config_shown(args: &Namespace) -> String {
    match args.get("config") {
        Some(Value::String(s)) => s.clone(),
        _ => "None".to_string(),
    }
}

/// `Path(text).name` on this host: the last `/`-separated component (pathlib on POSIX splits on
/// `/` only, and a trailing slash names the last component before it).
fn path_name(text: &str) -> String {
    let trimmed = text.trim_end_matches('/');
    match trimmed.rsplit_once('/') {
        Some((_, name)) => name.to_string(),
        None => trimmed.to_string(),
    }
}

/// Python's `e.strerror or e`: Rust's `io::Error` Display carries the same text plus an
/// " (os error N)" suffix.
fn os_error_text(e: &std::io::Error) -> String {
    let text = e.to_string();
    match text.rfind(" (os error ") {
        Some(at) => text[..at].to_string(),
        None => text,
    }
}

/// `start_checks.model_file_problems`: one plain line for each configured model whose file is
/// missing, a directory or unreadable (the same paths the engine is given: relative ones are
/// already resolved against the config file).
pub fn model_file_problems(settings: &[Parsed]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, parsed) in settings.iter().enumerate() {
        let args = &parsed.args;
        let model = text_of(args, "model");
        let engine_bin = text_of(args, "engine_bin");
        let config = text_of(args, "config");
        if model.is_empty() || engine_bin.is_empty() || (flag_of(args, "mock_engine") && !config.is_empty()) {
            continue;
        }
        let alias = text_of(args, "alias");
        let (who, where_) = if !config.is_empty() {
            (
                if alias.is_empty() {
                    format!("models[{i}]")
                } else {
                    format!("model '{alias}'")
                },
                format!(" (the \"model\" key in {})", path_name(&config)),
            )
        } else {
            ("model".to_string(), " (--model)".to_string())
        };
        let path = Path::new(&model);
        let why = if path.is_dir() {
            format!("{model} is a directory, not a model file")
        } else if !path.exists() {
            format!("file not found: {model}")
        } else {
            match std::fs::File::open(path) {
                Ok(_) => continue,
                Err(e) => format!("can't read {model}: {}", os_error_text(&e)),
            }
        };
        out.push(format!("{who}: {why}{where_}"));
    }
    out
}

/// `start_checks.pack_model`: whether the model is a pack the engine loads (the scripted engine
/// of a config file reads no model files).
pub fn pack_model(args: &Namespace) -> bool {
    !text_of(args, "model").is_empty() && !(flag_of(args, "mock_engine") && !text_of(args, "config").is_empty())
}

/// `start_checks.check_settings`: what one configured model's settings alone say, with no engine
/// and no file read; `Err` for what stops the start.
pub fn check_settings(args: &Namespace, file_engine: &[String], cli_engine: &[String]) -> Result<(), String> {
    let null = Value::Null;
    check_gpu(
        args.get("gpu").unwrap_or(&null),
        args.get("gpu_mode").unwrap_or(&null),
        args.get("gpu_share").unwrap_or(&null),
    )?;
    let pool = gpu_text(args.get("gpu_mode").unwrap_or(&null)) == "pool";
    let mock = flag_of(args, "mock_engine");
    if pool && mock {
        return Err("gpu-mode pool needs the engine, not --mock-engine".to_string());
    }
    if !mock && (text_of(args, "model").is_empty() || text_of(args, "engine_bin").is_empty()) {
        return Err(
            "the server needs --model and the engine binary: run it as basalt serve --config FILE (or --mock-engine)"
                .to_string(),
        );
    }
    if (!file_engine.is_empty() || !cli_engine.is_empty()) && text_of(args, "model").is_empty() {
        return Err("engine flags need --model".to_string());
    }
    if file_engine.iter().any(|w| w == "--gpu-plan") {
        return Err(format!(
            "--config {}: --gpu-plan is a command-line dry run for one explicit model",
            config_shown(args)
        ));
    }
    if pack_model(args) {
        if text_of(args, "engine_bin").is_empty() {
            return Err("--model needs --engine-bin BINARY".to_string());
        }
        // No engine to ask yet: the words that are never engine flags.
        check_engine_flags(file_engine, None, &format!("--config {}", config_shown(args)))?;
        check_engine_flags(cli_engine, None, "command line")?;
    }
    Ok(())
}

/// `start_checks.check_model_cache`: the model cache's setting against the options and the number
/// of models; `Err` for one that cannot work.
pub fn check_model_cache(args: &Namespace, models: usize) -> Result<(), String> {
    let mib = args.get("model_cache_mib").and_then(|v| v.as_i64()).unwrap_or(0);
    if mib < 0 {
        return Err(format!("--model-cache-mib {mib} must be 0 (off) or more"));
    }
    if mib == 0 {
        return Ok(());
    }
    if models < 2 {
        return Err("--model-cache-mib parks a model when the router switches to another: it needs two or more models in --config".to_string());
    }
    if flag_of(args, "mock_engine") {
        return Err("--model-cache-mib needs the engine, not --mock-engine".to_string());
    }
    if !suspend::available() {
        return Err("--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine asleep in RAM (idle-sleep uses the same)".to_string());
    }
    Ok(())
}

/// `start_checks.check_router_limits`: the router's own settings, before the server listens;
/// `Err` for one out of range.
pub fn check_router_limits(args: &Namespace) -> Result<(), String> {
    let loaded = args.get("max_loaded_models").and_then(|v| v.as_i64()).unwrap_or(1);
    if loaded < 1 {
        return Err(format!("--max-loaded-models {loaded} must be at least 1"));
    }
    let queue = args.get("max_queue").and_then(|v| v.as_i64()).unwrap_or(0);
    if queue < 0 {
        return Err(format!("--max-queue {queue} must be 0 (no limit) or more"));
    }
    // serde_json drops a float outside the finite range to Null, so `--queue-timeout nan` arrives
    // here as Null; Python keeps the nan and refuses it too (`math.isfinite`). The refusal text
    // names it "nan" for both, where Python would say "inf" for an infinity.
    let timeout = args.get("queue_timeout");
    let shown = match timeout.and_then(|v| v.as_f64()) {
        Some(f) => py_repr(&Value::Number(serde_json::Number::from_f64(f).unwrap())),
        None => "nan".to_string(),
    };
    let ok = matches!(timeout.and_then(|v| v.as_f64()), Some(f) if f >= 0.0 && f.is_finite());
    if !ok {
        return Err(format!("--queue-timeout {shown} must be 0 (no limit) or more seconds"));
    }
    Ok(())
}

/// `start_checks.check_start`: every check above over the models of one start, as
/// `model_settings()` gives them.
pub fn check_start(settings: &[Parsed]) -> Result<(), String> {
    for parsed in settings {
        check_settings(&parsed.args, &parsed.file_words, &parsed.cli_words)?;
    }
    let aliases: Vec<String> = settings
        .iter()
        .filter_map(|p| {
            let alias = text_of(&p.args, "alias");
            if alias.is_empty() {
                None
            } else {
                Some(alias)
            }
        })
        .collect();
    for alias in &aliases {
        if aliases.iter().filter(|a| **a == *alias).count() > 1 {
            return Err(format!(
                "--config: {} names two models: give each its own alias",
                py_repr(&Value::String(alias.clone()))
            ));
        }
    }
    // Python's `settings[0]`: model_settings never gives an empty list.
    if let Some(first) = settings.first() {
        check_model_cache(&first.args, settings.len())?;
        check_router_limits(&first.args)?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "../test/test_start_checks.rs"]
mod start_checks_tests;
