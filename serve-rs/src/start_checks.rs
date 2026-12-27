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
mod start_checks_tests {
    use super::*;
    use crate::config::{build_parser, parse_known_args};
    use serde_json::json;

    fn namespace(argv: &[&str]) -> Namespace {
        let words: Vec<String> = argv.iter().map(|s| s.to_string()).collect();
        parse_known_args(&build_parser(), &words).expect("the test command line parses").0
    }

    fn words(values: &[&str]) -> Vec<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    fn parsed(argv: &[&str], file_words: Vec<String>, cli_words: Vec<String>) -> Parsed {
        Parsed { args: namespace(argv), argv: Vec::new(), file_words, cli_words }
    }

    // test_co_resident.py::StartChecks.test_out_of_range_values_stop_the_start
    #[test]
    fn out_of_range_values_stop_the_start() {
        let cases: [(&[&str], &str); 4] = [
            (&["--max-loaded-models", "0"], "--max-loaded-models 0 must be at least 1"),
            (&["--max-queue", "-1"], "--max-queue -1 must be 0 (no limit) or more"),
            (&["--queue-timeout", "-2"], "--queue-timeout -2.0 must be 0 (no limit) or more seconds"),
            (&["--queue-timeout", "nan"], "--queue-timeout nan must be 0 (no limit) or more seconds"),
        ];
        for (argv, want) in cases {
            let err = check_router_limits(&namespace(argv)).unwrap_err();
            assert_eq!(err, want, "{argv:?}");
        }
        // The defaults pass.
        assert!(check_router_limits(&namespace(&[])).is_ok());
    }

    #[test]
    fn check_settings_refusals() {
        // gpu-mode pool needs two cards before the pool check, so name two.
        let args = namespace(&["--mock-engine", "--gpu", "0,1", "--gpu-mode", "pool"]);
        assert_eq!(check_settings(&args, &[], &[]).unwrap_err(), "gpu-mode pool needs the engine, not --mock-engine");

        // A real start needs --model and the engine binary.
        let args = namespace(&[]);
        assert_eq!(
            check_settings(&args, &[], &[]).unwrap_err(),
            "the server needs --model and the engine binary: run it as basalt serve --config FILE (or --mock-engine)"
        );

        // Engine flags need --model.
        let args = namespace(&["--mock-engine"]);
        assert_eq!(check_settings(&args, &words(&["--top-k", "5"]), &[]).unwrap_err(), "engine flags need --model");

        // --gpu-plan is a command-line dry run for one explicit model.
        let args = namespace(&["--mock-engine", "--config", "c.json", "--model", "m.basalt"]);
        assert_eq!(
            check_settings(&args, &words(&["--gpu-plan"]), &[]).unwrap_err(),
            "--config c.json: --gpu-plan is a command-line dry run for one explicit model"
        );

        // A mock engine with a model still needs the binary (the scripted engine reads no file).
        let args = namespace(&["--mock-engine", "--model", "m.basalt"]);
        assert_eq!(check_settings(&args, &[], &[]).unwrap_err(), "--model needs --engine-bin BINARY");

        // A scripted engine with no model starts.
        let args = namespace(&["--mock-engine"]);
        assert!(check_settings(&args, &[], &[]).is_ok());
    }

    #[test]
    fn check_start_names_two_models_on_one_alias() {
        let settings = vec![
            parsed(&["--alias", "A", "--mock-engine"], Vec::new(), Vec::new()),
            parsed(&["--alias", "A", "--mock-engine"], Vec::new(), Vec::new()),
        ];
        assert_eq!(
            check_start(&settings).unwrap_err(),
            "--config: 'A' names two models: give each its own alias"
        );

        let settings = vec![
            parsed(&["--alias", "A", "--mock-engine"], Vec::new(), Vec::new()),
            parsed(&["--alias", "B", "--mock-engine"], Vec::new(), Vec::new()),
        ];
        assert!(check_start(&settings).is_ok());
    }

    #[test]
    fn check_model_cache_cases() {
        let args = namespace(&["--model-cache-mib", "-1"]);
        assert_eq!(check_model_cache(&args, 2).unwrap_err(), "--model-cache-mib -1 must be 0 (off) or more");

        let args = namespace(&["--model-cache-mib", "100"]);
        assert_eq!(
            check_model_cache(&args, 1).unwrap_err(),
            "--model-cache-mib parks a model when the router switches to another: it needs two or more models in --config"
        );

        let args = namespace(&["--model-cache-mib", "100", "--mock-engine"]);
        assert_eq!(check_model_cache(&args, 2).unwrap_err(), "--model-cache-mib needs the engine, not --mock-engine");

        // The suspend check depends on the machine.
        let args = namespace(&["--model-cache-mib", "100"]);
        let outcome = check_model_cache(&args, 2);
        if suspend::available() {
            assert!(outcome.is_ok());
        } else {
            assert_eq!(
                outcome.unwrap_err(),
                "--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine asleep in RAM (idle-sleep uses the same)"
            );
        }
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("basalt-start-checks-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn model_file_problems_names_what_is_missing() {
        let dir = temp_dir("files");
        let missing = dir.join("gone.basalt");
        let folder = dir.join("a-folder");
        std::fs::create_dir(&folder).unwrap();
        let unreadable = dir.join("locked.basalt");
        std::fs::write(&unreadable, b"x").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0)).unwrap();
        }

        let entry = |model: String, alias: Option<&str>, config: Option<&str>, mock: bool| -> Parsed {
            let mut args = namespace(&["--engine-bin", "/bin/true"]);
            args.insert("model".to_string(), json!(model));
            if let Some(alias) = alias {
                args.insert("alias".to_string(), json!(alias));
            }
            if let Some(config) = config {
                args.insert("config".to_string(), json!(config));
            }
            if mock {
                args.insert("mock_engine".to_string(), json!(true));
            }
            Parsed { args, argv: Vec::new(), file_words: Vec::new(), cli_words: Vec::new() }
        };

        // Without a config the entry is named by the command line, alias or not; a config entry
        // names its file in the config.
        let problems = model_file_problems(&[
            entry(missing.display().to_string(), None, None, false),
            entry(folder.display().to_string(), Some("A"), None, false),
        ]);
        assert_eq!(
            problems,
            vec![
                format!("model: file not found: {} (--model)", missing.display()),
                format!("model: {} is a directory, not a model file (--model)", folder.display()),
            ]
        );

        let problems = model_file_problems(&[
            entry(missing.display().to_string(), Some("A"), Some("my.json"), false),
            entry(missing.display().to_string(), None, Some("other.json"), false),
        ]);
        assert_eq!(
            problems,
            vec![
                format!(
                    "model 'A': file not found: {} (the \"model\" key in my.json)",
                    missing.display()
                ),
                format!(
                    "models[1]: file not found: {} (the \"model\" key in other.json)",
                    missing.display()
                ),
            ]
        );

        // Without the engine binary there is nothing to check; a scripted engine of a config
        // file reads no model files.
        let mut no_engine = entry(missing.display().to_string(), None, None, false);
        no_engine.args.insert("engine_bin".to_string(), json!(""));
        assert!(model_file_problems(&[no_engine]).is_empty());
        assert!(model_file_problems(&[entry(missing.display().to_string(), None, Some("c.json"), true)]).is_empty());

        #[cfg(unix)]
        {
            let problems = model_file_problems(&[entry(unreadable.display().to_string(), None, None, false)]);
            assert_eq!(
                problems,
                vec![format!("model: can't read {}: Permission denied (--model)", unreadable.display())]
            );
        }
    }
}