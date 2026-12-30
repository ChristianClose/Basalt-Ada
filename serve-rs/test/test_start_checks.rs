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
        std::fs::set_permissions(&unreadable, std::fs::Permissions::from_mode(0o0)).unwrap();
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
