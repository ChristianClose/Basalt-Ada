use super::*;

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
pub(super) fn run_probe(engine_bin: &str, flag: &str) -> Option<std::process::Output> {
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
pub(super) static VERSION_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\Av(\S+)(?: \(([^()\s]+)\))?\z").unwrap());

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
pub(super) static WHERE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?:((?:server|engine|models\[\d+\])(?:\.[^\s:]+)?): |argument (--[\w-]+): )").unwrap()
});

pub(super) fn parse_where(text: &str) -> Problem {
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
pub(super) struct CheckArgs {
    file: String,
    engine_bin: Option<String>,
    json: bool,
}

/// `config_check.main`'s front-door help (what argparse's `--help` prints for this parser).
pub(super) fn check_help_text() -> String {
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
pub(super) fn parse_check_args(argv: &[String]) -> Result<Option<CheckArgs>, String> {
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

