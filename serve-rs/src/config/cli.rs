use super::*;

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
pub(super) fn locate_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The nearest directory above the executable holding both `serve/` and `data/` (an install root, or the repo
/// checkout when run from `serve-rs/target/...`); else the working directory.
#[cfg(not(test))]
pub(super) fn locate_root() -> PathBuf {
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
pub(super) fn toml_to_value(t: &Toml) -> Value {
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
pub(super) fn py_truthy(v: &Value) -> bool {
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
pub(super) fn vision_setting(text: &str) -> Result<String, String> {
    crate::vision::vision_mode(&Value::String(text.to_string()))
}

/// `config.image_url_host`: HOST or HOST:PORT an image URL from another machine may name.
pub(super) fn image_url_host(text: &str) -> Result<String, String> {
    crate::image_source::parse_url_host(text)
        .map(|_| text.trim().to_string())
        .map_err(|e| e.to_string())
}

/// `config.sampling_option`: the model file's check on a sampling launch value.
pub(super) fn apply_sampling(key: &str, text: &str) -> Result<Value, String> {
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
pub(super) fn apply_converter(kind: Option<ConverterKind>, dest: &str, text: &str) -> Result<Value, String> {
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


