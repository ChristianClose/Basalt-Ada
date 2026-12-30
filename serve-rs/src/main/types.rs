#[allow(unused_imports)]
use super::*;

pub(crate) const DEFAULT_HOST: &str = "127.0.0.1";
/// TCP port used when neither the config nor `--host`/`--port` says otherwise.
pub(crate) const DEFAULT_PORT: u16 = 8080;
/// The engine binary's location relative to the config file when `--engine-bin` is not given.
pub(crate) const ENGINE_BIN_RELPATH: &str = "bin/basalt";
/// The value reported for the serving service in `/health`.
pub(crate) const SERVICE_NAME: &str = "basalt-rs";

/// clap's command line, kept for `--help` — its doc comments are the operator-facing
/// description of the twelve options that predate the flag table — and for
/// `--print-engine-args`, the one launch option data/flags.toml genuinely lacks (Python
/// has no such flag). The values are not read from here: the flag table's namespace is
/// the source of truth (server.py:582-590), and clap's parser stops at the first word it
/// does not know, so `split_rust_only_words` scans the two words out by hand.
#[derive(Parser)]
#[command(name = "basalt-server", about = "Basalt OpenAI-compatible inference server")]
pub(crate) struct Cli {
    /// The basalt engine binary (`basalt --serve`). Defaults to `bin/basalt` beside the config file.
    #[arg(long)]
    pub(crate) engine_bin: Option<String>,

    /// A `basalt_config.json` (JSONC) describing the model(s) to serve.
    #[arg(long)]
    pub(crate) config: Option<String>,

    /// Address to listen on; overrides the config's `server.host`.
    #[arg(long)]
    pub(crate) host: Option<String>,

    /// Port to listen on; overrides the config's `server.port`.
    #[arg(long)]
    pub(crate) port: Option<u16>,

    /// Print each model's engine command line and exit, without starting anything.
    #[arg(long)]
    pub(crate) print_engine_args: bool,

    /// Hold tool calls and JSON response formats to a grammar in the engine (on by default). A
    /// request that sets `strict: true` on its schema or a tool gets one either way.
    #[arg(long)]
    pub(crate) no_grammar: bool,

    /// `on`: a request on any generation API may hold its own `grammar` (GBNF text) or
    /// `grammar_schema` (a JSON schema). `off` (the default): such a request gets a 400. The
    /// grammar of tools and response formats is `--grammar`'s either way.
    #[arg(long, value_name = "on|off", default_value = "off")]
    pub(crate) gbnf_grammar: String,

    /// An API key: once set, every route but the page, its assets and the health checks requires it
    /// (`Authorization: Bearer <key>` or `x-api-key`).
    #[arg(long, value_name = "KEY")]
    pub(crate) api_key: Option<String>,

    /// Read the API key from the first line of this file — the alternative to `--api-key`.
    #[arg(long, value_name = "FILE")]
    pub(crate) api_key_file: Option<String>,

    /// An origin (`https://chat.example.com`) or `*` a page of another site may use the model from.
    /// Repeatable.
    #[arg(long = "cors-origin", value_name = "ORIGIN")]
    pub(crate) cors_origin: Vec<String>,

    /// A host name a page of another site may use the model from. Repeatable.
    #[arg(long = "allowed-host", value_name = "HOST")]
    pub(crate) allowed_host: Vec<String>,

    /// MiB of switched-away models the router parks, least recently used out first (0: off).
    /// Needs two or more models in the config: a model is parked when the router switches to
    /// another. `--model-cache-mib` also ends a parked model once available RAM drops under the
    /// engines' own reserve plus a margin.
    #[arg(long = "model-cache-mib", value_name = "MIB")]
    pub(crate) model_cache_mib: Option<i64>,
}

/// Split the two words the flag table does not know off the command line, so the table
/// parser never sees them. `--print-engine-args` is this server's own convenience — Python
/// has no such flag; the table's `[server]` section is its whole launch surface — and
/// `--help`/`-h` print the options and exit, as they always have. They are scanned for by
/// hand because clap's parser stops at the first word it does not know: with the table's
/// flags on the command line, `--max-queue 5 --print-engine-args` would lose the second
/// word to clap (its `ignore_errors` swallows the error but not the stop). The scan is
/// positional — a word is taken wherever it sits, and the rest ride on untouched.
pub(crate) fn split_rust_only_words(words: &[String]) -> (bool, bool, Vec<String>) {
    let mut print_engine_args = false;
    let mut help = false;
    let mut rest = Vec::with_capacity(words.len());
    for word in words {
        match word.as_str() {
            "--print-engine-args" => print_engine_args = true,
            "--help" | "-h" => help = true,
            _ => rest.push(word.clone()),
        }
    }
    (print_engine_args, help, rest)
}

/// server.py:619-641: the API key's bootstrap over the namespace's `api_key` and
/// `api_key_file`, both of which default to "" (data/flags.toml). An empty `--api-key`
/// would silently disable authentication, so the words are scanned for one before anything
/// else — `argv` is the first model's combined words, Python's `used_argv = settings[0][1]`
/// (server.py:618), the config file's included. The key file is the alternative to
/// `--api-key`, not a second source: giving both is refused. `Err` is the message the start
/// aborts on.
pub(crate) fn api_key_text(argv: &[String], api_key: &str, api_key_file: &str) -> Result<String, String> {
    for (i, word) in argv.iter().enumerate() {
        let empty_value =
            word == "--api-key" && i + 1 < argv.len() && argv[i + 1].trim().is_empty();
        if empty_value || word.trim() == "--api-key=" {
            return Err("--api-key is empty (give a key, or leave it out)".to_string());
        }
    }
    if !api_key_file.is_empty() {
        if !api_key.is_empty() {
            return Err("give --api-key or --api-key-file, not both".to_string());
        }
        return security::api_key_from_file(api_key_file);
    }
    Ok(api_key.to_string())
}

/// The `--port` the namespace holds, as the u16 the socket binds. The table's default is
/// 8080 (data/flags.toml), and the config file's `server.port` reached the namespace
/// through its own words, so this is Python's `a.port` — `check_listener(a.host, a.port,
/// "--port")` at server.py:660 — with the range check clap's `Option<u16>` used to make at
/// parse time. `Err` stops the start.
pub(crate) fn port_of(a: &config::Namespace) -> Result<u16, String> {
    let value = a
        .get("port")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_PORT as i64);
    u16::try_from(value)
        .map_err(|_| format!("--port: port number out of range 0-65535 (got {value})"))
}

/// Python's `Router([], …, max_loaded=a.max_loaded_models, max_queue=a.max_queue,
/// queue_timeout=a.queue_timeout, pool_spread=a.pool_spread)` (server.py:685-686) over the
/// namespace. `check_router_limits` runs first — its half of server.py:605's `check_start` — so
/// the counts are in range. `cache_mib` and `ram_floor_mib` are not constructor arguments there:
/// `set_cache` lands them after the models register (server.py:812-813), which the boot task
/// does. `--max-running` is not the Router's either: it is a per-model entry flag whose readers —
/// the mock engine's batch (server.py:462), the announcer's slots line (:715) and the console's
/// card tooltip (:496-497) — land with their own phases.
pub(crate) fn router_config_of(a: &config::Namespace) -> router::RouterConfig {
    let count = |key: &str, default: i64| {
        a.get(key)
            .and_then(Value::as_i64)
            .unwrap_or(default)
            .max(0) as usize
    };
    router::RouterConfig {
        max_loaded: count("max_loaded_models", 1),
        max_queue: count("max_queue", 0),
        queue_timeout: a
            .get("queue_timeout")
            .and_then(Value::as_f64)
            .unwrap_or(0.0),
        pool_spread: a
            .get("pool_spread")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        ..router::RouterConfig::default()
    }
}

/// Python's server.py:523-524: the margin of available RAM kept free above the engines' own reserve
/// while models are parked, and the reserve assumed when a model's engine sets none.
pub(crate) const RAM_FLOOR_BEAT_MIB: i64 = 1024;
pub(crate) const RAM_RESERVE_DEFAULT_MIB: i64 = 2048;

/// Python's server.py:542-560 `model_cache_plan`: the model cache's budget and RAM floor in MiB.
/// Pure — the budget, each model engine's `--ram-reserve-mib` (`None` when it sets none) and the
/// machine's total RAM go in; `Err` is the message the start aborts on. The floor is the highest
/// reserve of any model plus the margin, so the cache ends a parked model before the engines' own
/// RAM guard acts.
pub(crate) fn model_cache_plan(
    cache_mib: i64,
    reserves: &[Option<i64>],
    total_mib: Option<u64>,
) -> Result<(i64, i64), String> {
    if cache_mib == 0 {
        return Ok((0, 0));
    }
    // `max(RAM_RESERVE_DEFAULT_MIB if r is None else r for r in reserves)`.
    let reserve = reserves
        .iter()
        .map(|r| r.unwrap_or(RAM_RESERVE_DEFAULT_MIB))
        .max()
        .unwrap_or(RAM_RESERVE_DEFAULT_MIB);
    let floor = reserve + RAM_FLOOR_BEAT_MIB;
    if let Some(total) = total_mib {
        if cache_mib > total as i64 - floor {
            return Err(format!(
                "--model-cache-mib {cache_mib} is more than this machine can park: {total} MiB of RAM, \
                 {floor} MiB of it kept free (ram-reserve-mib {reserve})"
            ));
        }
    }
    Ok((cache_mib, floor))
}

/// The `--ram-reserve-mib` an engine's command line sets (`None` when it sets none). Python reads
/// the same flag off each service's spawn arguments at server.py:554.
pub(crate) fn ram_reserve_of(args: &[String]) -> Option<i64> {
    let mut words = args.iter();
    while let Some(word) = words.next() {
        if word != "--ram-reserve-mib" {
            continue;
        }
        if let Some(value) = words.next() {
            return value.parse::<i64>().ok();
        }
        return None;
    }
    None
}

/// The server's grammar options — the counterpart of the `grammar`, `gbnf_grammar` and
/// `grammar_engine` flags `serve/service_core.py` holds.
#[derive(Clone, Copy)]
pub(crate) struct GrammarOptions {
    /// The `grammar` option (on by default; `--no-grammar` turns it off): every tool or JSON request
    /// gets a grammar. A request that sets `strict: true` gets one either way.
    pub(crate) enabled: bool,
    /// `--gbnf-grammar on` (ANDed with the engine's grammar support, as `service_core.py` does): a
    /// request may hold its own GBNF text or schema.
    pub(crate) gbnf: bool,
    /// The engine understands the request's grammar key: server.py:473's
    /// `grammar_engine=bool(a.mock_engine or has_grammar)`, `has_grammar` being the engine-flag
    /// probe's answer (server.py:425: `known is not None and "--grammar" in known`).
    pub(crate) engine: bool,
}

impl Default for GrammarOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            gbnf: false,
            engine: true,
        }
    }
}

/// The configured model's name, which routes a request to its engine and tokenizer. `/health` and
/// the `/v1/models` rows read a model's facts from the router's service, not from here.
#[derive(Clone)]
pub(crate) struct ModelInfo {
    pub(crate) name: String,
}

/// State shared by the HTTP handlers. The engines are held here so their stdin pipes stay open for the
/// server's lifetime; the chat milestone drives requests through them.
pub(crate) struct AppState {
    pub(crate) models: Vec<ModelInfo>,
    /// Each engine, appended as it reaches READY — empty while its model is still starting, which
    /// is why this is shared rather than a plain `Vec` built before the socket opens. The chat
    /// routes read their engine facts off the router's granted replica; this is what the raw
    /// routes' bias check reads, and it tolerates a model whose engine has not arrived.
    pub(crate) engines: Arc<std::sync::Mutex<Vec<engine::Engine>>>,
    /// Each model's tokenizer, index-aligned with `models`/`engines`, so the chat handler can decode the
    /// engine's tokens.
    pub(crate) tokenizers: Vec<Arc<tokenizer::Tokenizer>>,
    /// The server's grammar options.
    pub(crate) grammar: GrammarOptions,
    /// The API key the authorised routes require, once set (empty: every request passes). The
    /// counterpart of `shared.api_key`.
    pub(crate) api_key: String,
    /// The `--cors-origin` origins a page of another site may use the model from. The counterpart of
    /// `shared.cors_origins`.
    pub(crate) cors_origins: Vec<String>,
    /// Every non-IP name this server answers to (the bind address and `--allowed-host`), for the
    /// Origin/Host checks the page routes make. The counterpart of `shared.host_names`.
    pub(crate) host_names: Vec<String>,
    /// The session-id header extras the launch prepends to the built-in lookup order
    /// (`--session-headers`, server.py:644's `shared.session_headers`). Empty: the built-ins
    /// alone, which is what an absent or blank value reads as.
    pub(crate) session_headers: Vec<String>,
    /// The router that owns each model's service — the counterpart of server.py's `router`. The
    /// model routes and the coupled status/props/control routes drive it.
    pub(crate) router: Arc<router::Router>,
    /// The server's log ring — the counterpart of `shared.logs`. GET /api/logs and its stream
    /// answer its window; the server's and the engines' output feeds it.
    pub(crate) logs: Arc<logbuf::LogBuffer>,
    /// The shared UI-state publisher — the counterpart of server.py's `ui_state`. GET
    /// /api/state/stream answers its versioned frames; built on first use from `router`.
    pub(crate) ui_state: std::sync::OnceLock<Arc<ui_state::UIState>>,
    /// The console's config editor over the server's config file — the counterpart of
    /// `shared.config_text` (server.py:684). handler.py's `_config_text` answers 409 "this
    /// server's settings are not known" while it is None; the config routes read and write the
    /// file through it.
    pub(crate) config_text: Option<Arc<config_text::ConfigText>>,
    /// What the server was started with — the --config file as written and the command line as
    /// typed, secrets dropped (server.py:616's `shared.settings_view = settings_view(a.config,
    /// sys.argv[1:])`). handler.py's `_salty` answers 409 while it is None; GET /api/salty/config
    /// reads it through the editor's `view`.
    pub(crate) settings_view: Option<Value>,
    /// `--health-loading 503` — server.py:627's `shared.health_loading_503`: GET /health while a
    /// model loads answers 503 with the load's progress instead of 200, because a proxy in front
    /// takes any 200 as ready (handler.py:517-524).
    pub(crate) health_loading_503: bool,
}

/// The log filter the server installs: `RUST_LOG` when it is set and parseable,
/// otherwise INFO.
///
/// `tracing_subscriber::fmt::init()` builds its filter from
/// `EnvFilter::from_default_env()`, whose default directive is `LevelFilter::ERROR`
/// when `RUST_LOG` is unset — so the server's operational `tracing::info!` messages
/// (engine start, `ready: http://…`) were dropped unless the operator happened to set
/// `RUST_LOG`. Defaulting to INFO makes them visible while still honouring `RUST_LOG`
/// when it is set (review item 5).
pub(crate) fn log_filter_from(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
    // The default: INFO. `fmt::init()`'s built-in default is ERROR only.
    let default = tracing_subscriber::EnvFilter::new("info");
    match rust_log {
        Some(value) => value
            .parse::<tracing_subscriber::EnvFilter>()
            .unwrap_or(default),
        None => default,
    }
}

/// `log_filter_from` reading the real `RUST_LOG`.
pub(crate) fn log_filter() -> tracing_subscriber::EnvFilter {
    log_filter_from(std::env::var("RUST_LOG").ok().as_deref())
}

/// server.py:776-782: where this model's lifetime counters live. Alone, the server keeps them in
/// `<config>.totals.json`; with several models sharing a config, each keeps its own. `None` when no
/// totals file is configured. A model name with nothing to slug raises, as Python's
/// `totals_path_for_model` does.
pub(crate) fn startup_totals_path(
    base: Option<&str>,
    multi: bool,
    model: &str,
) -> Result<Option<String>, String> {
    let Some(base) = base else { return Ok(None); };
    if multi {
        Ok(Some(totals::totals_path_for_model(base, model)?))
    } else {
        Ok(Some(base.to_string()))
    }
}
