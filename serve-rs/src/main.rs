//! Basalt inference server — the Rust rewrite of the Python `serve/` package.
//!
//! Start-up: read `basalt_config.json`, build each model's engine command line, spawn `basalt --serve`, and
//! wait for READY. The HTTP surface (`/health`, `/v1/models`, and for the chat milestone `/v1/chat/completions`)
//! is served by axum. The engine boundary is the line protocol documented in `serve/engine/process.py`.
#![recursion_limit = "1024"] // the openapi document is one large `json!` literal

mod anthropic;
mod config;
mod config_edit;
mod config_json;
mod config_text;
mod chat_template;
mod console;
mod deepseek41;
mod deepseek41_encoding;
mod difflib;
mod dialect;
mod docs_api;
mod doctor;
mod documents;
mod flag_table;
mod engine;
mod engine_batch;
mod engine_console;
mod engine_control;
mod engine_lines;
mod engine_run;
mod engine_slots;
mod engine_solo;
mod engine_stats;
mod ernie55;
mod errors;
mod flags;
mod frontend;
mod gemma4;
mod glm5next;
mod gpu_pool;
mod grammar;
mod handler_body;
mod handler_console;
mod handler_control;
mod handler_pages;
mod handler_raw;
mod handler_routes;
mod hy4flash;
mod image_source;
mod inkling2;
mod lazy;
mod lifeline;
mod live;
mod logbuf;
mod logit_bias;
mod loglevel;
mod logprobs;
mod markup;
mod media_file;
mod mistral5;
mod model_file;
mod monitor;
mod museglimmer;
mod nvml;
mod openai;
mod openapi;
mod output_parser;
mod parallel;
mod parking;
mod pool_load;
mod progress;
mod prometheus;
mod prompt;
mod qwen;
mod qwen4;
mod responses;
mod router;
mod security;
mod service_core;
mod service_finish;
mod service_load;
mod service_prompt;
mod service_raw;
mod service_run;
mod service_sleep;
mod service_status;
mod service_think;
mod service_turn;
mod service_unit;
mod start_checks;
mod startup;
mod structured;
mod suspend;
mod telemetry;
mod text;
mod tokenizer;
mod tool_calls;
mod totals;
mod ui_state;
mod vision;
mod vision_debug;
mod vram;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{CommandFactory, Parser};
use serde_json::{json, Map, Value};

/// Bind address used when neither the config nor `--host`/`--port` says otherwise.
const DEFAULT_HOST: &str = "127.0.0.1";
/// TCP port used when neither the config nor `--host`/`--port` says otherwise.
const DEFAULT_PORT: u16 = 8080;
/// The engine binary's location relative to the config file when `--engine-bin` is not given.
const ENGINE_BIN_RELPATH: &str = "bin/basalt";
/// The value reported for the serving service in `/health`.
const SERVICE_NAME: &str = "basalt-rs";

/// clap's command line, kept for `--help` — its doc comments are the operator-facing
/// description of the twelve options that predate the flag table — and for
/// `--print-engine-args`, the one launch option data/flags.toml genuinely lacks (Python
/// has no such flag). The values are not read from here: the flag table's namespace is
/// the source of truth (server.py:582-590), and clap's parser stops at the first word it
/// does not know, so `split_rust_only_words` scans the two words out by hand.
#[derive(Parser)]
#[command(name = "basalt-server", about = "Basalt OpenAI-compatible inference server")]
struct Cli {
    /// The basalt engine binary (`basalt --serve`). Defaults to `bin/basalt` beside the config file.
    #[arg(long)]
    engine_bin: Option<String>,

    /// A `basalt_config.json` (JSONC) describing the model(s) to serve.
    #[arg(long)]
    config: Option<String>,

    /// Address to listen on; overrides the config's `server.host`.
    #[arg(long)]
    host: Option<String>,

    /// Port to listen on; overrides the config's `server.port`.
    #[arg(long)]
    port: Option<u16>,

    /// Print each model's engine command line and exit, without starting anything.
    #[arg(long)]
    print_engine_args: bool,

    /// Hold tool calls and JSON response formats to a grammar in the engine (on by default). A
    /// request that sets `strict: true` on its schema or a tool gets one either way.
    #[arg(long)]
    no_grammar: bool,

    /// `on`: a request on any generation API may hold its own `grammar` (GBNF text) or
    /// `grammar_schema` (a JSON schema). `off` (the default): such a request gets a 400. The
    /// grammar of tools and response formats is `--grammar`'s either way.
    #[arg(long, value_name = "on|off", default_value = "off")]
    gbnf_grammar: String,

    /// An API key: once set, every route but the page, its assets and the health checks requires it
    /// (`Authorization: Bearer <key>` or `x-api-key`).
    #[arg(long, value_name = "KEY")]
    api_key: Option<String>,

    /// Read the API key from the first line of this file — the alternative to `--api-key`.
    #[arg(long, value_name = "FILE")]
    api_key_file: Option<String>,

    /// An origin (`https://chat.example.com`) or `*` a page of another site may use the model from.
    /// Repeatable.
    #[arg(long = "cors-origin", value_name = "ORIGIN")]
    cors_origin: Vec<String>,

    /// A host name a page of another site may use the model from. Repeatable.
    #[arg(long = "allowed-host", value_name = "HOST")]
    allowed_host: Vec<String>,

    /// MiB of switched-away models the router parks, least recently used out first (0: off).
    /// Needs two or more models in the config: a model is parked when the router switches to
    /// another. `--model-cache-mib` also ends a parked model once available RAM drops under the
    /// engines' own reserve plus a margin.
    #[arg(long = "model-cache-mib", value_name = "MIB")]
    model_cache_mib: Option<i64>,
}

/// Split the two words the flag table does not know off the command line, so the table
/// parser never sees them. `--print-engine-args` is this server's own convenience — Python
/// has no such flag; the table's `[server]` section is its whole launch surface — and
/// `--help`/`-h` print the options and exit, as they always have. They are scanned for by
/// hand because clap's parser stops at the first word it does not know: with the table's
/// flags on the command line, `--max-queue 5 --print-engine-args` would lose the second
/// word to clap (its `ignore_errors` swallows the error but not the stop). The scan is
/// positional — a word is taken wherever it sits, and the rest ride on untouched.
fn split_rust_only_words(words: &[String]) -> (bool, bool, Vec<String>) {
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
fn api_key_text(argv: &[String], api_key: &str, api_key_file: &str) -> Result<String, String> {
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
fn port_of(a: &config::Namespace) -> Result<u16, String> {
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
fn router_config_of(a: &config::Namespace) -> router::RouterConfig {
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
const RAM_FLOOR_BEAT_MIB: i64 = 1024;
const RAM_RESERVE_DEFAULT_MIB: i64 = 2048;

/// Python's server.py:542-560 `model_cache_plan`: the model cache's budget and RAM floor in MiB.
/// Pure — the budget, each model engine's `--ram-reserve-mib` (`None` when it sets none) and the
/// machine's total RAM go in; `Err` is the message the start aborts on. The floor is the highest
/// reserve of any model plus the margin, so the cache ends a parked model before the engines' own
/// RAM guard acts.
fn model_cache_plan(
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
fn ram_reserve_of(args: &[String]) -> Option<i64> {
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
struct GrammarOptions {
    /// The `grammar` option (on by default; `--no-grammar` turns it off): every tool or JSON request
    /// gets a grammar. A request that sets `strict: true` gets one either way.
    enabled: bool,
    /// `--gbnf-grammar on` (ANDed with the engine's grammar support, as `service_core.py` does): a
    /// request may hold its own GBNF text or schema.
    gbnf: bool,
    /// The engine understands the request's grammar key: server.py:473's
    /// `grammar_engine=bool(a.mock_engine or has_grammar)`, `has_grammar` being the engine-flag
    /// probe's answer (server.py:425: `known is not None and "--grammar" in known`).
    engine: bool,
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
struct ModelInfo {
    name: String,
}

/// State shared by the HTTP handlers. The engines are held here so their stdin pipes stay open for the
/// server's lifetime; the chat milestone drives requests through them.
struct AppState {
    models: Vec<ModelInfo>,
    /// Each engine, appended as it reaches READY — empty while its model is still starting, which
    /// is why this is shared rather than a plain `Vec` built before the socket opens. The chat
    /// routes read their engine facts off the router's granted replica; this is what the raw
    /// routes' bias check reads, and it tolerates a model whose engine has not arrived.
    engines: Arc<std::sync::Mutex<Vec<engine::Engine>>>,
    /// Each model's tokenizer, index-aligned with `models`/`engines`, so the chat handler can decode the
    /// engine's tokens.
    tokenizers: Vec<Arc<tokenizer::Tokenizer>>,
    /// The server's grammar options.
    grammar: GrammarOptions,
    /// The API key the authorised routes require, once set (empty: every request passes). The
    /// counterpart of `shared.api_key`.
    api_key: String,
    /// The `--cors-origin` origins a page of another site may use the model from. The counterpart of
    /// `shared.cors_origins`.
    cors_origins: Vec<String>,
    /// Every non-IP name this server answers to (the bind address and `--allowed-host`), for the
    /// Origin/Host checks the page routes make. The counterpart of `shared.host_names`.
    host_names: Vec<String>,
    /// The session-id header extras the launch prepends to the built-in lookup order
    /// (`--session-headers`, server.py:644's `shared.session_headers`). Empty: the built-ins
    /// alone, which is what an absent or blank value reads as.
    session_headers: Vec<String>,
    /// The router that owns each model's service — the counterpart of server.py's `router`. The
    /// model routes and the coupled status/props/control routes drive it.
    router: Arc<router::Router>,
    /// The server's log ring — the counterpart of `shared.logs`. GET /api/logs and its stream
    /// answer its window; the server's and the engines' output feeds it.
    logs: Arc<logbuf::LogBuffer>,
    /// The shared UI-state publisher — the counterpart of server.py's `ui_state`. GET
    /// /api/state/stream answers its versioned frames; built on first use from `router`.
    ui_state: std::sync::OnceLock<Arc<ui_state::UIState>>,
    /// The console's config editor over the server's config file — the counterpart of
    /// `shared.config_text` (server.py:684). handler.py's `_config_text` answers 409 "this
    /// server's settings are not known" while it is None; the config routes read and write the
    /// file through it.
    config_text: Option<Arc<config_text::ConfigText>>,
    /// What the server was started with — the --config file as written and the command line as
    /// typed, secrets dropped (server.py:616's `shared.settings_view = settings_view(a.config,
    /// sys.argv[1:])`). handler.py's `_salty` answers 409 while it is None; GET /api/salty/config
    /// reads it through the editor's `view`.
    settings_view: Option<Value>,
    /// `--health-loading 503` — server.py:627's `shared.health_loading_503`: GET /health while a
    /// model loads answers 503 with the load's progress instead of 200, because a proxy in front
    /// takes any 200 as ready (handler.py:517-524).
    health_loading_503: bool,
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
fn log_filter_from(rust_log: Option<&str>) -> tracing_subscriber::EnvFilter {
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
fn log_filter() -> tracing_subscriber::EnvFilter {
    log_filter_from(std::env::var("RUST_LOG").ok().as_deref())
}

/// server.py:776-782: where this model's lifetime counters live. Alone, the server keeps them in
/// `<config>.totals.json`; with several models sharing a config, each keeps its own. `None` when no
/// totals file is configured. A model name with nothing to slug raises, as Python's
/// `totals_path_for_model` does.
fn startup_totals_path(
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

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt().with_env_filter(log_filter()).init();
    // Review item 7: the flag table is the source of truth for the launch options. Python
    // builds its parser from data/flags.toml (server.py:582) and reads the options every
    // model shares off the first model's namespace — `a = settings[0][0]` (server.py:590):
    // "the options every model shares read the same in each". The table is embedded in the
    // binary (flag_table.rs's include_str), so this needs no source checkout at run time,
    // and the config file's `server` section reaches the namespace through its own words,
    // which keeps command line > config file > the table's defaults.
    let cli_words: Vec<String> = std::env::args().skip(1).collect();
    let (print_engine_args, help, words) = split_rust_only_words(&cli_words);
    if help {
        let _ = Cli::command().print_help();
        return;
    }
    let parser = config::build_parser();
    let settings = match config::model_settings(&parser, &words, None, None) {
        Ok(settings) => settings,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    let a = &settings[0].args;

    let config_path = a
        .get("config")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            eprintln!("[server] error: --config FILE is required");
            std::process::exit(2);
        });
    let config_path = Path::new(config_path);

    let cfg = match config::load(config_path) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };

    let config_dir = config_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    let engine_bin = resolve_engine_bin(
        &a.get("engine_bin").and_then(Value::as_str).map(str::to_string),
        &config_dir,
    );

    // Build every model's engine command line and resolve its vision encoder up front, so a bad
    // config — a malformed engine flag, a missing vision projector or sidecar binary — fails before
    // anything is spawned (Python's check_model and model_config run at config load).
    let mut planned: Vec<(config::ConfiguredModel, Vec<String>, config::VisionPlan)> =
        Vec::with_capacity(cfg.models.len());
    for model in &cfg.models {
        let args = match config::engine_args(model, &cfg.engine) {
            Ok(args) => args,
            Err(e) => {
                eprintln!("[server] error: {}: {e}", model.model_name);
                std::process::exit(2);
            }
        };
        let vision = match config::vision_plan(model, &engine_bin) {
            Ok(plan) => plan,
            Err(e) => {
                eprintln!("[server] error: {}: {e}", model.model_name);
                std::process::exit(2);
            }
        };
        planned.push((model.clone(), args, vision));
    }

    if print_engine_args {
        print_engine_commands(&engine_bin, &planned);
        return;
    }

    // server.py:658-660 binds `a.host`/`a.port`: the namespace already holds the config
    // file's `server.host`/`server.port` (its words) under the command line's, so the
    // `cli.host.or(cfg.server.host)` chain this replaces is the namespace's own merge.
    let host = a
        .get("host")
        .and_then(Value::as_str)
        .unwrap_or(DEFAULT_HOST)
        .to_string();
    let port = match port_of(a) {
        Ok(port) => port,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };

    // server.py:650-657: `--listen-fd` — serve on the listening TCP socket already open on the
    // descriptor (systemd socket activation passes 3) instead of binding `--host`/`--port`. The
    // socket's own address replaces both; a `--host`/`--port` that differs from the table default
    // and from the socket's address is reported as not used. Python probes the same socket
    // (`listen_socket`, handler.py:942-965) and refuses anything that is not a listening TCP
    // socket rather than assuming.
    let listen_fd = a.get("listen_fd").and_then(Value::as_i64);
    let fixed_listener: Option<std::net::TcpListener> = match listen_fd {
        Some(fd) => match listen_socket(fd) {
            Ok(listener) => Some(listener),
            Err(e) => {
                eprintln!("[server] error: {e}");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let (host, port) = match &fixed_listener {
        Some(listener) => {
            let addr = match listener.local_addr() {
                Ok(addr) => addr,
                Err(e) => {
                    eprintln!("[server] error: --listen-fd: could not read the socket's address: {e}");
                    std::process::exit(2);
                }
            };
            let (got_host, got_port) = (addr.ip().to_string(), addr.port());
            let ignored = ignored_listen_flags(&host, port, &got_host, got_port);
            if !ignored.is_empty() {
                println!(
                    "{}",
                    console::tagged(
                        "warning",
                        &format!(
                            "{} not used: --listen-fd {} is on {}:{}",
                            ignored.join(" and "),
                            listen_fd.unwrap_or_default(),
                            security::url_host(&got_host),
                            got_port
                        ),
                    )
                );
            }
            (got_host, got_port)
        }
        None => (host, port),
    };

    // The server's log ring (Python's `shared.logs`): each engine's stderr feeds it as `eng` as the
    // engines start, and the /api/logs route answers its window. One ring, shared with every pump.
    let logs = Arc::new(logbuf::LogBuffer::new());
    logbuf::install_srv_tee(logs.clone()); // the server's own output joins the ring as "srv" (Python's TeeStream)

    // The facts that come off the CONFIG rather than off an engine — each model's name and its
    // tokenizer — are read here, before the socket opens, so the model list, `/v1/models` and the
    // tokenizer routes answer while the engines are still loading. Python's `Registry` slots are
    // built from the config the same way (`server.py:678`), before its `register()` thread runs.
    let mut models = Vec::with_capacity(planned.len());
    let mut tokenizers = Vec::with_capacity(planned.len());
    let mut registry_entries = Vec::with_capacity(planned.len());
    for (model, _args, _vision) in &planned {
        models.push(ModelInfo {
            name: model.model_name.clone(),
        });
        tokenizers.push(Arc::new(load_tokenizer(model)));
        // Python's `Registry.__init__` entries: `(name, model file name, configured max_context)`.
        // No entry states a configured context here, so each slot reports the engine's own.
        registry_entries.push((
            model.model_name.clone(),
            model
                .pack
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
            None::<u64>,
        ));
    }
    // The engines themselves, appended as each one reaches READY. Shared so a request that resolves
    // a model can read its engine's facts the moment they exist; `None` until then, which is the
    // graceful "nothing to check against yet" the bias check already documents.
    let engines: Arc<std::sync::Mutex<Vec<engine::Engine>>> =
        Arc::new(std::sync::Mutex::new(Vec::with_capacity(planned.len())));

    // server.py:776: `totals_path_of(a.totals_file, a.config)` — `<config>.totals.json` beside
    // the config, `--totals-file` over it (an empty or "none"/"off" value reading as not given,
    // as Python's `if given:` does), or None when neither is set. Several models each keep their
    // own file (server.py:777-782), and `totals_owner` is the guard against two names slugging to
    // the same file.
    let totals_base =
        totals::totals_path_of(a.get("totals_file").and_then(Value::as_str), config_path.to_str());
    let multi = planned.len() > 1;
    let mut totals_owner: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    // The router that owns every model's service; the status/props/control routes drive it. It is
    // built EMPTY here and each model is registered as its engine reaches READY (Python's
    // `Router([], …)` at server.py:685 — before its socket opens and before its `register()` thread
    // at :855), so the socket can open while the models are still loading.
    // server.py:685-686 hands the namespace's router flags to the Router, and its :605
    // `check_start` has already refused out-of-range ones: `check_router_limits` is the half of
    // `check_start` that reads these flags (the rest — the per-model settings, the alias
    // collisions — lands with the start-up checks' own phase; the model cache's check already
    // runs in the boot task below).
    if let Err(e) = start_checks::check_router_limits(a) {
        eprintln!("[server] error: {e}");
        std::process::exit(2);
    }
    let router = match router::Router::new(Vec::new(), router_config_of(a)) {
        Ok(router) => router,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    // Python's `Registry` (server.py:678), attached before anything is registered: the slots are
    // known from the config, so `/health` and the starting guard report how far the start has got
    // instead of the server simply not answering.
    let registry = Arc::new(startup::Registry::new(registry_entries));
    router.attach_registry(Arc::clone(&registry));

    // Python's `register()` (server.py:731-831), run as a background task: each engine is started,
    // its service built and registered through `add_service` the moment it reaches READY. The
    // socket opens before this runs, so a client that connects during a slow multi-model boot
    // reaches `/health` — which now reports the start's progress — instead of a refused connection.
    // The three handles the task needs are cloned here because the served state keeps its own.
    let logs_for_boot = logs.clone();
    let engines_for_boot = Arc::clone(&engines);
    let router_for_boot = Arc::clone(&router);
    // Each model's engine command line, for the `--ram-reserve-mib` the model cache's RAM floor
    // reads (Python's `s.engine.spawn` at server.py:554).
    let reserve_args: Vec<Vec<String>> =
        planned.iter().map(|(_, args, _)| args.clone()).collect();
    // The model cache's budget, copied out of the namespace so the boot task owns a plain
    // i64: the table's default is 0 (data/flags.toml), which is what `--model-cache-mib`
    // not given reads as — the same 0 the old `cli.model_cache_mib.unwrap_or(0)` read.
    let model_cache_mib = a
        .get("model_cache_mib")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    // Python's `register()` (server.py:731-831) walks `model_settings`' result — one namespace per
    // model, in the config's order, the same order `planned` was built in — and each model's own
    // namespace carries its `sampling_launch` (server.py:404's second spread, over
    // server.py:766's `m = checked[i][0]`) and its `--more-samplers` switch (server.py:400).
    // Copy the two per-model halves out here so the boot task owns plain data.
    let sampling_launches: Vec<Map<String, Value>> = settings
        .iter()
        .map(|s| {
            s.args
                .get("sampling_launch")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default()
        })
        .collect();
    let more_samplers_flags: Vec<bool> = settings
        .iter()
        .map(|s| s.args.get("more_samplers").and_then(Value::as_str) == Some("on"))
        .collect();
    // Python's `plan_of` (server.py:196-201) reads each model's own `gpu-mode`, `gpu` and engine
    // words: a `gpu-mode pool` model resolves one engine plan per GPU (`pool_plans`,
    // server.py:144-159) and `replica_configs` (server.py:162-189) gives each replica its own
    // CUDA view, engine log and conversation cache. Copy the per-model halves out here so the
    // boot task owns plain data, as the three lists above do.
    let pool_modes: Vec<bool> = settings
        .iter()
        .map(|s| {
            vision::gpu_text(s.args.get("gpu_mode").unwrap_or(&Value::Null)) == "pool"
        })
        .collect();
    let gpu_values: Vec<Value> = settings
        .iter()
        .map(|s| s.args.get("gpu").cloned().unwrap_or(Value::Null))
        .collect();
    // Python's `plan_of` (server.py:196-201) reads each model's own `gpu-mode` and `gpu-share`
    // too: a plain model's engine plan is resolved with them (server.py:253-285), and its
    // devices and smi numbers then ride the vision item and the GPU reads.
    let gpu_mode_values: Vec<Value> = settings
        .iter()
        .map(|s| s.args.get("gpu_mode").cloned().unwrap_or(Value::Null))
        .collect();
    let gpu_share_values: Vec<Value> = settings
        .iter()
        .map(|s| s.args.get("gpu_share").cloned().unwrap_or(Value::Null))
        .collect();
    let plan_words: Vec<Vec<String>> = settings
        .iter()
        .map(|s| {
            let mut words = s.file_words.clone();
            words.extend(s.cli_words.iter().cloned());
            words
        })
        .collect();
    // Python's `a.max_running_cards` (server.py:265-273): a per-card slot list ("max-running":
    // "16,8") is a pool setting; config.rs parses it into this key.
    let max_running_lists: Vec<Value> = settings
        .iter()
        .map(|s| s.args.get("max_running_cards").cloned().unwrap_or(Value::Null))
        .collect();
    // Python's server.py:740: `known = engine_flags_of(engine_bin) if engine_bin else None` — the
    // engine's own flag list (`--list-flags`; no GPU), which the --more-samplers capability
    // warning reads. An `Err` gives up the start as Python's `give_up(str(e))` does.
    let known = match config::engine_flags_of_bin(&engine_bin.to_string_lossy()) {
        Ok(known) => known,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    // Python's server.py:425: `has_grammar = known is not None and "--grammar" in known` — the
    // engine's own flag list decides whether the engine understands the grammar key. server.py:473's
    // `grammar_engine=bool(a.mock_engine or has_grammar)` reads it per model below, and the
    // server-level GrammarOptions reads settings[0]'s.
    let has_grammar = known.as_ref().is_some_and(|flags| flags.contains("--grammar"));
    // Python's server.py:470-486: each model's service flags, read off its own namespace
    // (server.py:766's `m = checked[i][0]`). Copied out here so the boot task owns plain data,
    // as `sampling_launches` and `more_samplers_flags` above do.
    let service_flags: Vec<ModelServiceFlags> = settings
        .iter()
        .map(|s| model_service_flags(&s.args, has_grammar))
        .collect();
    // Python's server.py:405: `a.lazy` — a shared launch option, read off settings[0]'s namespace
    // like every one of them (server.py:590's `a = settings[0][0]`).
    let lazy = a.get("lazy").and_then(Value::as_bool).unwrap_or(false);
    // server.py:786-789 and config.py:410-414: the launch's prices and the set of cost flags the
    // command line names — shared launch options off settings[0]'s namespace (server.py:590) and
    // the raw words as typed, copied out so the boot task owns plain data.
    let pricing = launch_pricing_of(a);
    let pricing_cli = pricing_cli_of(&cli_words);
    // server.py:791: `a.totals_reset` — move the saved counters aside before they load.
    let totals_reset = a.get("totals_reset").and_then(Value::as_bool).unwrap_or(false);
    // server.py:591: `service.DEBUG = a.debug` — the debug switch the request paths read; the
    // start writes it once, before the socket opens.
    service_core::DEBUG.store(
        a.get("debug").and_then(Value::as_bool).unwrap_or(false),
        std::sync::atomic::Ordering::Relaxed,
    );
    // server.py:823-824's `now=bool(a.mock_engine or a.lazy)` and `a.open` — shared launch
    // options off settings[0]'s namespace (server.py:590), copied out for the boot task.
    let open = a.get("open").and_then(Value::as_bool).unwrap_or(false);
    let mock_engine = a.get("mock_engine").and_then(Value::as_bool).unwrap_or(false);
    // server.py:609-616: the image sources every request may name — `--image-url-host` and
    // `--image-dir` (repeatable), `--image-remote-only` — and the refusal Python runs before the
    // socket opens when they name sources but every model's vision is off and there is no mock
    // engine. `shared.image_sources` (server.py:615) rides to every service below.
    let image_url_hosts = string_list_of(a.get("image_url_host"));
    let image_dirs = string_list_of(a.get("image_dir"));
    let image_remote_only = a.get("image_remote_only").and_then(Value::as_bool).unwrap_or(false);
    let all_vision_off = settings
        .iter()
        .all(|s| s.args.get("vision").and_then(Value::as_str).unwrap_or("off") == "off");
    if image_sources_refusal(&image_url_hosts, &image_dirs, mock_engine, all_vision_off) {
        eprintln!(
            "[server] error: --image-url-host and --image-dir need --vision (image input is off)"
        );
        std::process::exit(2);
    }
    let image_sources = match image_source::image_sources_of(
        &image_url_hosts.iter().map(String::as_str).collect::<Vec<_>>(),
        &image_dirs.iter().map(String::as_str).collect::<Vec<_>>(),
        image_remote_only,
    ) {
        Ok(sources) => sources,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    // server.py:677-680: what the image sources allow, printed once before the models start.
    if !image_sources.url_hosts.is_empty() || !image_sources.dirs.is_empty() || image_sources.remote_only
    {
        println!(
            "{}",
            console::tagged(
                "images",
                &format!(
                    "from other machines{}: url-hosts={} dirs={}",
                    if image_sources.remote_only {
                        " and this one"
                    } else {
                        ""
                    },
                    if image_url_hosts.is_empty() {
                        "-".to_string()
                    } else {
                        image_url_hosts.join(",")
                    },
                    if image_sources.dirs.is_empty() {
                        "-".to_string()
                    } else {
                        image_sources.dirs.join(",")
                    },
                ),
            )
        );
    }
    // server.py:419 and :422: `media-cache` and `vision-cache-mib`, each model's own namespace
    // (entry-scoped flags, server.py:766's `m = checked[i][0]`), copied out for the boot task.
    let media_cache_flags: Vec<bool> = settings
        .iter()
        .map(|s| s.args.get("media_cache").and_then(Value::as_bool).unwrap_or(false))
        .collect();
    let vision_cache_mibs: Vec<i64> = settings
        .iter()
        .map(|s| s.args.get("vision_cache_mib").and_then(Value::as_i64).unwrap_or(1024))
        .collect();
    // server.py:754-759 with check_model's items (:293-295): the startup banner's data, computed
    // before the boot task so it owns plain data. Each model's items are the engine words from its
    // config file and the command line (parse_settings' file/cli words), the grammar item shown only
    // when --grammar/--no-grammar was given (server.py:96-100), and the engine's verify window —
    // which needs the engine plan that has no Rust port yet, so `with_spec` is the identity here
    // (server.py:295).
    let banner_debug = a.get("debug").and_then(Value::as_bool).unwrap_or(false);
    let banner_grammar = grammar_entry_of(
        a.get("grammar").and_then(Value::as_bool).unwrap_or(true),
        &cli_words,
        &settings[0].argv,
    );
    let banner_items: Vec<Vec<String>> = settings
        .iter()
        .map(|s| {
            // server.py:294: `… if pack and not a.mock_engine else []` — a mock engine shows no items.
            if mock_engine {
                return Vec::new();
            }
            let items = config::start_items(
                &s.file_words,
                &s.cli_words,
                banner_grammar.clone(),
                banner_debug,
            );
            config::with_spec(&items, None)
        })
        .collect();
    let banner_width = banner_width_of(
        &planned
            .iter()
            .map(|(model, _, _)| model.model_name.clone())
            .collect::<Vec<_>>(),
    );
    // server.py:755-756: the items every model carries, said once under the engine label.
    let banner_shared = shared_items_of(&banner_items);
    // server.py:757: the shared line with the idle sleep when all of several models sleep after the
    // same time. The sleep half (`shared_sleep`) gates the idle-sleep announcer (server.py:799),
    // which is not ported yet.
    let banner_sleeps: Vec<Option<f64>> = settings
        .iter()
        .map(|s| s.args.get("idle_sleep").and_then(Value::as_f64))
        .collect();
    let banner_shared_line = config::shared_line(&banner_shared, &banner_sleeps);
    // server.py:291-292: the top-level settings a model has no flag for, named per model.
    let banner_skipped: Vec<Vec<String>> = settings
        .iter()
        .map(|s| {
            s.args
                .get("skipped")
                .and_then(Value::as_array)
                .map(|flags| {
                    flags
                        .iter()
                        .filter_map(Value::as_str)
                        .map(String::from)
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    // The addresses the `--open` page URL names (server.py:689: `page` reads the post-`--listen-fd`
    // `a.host`/`a.port`), and the image sources, copied out for the boot task.
    let host_for_boot = host.clone();
    let port_for_boot = port;
    let image_sources_for_boot = image_sources.clone();
    let boot = async move {
        let logs = logs_for_boot;
        let engines = engines_for_boot;
        let router = router_for_boot;
        // server.py:757-759: the items every model shares, said once under the engine label before
        // any model starts. The sleep half of the tuple gates the idle-sleep announcer
        // (server.py:799), which is not ported yet.
        if !banner_shared_line.0.is_empty() {
            println!("{}", console::tagged("engine", &banner_shared_line.0));
        }
        for (index, (model, args, vision_plan)) in planned.into_iter().enumerate() {
        // Python's server.py:404 and :429-437, before the engine spawns: the sampling defaults
        // (the model file's block with this model's launch flags over it), the --more-samplers
        // refusal, the capability warning, and the `--more-samplers on` the engine's words gain.
        // Python raises here and `refuse(i, …)` leaves the model out while the others serve; this
        // start exits on a per-model failure the way its vision and totals checks above do.
        let launch = sampling_launches.get(index).cloned().unwrap_or_default();
        let sampling_defaults = sampling_defaults_for(&model, &launch);
        let mut more_samplers = more_samplers_flags.get(index).copied().unwrap_or(false);
        // Python's server.py:470-486: this model's service flags, read off its own namespace
        // (server.py:766's `m = checked[i][0]`), copied out before the boot task above.
        let flags = service_flags.get(index).cloned();
        // Python's server.py:405-406 with drop_sidecar_vision (:326-332): `--lazy` on a
        // single-model start drops a sidecar image encoder (only a sidecar holds VRAM before the
        // first request) and says so, before the banner — the engine's words keep their
        // `--vision-external` exactly as Python's `cfg["args"]` does (model_config added it before
        // the drop). The deferred-load half of `--lazy` is an open design question: `engine::start`
        // conflates the spawn and the READY wait, so this engine still starts loaded.
        let vision_plan = if !mock_engine && lazy_drops_sidecar(lazy, multi, &vision_plan) {
            eprintln!(
                "{}",
                console::tagged(
                    "warning",
                    "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"
                )
            );
            config::VisionPlan::Off
        } else {
            vision_plan
        };
        // Python's server.py:769-770: `configs = replica_configs(cfgs[i])` — a `gpu-mode pool`
        // model resolves one engine plan per GPU (`pool_plans`, server.py:144-159) and each
        // replica gets its own CUDA view, engine log and conversation cache (`replica_configs`,
        // server.py:162-189). Python's `check_settings` already refused pool + mock engine
        // (start_checks.rs), and `plan_of` skips the engine for a mock (server.py:197).
        // Python's check_model (server.py:253-285): the engine's own plan for this model is
        // resolved here. Its `devices` replace the model's raw `gpu` setting for the vision
        // item (server.py:282, :408) and its cards' smi numbers ride the GPU reads
        // (server.py:285, :487-488). A pool takes the FIRST plan's (server.py:262-263); a
        // plain model resolves its own (`plan_of`, server.py:196-201). The mock engine
        // resolves none (server.py:253), so the raw setting stands for it.
        let mut plan_devices: Option<Value> = None;
        let mut plan_smi: Option<Vec<i64>> = None;
        let mut plan_notes: Vec<String> = Vec::new();
        let pool_specs: Vec<gpu_pool::ReplicaSpec> =
            if pool_modes.get(index).copied().unwrap_or(false) && !mock_engine {
                let gpu_value = gpu_values.get(index).cloned().unwrap_or(Value::Null);
                let words = plan_words.get(index).cloned().unwrap_or_default();
                let mut run =
                    vision::real_plan_run as fn(&[String]) -> Result<vision::PlanRun, String>;
                let plans = match gpu_pool::pool_plans(
                    &mut run,
                    &engine_bin.to_string_lossy(),
                    &model.pack.to_string_lossy(),
                    &gpu_value,
                    &words,
                ) {
                    Ok(plans) => plans,
                    Err(e) => {
                        // server.py:256-261: a refused plan names the --kv the model's words
                        // requested, when they asked for one.
                        eprintln!(
                            "[server] error: {}: {e}{}",
                            model.model_name,
                            kv_hint(&words)
                        );
                        std::process::exit(2);
                    }
                };
                // server.py:262-263, :282, :285: the pool's cfg["gpu"] is the FIRST plan's
                // devices, and its smi numbers ride the GPU reads.
                if let Some(first) = plans.first() {
                    plan_devices = first.get("devices").cloned().filter(|v| !v.is_null());
                    plan_smi = plan_smi_of(first);
                }
                // Python's check_model (server.py:265-273): a per-card slot list ("max-running":
                // "16,8") is a pool setting — one count per card, in gpu order, and the count must
                // match the plan's.
                let cards: Option<Vec<i64>> =
                    match max_running_lists.get(index).cloned().unwrap_or(Value::Null) {
                        Value::Array(items) if !items.is_empty() => {
                            let counts: Option<Vec<i64>> =
                                items.iter().map(Value::as_i64).collect();
                            match counts {
                                Some(counts) if counts.len() == plans.len() => Some(counts),
                                _ => {
                                    eprintln!(
                                        "[server] error: {}: max-running names {} counts for {} pool cards: give one per card, in the order of gpu",
                                        model.model_name,
                                        items.len(),
                                        plans.len()
                                    );
                                    std::process::exit(2);
                                }
                            }
                        }
                        _ => None,
                    };
                // Python's check_model (server.py:286-290) adds `--gpu`, `--gpu-mode` and
                // `--gpu-share` to `cfg["args"]` only OUTSIDE a pool, so the pool's base words
                // carry none of them; each replica adds its own `--gpu 0` (server.py:172).
                let base_args = gpu_pool::strip_gpu_flags(&args);
                let base = gpu_pool::ReplicaBase {
                    plans: &plans,
                    args: &base_args,
                    items: banner_items
                        .get(index)
                        .map(Vec::as_slice)
                        .unwrap_or(&[]),
                    log: None,
                    max_running_cards: cards.as_deref(),
                };
                match gpu_pool::replica_configs(&base, &gpu_pool::random_nonce()) {
                    Ok(specs) => specs,
                    Err(e) => {
                        eprintln!("[server] error: {}: {e}", model.model_name);
                        std::process::exit(2);
                    }
                }
            } else {
                // Python's check_model (server.py:265-267): a per-card slot list without
                // gpu-mode pool is a refusal.
                if !mock_engine {
                    if let Value::Array(items) =
                        max_running_lists.get(index).cloned().unwrap_or(Value::Null)
                    {
                        if !items.is_empty() {
                            let joined: Vec<String> = items.iter().map(Value::to_string).collect();
                            eprintln!(
                                "[server] error: {}: max-running {}: one count per card needs gpu-mode pool; other modes take one number",
                                model.model_name,
                                joined.join(",")
                            );
                            std::process::exit(2);
                        }
                    }
                    // Python's `plan_of` (server.py:196-201) resolves this model's engine plan
                    // and check_model (server.py:278-285) reads its devices and smi numbers;
                    // a refused plan stops the start with the --kv hint (server.py:256-261).
                    let gpu_value = gpu_values.get(index).cloned().unwrap_or(Value::Null);
                    let words = plan_words.get(index).cloned().unwrap_or_default();
                    let mode = gpu_mode_values.get(index).cloned().unwrap_or(Value::Null);
                    let share = gpu_share_values.get(index).cloned().unwrap_or(Value::Null);
                    let mut run =
                        vision::real_plan_run as fn(&[String]) -> Result<vision::PlanRun, String>;
                    match vision::model_plan(
                        &mut run,
                        &engine_bin.to_string_lossy(),
                        &model.pack.to_string_lossy(),
                        &gpu_value,
                        &words,
                        &mode,
                        &share,
                    ) {
                        Ok(plan) => {
                            plan_devices = plan.get("devices").cloned().filter(|v| !v.is_null());
                            plan_smi = plan_smi_of(&plan);
                            // server.py:278-281: the plan's notes and warning stage as the
                            // model's start lines, ahead of its skipped-flag lines.
                            plan_notes = plan_note_lines(&plan);
                        }
                        Err(e) => {
                            eprintln!(
                                "[server] error: {}: {e}{}",
                                model.model_name,
                                kv_hint(&words)
                            );
                            std::process::exit(2);
                        }
                    }
                }
                Vec::new()
            };
        // Python's server.py:407-424, before the engine starts: the model's startup line — its
        // items less the shared ones, the sampling defaults and the vision item — then the lines
        // its skipped top-level settings name, then the lazy notice. A mock engine prints none of
        // it (server.py:401 gates the whole block).
        if !mock_engine {
            let shown_base = banner_shown(
                banner_items.get(index).map(Vec::as_slice).unwrap_or(&[]),
                &banner_shared,
            );
            let sampling_items = config::sampling_items(&sampling_defaults);
            // server.py:282 over :408: the vision item reads the engine plan's devices — the
            // engine's own choice — and the model's raw `gpu` setting only when no plan exists.
            let vision_item = vision::vision_item(
                banner_vision_of(&model).as_ref(),
                &vision_gpu_cfg(plan_devices.as_ref(), &json!(model.gpu)),
            );
            // server.py:409-412: a repetition penalty with nothing else filtering it warns first.
            if config::unfiltered_penalty(&sampling_defaults) {
                eprintln!(
                    "{}",
                    console::tagged(
                        "warning",
                        &format!(
                            "{} repetition penalty without a tail filter can degrade sampled text. Try --top-p 0.95 or --top-k 40.",
                            model.model_name
                        )
                    )
                );
            }
            if pool_specs.is_empty() {
                let mut shown = shown_base;
                shown.extend(sampling_items);
                if let Some(item) = vision_item {
                    shown.push(item);
                }
                println!(
                    "{}",
                    config::model_line(&model.model_name, banner_width, &shown)
                );
                // server.py:278-281 stages the plan's notes and warning ahead of the
                // skipped-flag lines (server.py:291-292), and server.py:414 prints them
                // with the model's other lines.
                for line in plan_notes.iter().cloned().chain(banner_start_lines(
                    banner_skipped.get(index).map(Vec::as_slice).unwrap_or(&[]),
                )) {
                    println!("{line}");
                }
                // server.py:423-424: `--lazy` on a single-model start says the model is unloaded.
                if lazy && !multi {
                    println!(
                        "{}",
                        console::tagged("model", "unloaded, the first request loads it")
                    );
                }
            } else {
                // Python's build_model prints one line per replica (server.py:410-415 over
                // replica_configs' `items`/`start_lines`, server.py:187-188): the model's items
                // plus the replica's tag, then the plan's own notes. The skipped-flag lines do
                // not print for a pool — replica_configs replaces `start_lines` with the notes
                // (server.py:187), dropping what check_model staged (server.py:291-292).
                for spec in &pool_specs {
                    // spec.items is the replica's Python `cfg["items"]`: the model's items plus
                    // the replica's tag (server.py:188). The printed line drops the shared items
                    // and adds the sampling defaults and the vision item, as build_model does for
                    // every model (server.py:407-424).
                    let mut shown = banner_shown(&spec.items, &banner_shared);
                    shown.extend(sampling_items.iter().cloned());
                    if let Some(item) = &vision_item {
                        shown.push(item.clone());
                    }
                    println!(
                        "{}",
                        config::model_line(&model.model_name, banner_width, &shown)
                    );
                    for line in &spec.start_lines {
                        println!("{line}");
                    }
                }
            }
        }
        // Python's server.py:426-428: grammar on an engine without --grammar is a warning, not a
        // refusal — requests go without one. `!flags.grammar_engine` is exactly Python's "not
        // a.mock_engine and not has_grammar" (server.py:425, :473): the mock branch sets
        // has_grammar = True, so neither warning fires under it.
        if let Some(flags) = &flags {
            if flags.grammar && !flags.grammar_engine {
                eprintln!(
                    "{}",
                    console::tagged(
                        "warning",
                        "grammar is on but this engine has no --grammar; requests go without one"
                    )
                );
            }
        }
        if !more_samplers {
            if let Some(message) = more_samplers_refusal(&sampling_defaults) {
                eprintln!("[server] error: {}: {message}", model.model_name);
                std::process::exit(2);
            }
        } else if more_samplers_unsupported(&known) {
            eprintln!(
                "{}",
                console::tagged(
                    "warning",
                    "--more-samplers is on but this engine has no --more-samplers; a request that sets one is refused"
                )
            );
            more_samplers = false;
        }
        let mut args = args; // moved into the engine jobs below; the pool's replicas carry their own words
        // Python's server.py:438-441: `--gbnf-grammar on` on an engine without --grammar is a
        // warning too — a grammar request gets a 400. The same `!grammar_engine` reading as the
        // grammar warning above.
        if let Some(flags) = &flags {
            if flags.gbnf_grammar && !flags.grammar_engine {
                eprintln!(
                    "{}",
                    console::tagged(
                        "warning",
                        "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"
                    )
                );
            }
        }
        // Python's server.py:770: `replicas = [build_model(m, cfg, logs, ...) for cfg in configs]`
        // — one engine per replica; a plain model is one replica (its words as configured). Each
        // replica's words carry `--gpu 0` and its own CUDA view (server.py:171-172 via
        // child_env, vision.py:919-927), and its engine log and conversation cache are per card.
        let mut jobs: Vec<(
            Vec<String>,
            Option<PathBuf>,
            Option<std::collections::BTreeMap<String, String>>,
            Option<(Value, Vec<i64>)>,
        )> = Vec::new();
        if pool_specs.is_empty() {
            if more_samplers {
                // server.py:436-437: the engine's own switch, appended to its words.
                args.push("--more-samplers".to_string());
                args.push("on".to_string());
            }
            jobs.push((args, None, None, None));
        } else {
            for spec in &pool_specs {
                let mut job_args = spec.args.clone();
                if more_samplers {
                    job_args.push("--more-samplers".to_string());
                    job_args.push("on".to_string());
                }
                // Python's child_env (vision.py:919-927): the replica sees only its own card and
                // carries the pool's RAM-table share token. The child inherits the server's
                // environment; these are the overrides on top of it.
                let env = vision::child_env(
                    &json!({ "gpu": spec.devices, "ram_table_share": spec.share.clone() }),
                    &std::collections::BTreeMap::new(),
                );
                jobs.push((
                    job_args,
                    spec.log.clone(),
                    Some(env),
                    Some((spec.devices.clone(), spec.gpu_smi.clone())),
                ));
            }
        }
        // Python's build_model loads the model's tokenizer per replica (server.py:447-455); the
        // replicas share one pack, so it loads once here and clones into each service.
        let tokenizer = load_tokenizer(&model);
        // server.py:489 — a numbered sidecar's card, which the pool's placement reads; every
        // replica of one model carries the same one.
        let vision_card = config::vision_card_of(&model).map(|card| card as i64);
        let mut started: Vec<(engine::Engine, service_core::ServiceCore<tokenizer::Tokenizer>)> =
            Vec::new();
        tracing::info!("starting engine for {} …", model.model_name);
        for (job_index, (job_args, job_log, job_env, job_gpu)) in jobs.into_iter().enumerate() {
        match engine::start(
            &engine_bin,
            &job_args,
            Some(&config_dir),
            job_log.as_deref(),
            logs.clone(),
            job_env.as_ref(),
        )
        .await
        {
            Ok(eng) => {
                tracing::info!(
                    "{} ready: context {} (can_stop {})",
                    model.model_name,
                    eng.max_context(),
                    eng.can_stop()
                );
                // The chat handler decodes the engine's tokens with the tokenizer stored in the
                // model pack; it loads once above and clones into each replica's service.
                let tokenizer = tokenizer.clone();
                // The service the router drives for this model: the engine and the tokenizer as its
                // seams, the model's dialect from its pack, and the sampling defaults computed above
                // the engine's start (server.py:404).
                let dialect = load_dialect(&model);
                // server.py:474's second link: the dialect's own video budget, read before the
                // dialect moves into the service.
                let dialect_video = dialect.video_max_tokens() as i64;
                // Python's server.py:464-470: the model's chat template — the pack's exported one,
                // else the bundled one — which the service renders chat prompts through.
                let template = load_chat_template(&model, dialect.uses_template_source());
                // The model's encoder (server.py's Vision construction): the engine's own for
                // --vision dynamic, a started basalt-vision sidecar for cpu or a GPU number, none
                // when vision is off. server.py:419's `a.media_cache` — this model's own
                // namespace's switch (entry-scoped, server.py:766's `m = checked[i][0]`), copied
                // out before the boot task.
                let media_cache = media_cache_flags.get(index).copied().unwrap_or(false);
                // Python's server.py:416-422: the model's encoder — the drop above already decided
                // whether a sidecar stays (`--lazy` on a single-model start).
                let mut vision = match build_vision(vision_plan.clone(), &eng, media_cache) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("[server] error: {}: {e}", model.model_name);
                        std::process::exit(2);
                    }
                };
                // server.py:422: `vision.cache_limit = a.vision_cache_mib << 20` — this model's
                // own namespace's budget, copied out before the boot task.
                if let Some(v) = &mut vision {
                    v.cache_limit = vision_cache_limit(vision_cache_mibs.get(index).copied().unwrap_or(1024));
                }
                let core = service_core::ServiceCore::new(
                    Arc::new(eng.clone()),
                    tokenizer.clone(),
                    dialect,
                    &model.model_name,
                    Some(sampling_defaults.clone()),
                )
                // Python's server.py:471-473: `Service(..., Lazy(lambda:
                // dialect.template(template)))` — the service renders the model's chat template.
                .with_template(template, EFFORT_END);
                let mut core = match vision {
                    Some(v) => core.with_vision(Arc::new(std::sync::Mutex::new(v))),
                    None => core,
                };
                // server.py:615: `shared.image_sources = image_sources` — every service reads the
                // launch's image sources; a start that names none carries the empty default.
                core.image_sources = image_sources_for_boot.clone();
                // server.py:475: `Service(..., more_samplers=more_samplers, ...)` — the service's
                // switch for the request-side gate that refuses tfs/xtc/dynatemp/smoothing when it
                // is off; the gate itself is a handler port and lands with the request-side items.
                core.more_samplers = more_samplers;
                // server.py:470-486: the per-model service flags onto the service; the video
                // budget is the resolved fallback chain (server.py:474), not the raw launch value.
                if let Some(flags) = &flags {
                    apply_model_service_flags(
                        &mut core,
                        flags,
                        video_max_tokens_of(flags.video_max_tokens, dialect_video),
                    );
                }
                // Python's server.py:452-455 with `gpus_in_play` (vision.py): a replica's own
                // cards — its engine plan's devices and smi — decide the GPU its VRAM checks and
                // the pool's placement read. A plain model reads its own plan's smi numbers when
                // a plan exists (server.py:285, :487-488), else the model's `gpu` setting; with
                // neither it keeps the default 0.
                if let Some((devices, gpu_smi)) = job_gpu {
                    let cards_cfg = json!({ "gpu": devices, "gpu_smi": gpu_smi });
                    core.gpu_index =
                        vision::gpus_in_play(&cards_cfg).first().copied().unwrap_or(0) as i64;
                } else {
                    let cards_cfg = json!({
                        "gpu": plan_devices.clone().unwrap_or_else(|| json!(model.gpu)),
                        "gpu_smi": plan_smi.clone(),
                    });
                    core.gpu_index =
                        vision::gpus_in_play(&cards_cfg).first().copied().unwrap_or(0) as i64;
                }
                // server.py:786-789: the launch's prices, off settings[0]'s namespace — set
                // before the saved counters load, so a price the command line names is not
                // restored over the file's. Python sets them on `s` alone (server.py:786-789);
                // until the accounting port lands, a replica records on itself, so every replica
                // carries the prices.
                apply_launch_pricing(&mut core, &pricing);
                // server.py:776-782 (review item 10): this model's totals file, and the saved
                // lifetime counters + pricing read back at startup. `pricing_cli` names the cost
                // flags the command line gives (config.py:410-414); those win over the file's.
                // Python's server.py:786-796 sets them on `s` — the pool's FIRST replica; a
                // replica shares the primary's accounting, so the saved counters are the
                // primary's alone (the accounting indirection is deferred; see
                // `ServiceCore::share_model_state`).
                if job_index == 0 {
                let totals_path =
                    match startup_totals_path(totals_base.as_deref(), multi, &model.model_name) {
                        Ok(path) => path,
                        Err(e) => {
                            eprintln!("[server] error: {}: {e}", model.model_name);
                            std::process::exit(2);
                        }
                    };
                if let Some(path) = totals_path.as_deref() {
                    if let Some(owner) =
                        totals_owner.insert(path.to_string(), model.model_name.clone())
                    {
                        eprintln!(
                            "[server] error: model '{}': models '{}' and '{}' would share the totals file {}; rename one of them",
                            model.model_name, owner, model.model_name, path
                        );
                        std::process::exit(2);
                    }
                }
                if let Some(path) = &totals_path {
                    // server.py:791-794: `--totals-reset` moves the saved counters aside first,
                    // naming the file they moved to.
                    if totals_reset {
                        match totals::totals_reset_file(Path::new(path)) {
                            Ok(Some(prev)) => println!(
                                "{}",
                                console::tagged(
                                    "totals",
                                    &format!(
                                        "reset {}, previous saved to {}",
                                        model.model_name,
                                        prev.display()
                                    )
                                )
                            ),
                            Ok(None) => {}
                            Err(e) => {
                                eprintln!(
                                    "[server] error: {}: could not move the totals file aside: {e}",
                                    model.model_name
                                );
                                std::process::exit(2);
                            }
                        }
                    }
                    core.totals_path = Some(PathBuf::from(path));
                    // server.py:796: `s.load_totals(pricing_cli)`.
                    core.load_totals(Some(&pricing_cli));
                }
                }
                // server.py:823-824 with open_when_ready (:103-120): `--open` opens the page
                // after the first model's weights land — once, chained over whatever on_loaded
                // already is. A mock or lazy start has no load under way and opens at once
                // (below, after the registry finishes).
                if open && index == 0 && job_index == 0 && !(mock_engine || lazy) {
                    let url =
                        format!("http://{}:{}/", security::url_host(&host_for_boot), port_for_boot);
                    let previous = core.on_loaded.clone();
                    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
                    let done_once = done.clone();
                    core.on_loaded = Some(Arc::new(move || {
                        if let Some(previous) = &previous {
                            previous();
                        }
                        if !done_once.swap(true, std::sync::atomic::Ordering::SeqCst) {
                            open_page(&url);
                        }
                    }));
                }
                // The replica's engine and service; the sharing, the registration and the engine
                // list happen once every replica of the model has started (below the loop).
                started.push((eng, core));
            }
            Err(e) => {
                eprintln!("[server] error: {}: {e}", model.model_name);
                // The engine's stderr fed the log ring as `eng` lines. On a start that never
                // reached READY that ring is the only record of why the engine died, and it dies
                // with this process — so print the recent lines before exiting. Yielding to the
                // runtime for a moment lets the stderr pump flush the dying engine's last lines
                // into the ring first.
                tokio::time::sleep(std::time::Duration::from_millis(300)).await;
                let (recent, _) = logs.since(0, 80);
                eprintln!(
                    "[server] --- engine/server output before exit (last {} lines) ---",
                    recent.len()
                );
                for line in &recent {
                    eprintln!("[server] {}| {}", line.src, line.msg);
                }
                std::process::exit(2);
            }
        }
        }
        // Python's server.py:774-775: `for replica in replicas[1:]: replica.share_model_state(s)`
        // — every replica records the pool's GPUs and takes the primary's status lock.
        if let Some(((_, primary_core), rest)) = started.split_first_mut() {
            for (_, replica_core) in rest {
                replica_core.share_model_state(primary_core);
            }
        }
        // Python's server.py:771-772 and 801: `s = replicas[0]`, `pool = replicas if
        // len(replicas) > 1 else []`, `router.add_service(s, i, pool)` — the pool rides
        // `add_service`'s replicas argument (router.rs:1560-1575), the production seam into the
        // router's `pools`. A plain model is its own single-replica model: `Vec::new()`.
        let mut units: Vec<Arc<dyn router::RouterUnit>> = Vec::with_capacity(started.len());
        // Python's server.py:799, run per replica ahead of `add_service`: `announce=not
        // shared_sleep` — a sleep several models share is announced once on the engine's own line
        // (server.py:757) rather than once per model — and `name=s.model if multi`, where `multi`
        // is Python's `len(settings) > 1` (server.py:591): one model needs no name to tell apart.
        for (eng, core) in started {
            let unit = Arc::new(service_unit::ServiceUnit::new(core, vision_card));
            unit.start_idle_sleep(
                !banner_shared_line.1,
                if multi {
                    Some(model.model_name.as_str())
                } else {
                    None
                },
            );
            // Python's router keeps every replica's engine (`add_service` extends its engines,
            // router.rs:1575); this list feeds the console's engine views.
            engines
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push(eng);
            units.push(unit);
        }
        let primary = units.remove(0);
        let pool = if units.len() > 1 { units } else { Vec::new() };
        router.add_service(primary, index, pool);
        }
        registry.finish();
        // Python's server.py:812-813: the model cache, once every model is registered — a model is
        // parked when the router switches to another, so it needs two or more. `set_cache` is what
        // makes `has_cache()` true, and the park guard below only runs with one.
        let cache_mib = model_cache_mib;
        if cache_mib != 0 && router.services().len() > 1 {
            let mut cache_args: config::Namespace = Map::new();
            cache_args.insert("model_cache_mib".to_string(), json!(cache_mib));
            let reserves: Vec<Option<i64>> = reserve_args.iter().map(|a| ram_reserve_of(a)).collect();
            let (cache, floor) = match start_checks::check_model_cache(&cache_args, router.services().len())
                .and_then(|()| model_cache_plan(cache_mib, &reserves, service_sleep::meminfo_mib("MemTotal")))
            {
                Ok(plan) => plan,
                Err(e) => {
                    eprintln!("[server] error: {e}");
                    std::process::exit(2);
                }
            };
            if let Err(e) = router.set_cache(cache, floor) {
                eprintln!("[server] error: {e}");
                std::process::exit(2);
            }
            println!(
                "[server] parking: up to {cache} MiB of switched-away models, least recently used out \
                 first; ends one when RAM available drops under {floor} MiB"
            );
        }
        // server.py:816-818, after the registration loop: one hardware sampler over the cards of
        // every model — it reads the cards off the registered services, so it cannot start before
        // the first one is registered — and then the park guard when a model cache exists.
        router.start_telemetry();
        if router.has_cache() {
            router.start_guard();
        }
        // server.py:823-824: a mock or lazy start has no load under way, so `--open` opens the
        // page at once — open_when_ready's `now` (server.py:108-110).
        if open && (mock_engine || lazy) {
            open_page(&format!(
                "http://{}:{}/",
                security::url_host(&host_for_boot),
                port_for_boot
            ));
        }
    };

    // Python reads this flag as `a.gbnf_grammar == "on"` (server.py:400). The parser has
    // already checked the choice — data/flags.toml gives gbnf-grammar `choices = ["on",
    // "off"]` — so anything that is not "on", the unset Null included, is off, as the
    // table's default reads and the old `default_value = "off"` made it.
    let gbnf = a.get("gbnf_grammar").and_then(Value::as_str) == Some("on");
    // server.py:473: `grammar_engine=bool(a.mock_engine or has_grammar)` — `has_grammar` is the
    // engine-flag probe's answer (server.py:425, computed above); a mock engine's own flags stand
    // in for a real engine's. The namespace read here is settings[0]'s, as every shared launch
    // option is (server.py:590's `a = settings[0][0]`).
    let grammar_engine =
        a.get("mock_engine").and_then(Value::as_bool).unwrap_or(false) || has_grammar;

    // The API key, the CORS origins and the allowed hosts — server.py's bootstrap
    // (server.py:619-641). The empty-key refusal, the key file as the alternative to
    // `--api-key` and the both-given refusal run over the namespace's values and the words
    // they came from, as Python's `used_argv = settings[0][1]` (server.py:618) does.
    let key_text = match api_key_text(
        &settings[0].argv,
        a.get("api_key").and_then(Value::as_str).unwrap_or(""),
        a.get("api_key_file").and_then(Value::as_str).unwrap_or(""),
    ) {
        Ok(key) => key,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    let api_key = match security::api_key_of(Some(&Value::String(key_text))) {
        Ok(key) => key,
        Err(e) => {
            eprintln!("[server] error: {e}: give a key, or leave --api-key out");
            std::process::exit(2);
        }
    };
    // server.py:624-626 and :652: a body cap under 1 MiB is refused before the socket opens, and
    // `shared.max_payload = a.max_payload_mib << 20` is the stack's body limit — threaded through
    // `build_router_limited` below. The table's default is 256 (data/flags.toml).
    let max_payload = match max_payload_bytes(
        a.get("max_payload_mib")
            .and_then(Value::as_i64)
            .unwrap_or((MAX_PAYLOAD_BYTES >> 20) as i64),
    ) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("[server] error: {e}");
            std::process::exit(2);
        }
    };
    // `--cors-origin` and `--allowed-host`, parsed the way server.py parses them (its
    // `origins_of(a.cors_origin, …)` and `allowed_hosts_of(a.allowed_host)` at
    // server.py:644-646): the namespace's list is the config file's values with the command
    // line's over them — parse_settings' append merge — where the old clap fields carried
    // the command line's alone. A parse error is printed once (server.py strips the prefix
    // its `fail` would add back).
    let cors_origins = {
        let origins = a
            .get("cors_origin")
            .cloned()
            .unwrap_or(Value::Array(Vec::new()));
        match security::origins_of(Some(&origins), "--cors-origin", true) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("[server] error: {}", e.strip_prefix("[server] error: ").unwrap_or(&e));
                std::process::exit(2);
            }
        }
    };
    let allowed_hosts = {
        let hosts = a
            .get("allowed_host")
            .cloned()
            .unwrap_or(Value::Array(Vec::new()));
        match security::allowed_hosts_of(Some(&hosts)) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("[server] error: {}", e.strip_prefix("[server] error: ").unwrap_or(&e));
                std::process::exit(2);
            }
        }
    };
    // Every name this server answers to (handler.py's `serve`); the trusted origins stay empty — no
    // flag sets them, so Python's `shared.trusted_origins` is always [] too.
    let host_names: Vec<String> = security::host_names_for(&host, &allowed_hosts, &[]).into_iter().collect();

    // server.py's `shared.config_text = ConfigText(shared.config_editor)` (server.py:684): the
    // console's config editor over the server's config file. The CLI arguments the editor reads
    // are Python's `sys.argv[1:]` — `cli_words`, the command line as typed, before the two
    // words the table does not know were split off it; the served-names and cards seams stay
    // the editor's own defaults here, as they do for a server started without them.
    let config_text = Arc::new(config_text::ConfigText::new(config_edit::ConfigEditor::new(
        a.get("config").and_then(Value::as_str),
        cli_words.clone(),
        a.get("engine_bin").and_then(Value::as_str),
    )));
    // server.py's `shared.settings_view = settings_view(a.config, sys.argv[1:])` (server.py:616):
    // what the server was started with, for GET /api/salty/config. Python lets a failing read
    // crash the start; here the route answers its 409 while the view is None.
    let settings_view = config::settings_view(a.get("config").and_then(Value::as_str), &cli_words).ok();

    let state = Arc::new(AppState {
        logs: logs.clone(),
        ui_state: std::sync::OnceLock::new(),
        models,
        engines,
        tokenizers,
        router,
        grammar: GrammarOptions {
            // Python's server.py:426 reads `a.grammar` — data/flags.toml's on-off flag, on
            // by default, `--no-grammar` turning it off.
            enabled: a.get("grammar").and_then(Value::as_bool).unwrap_or(true),
            gbnf: gbnf && grammar_engine,
            engine: grammar_engine,
        },
        api_key,
        cors_origins,
        host_names,
        // server.py:644: `shared.session_headers` — the launch's `--session-headers` extras.
        session_headers: session_headers_of(a.get("session_headers")),
        config_text: Some(config_text),
        settings_view,
        // server.py:627: `shared.health_loading_503 = a.health_loading == "503"`. The parser has
        // already checked the choice — data/flags.toml gives health-loading `choices = ["200",
        // "503"]` — so anything that is not "503", the unset Null included, is the 200 default.
        health_loading_503: a.get("health_loading").and_then(Value::as_str) == Some("503"),
    });
    let app = build_router_limited(state, max_payload);

    let addr = format!("{host}:{port}");
    // server.py:650-651 with `_server` (handler.py:968-975): an inherited `--listen-fd` socket is
    // served as-is; anything else binds `--host`/`--port` and fails fast when the port is taken.
    let listener = match fixed_listener {
        Some(listener) => match tokio::net::TcpListener::from_std(listener) {
            Ok(listener) => listener,
            Err(e) => {
                eprintln!("[server] error: could not adopt the --listen-fd socket: {e}");
                std::process::exit(2);
            }
        },
        None => match tokio::net::TcpListener::bind(&addr).await {
            Ok(listener) => listener,
            Err(e) => {
                eprintln!("[server] error: could not bind {addr}: {e}");
                std::process::exit(2);
            }
        },
    };
    tracing::info!("ready: http://{addr}/v1");

    // The engines start now that the socket is open (review items 2 and 3): Python binds at
    // server.py:687 and only then starts its `register()` thread (:855), so a client that reaches
    // the server during a slow boot gets `/health` and the start's progress rather than a refused
    // connection.
    tokio::spawn(boot);

    // The peer address rides with every request: the console's config editor reads it as
    // handler.py reads `self.client_address` (its `on_this_machine`/`may_save` calls).
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await
    .expect("server error");
}

/// The default most a request body may hold, in bytes — Python's `shared.max_payload`
/// (startup.py:30's `256 << 20`). A body larger than this is a 413 before a handler reads it
/// further: the HTTP stack's body limit, as handler_body.rs's module note documents production
/// handlers riding. Production reads the launch's `--max-payload-mib` (data/flags.toml's default
/// 256) through `max_payload_bytes` into `build_router_limited`; this constant is the table's
/// default and what the tests' plain `build_router` rides.
const MAX_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;

/// The server's route table at the default body cap. Test-only: production reads the launch's
/// `--max-payload-mib` through `max_payload_bytes` into `build_router_limited`.
#[cfg(test)]
fn build_router(state: Arc<AppState>) -> Router {
    build_router_limited(state, MAX_PAYLOAD_BYTES)
}

/// [`build_router`] with the stack's body cap set explicitly: Python's `shared.max_payload`
/// (server.py:652's `a.max_payload_mib << 20`), which the launch's `--max-payload-mib` sets and
/// `max_payload_bytes` refuses under 1 MiB.
///
/// The server's route table. A request no route — or no method on a route — claimed is answered by
/// [`unrouted_fallback`], which mirrors handler.py's `do_GET`/`do_POST` tails (405/501/404). Each
/// route carries it as its method fallback so a wrong method on a known path gets the same JSON
/// refusal a client would see for an unknown path, rather than axum's bare 405.
fn build_router_limited(state: Arc<AppState>, max_payload: usize) -> Router {
    let routed = Router::new()
        .route("/health", get(health).fallback(unrouted_fallback))
        // handler.py:506's alias: `/api/health` is the same health check under the API's name.
        .route("/api/health", get(health).fallback(unrouted_fallback))
        .route("/v1/models", get(list_models).fallback(unrouted_fallback))
        .route("/models", get(list_models).fallback(unrouted_fallback))
        // OpenAI's model retrieve (handler.py's `_one_model`): the row the list has for this id,
        // else OpenAI's 404. The name is re-derived from the raw path in the handler, as the
        // asset routes re-derive theirs.
        .route("/v1/models/{*name}", get(one_model).fallback(unrouted_fallback))
        .route("/models/{*name}", get(one_model).fallback(unrouted_fallback))
        // The API's own document and the two documentation pages handler.py's `do_GET` answers
        // publicly, plus the version stub that lets a client believe it is talking to KoboldCpp.
        .route("/openapi.json", get(openapi_json).fallback(unrouted_fallback))
        .route("/docs", get(docs_html).fallback(unrouted_fallback))
        .route("/redoc", get(redoc_html).fallback(unrouted_fallback))
        .route("/api/extra/version", get(extra_version).fallback(unrouted_fallback))
        // The console: its shell at "/" and "/api-monitor", and its static files under /fonts/ and
        // /web/. handler.py answers all of these publicly.
        .route("/", get(console_index).fallback(unrouted_fallback))
        .route("/api-monitor", get(console_index).fallback(unrouted_fallback))
        .route("/fonts/{*name}", get(font_asset).fallback(unrouted_fallback))
        .route("/web/{*name}", get(web_asset).fallback(unrouted_fallback))
        // The request monitor: its records over every model, and the clear that forgets the
        // finished ones. handler.py answers the read authorised like the other /api/ routes and
        // gates the clear as an own-page control route with the control-body cap.
        .route("/api/monitor", get(handler_console::monitor_data).fallback(unrouted_fallback))
        .route(
            "/api/monitor/clear",
            post(handler_console::monitor_clear).fallback(unrouted_fallback),
        )
        // The costing controls: set the shown model's prices and move its totals aside. handler.py
        // gates both as own-page routes read through the plain body cap.
        .route("/api/pricing", post(handler_console::pricing).fallback(unrouted_fallback))
        .route(
            "/api/totals-reset",
            post(handler_console::totals_reset).fallback(unrouted_fallback),
        )
        // The console's config editor: read/check/merge/save, all POSTs of the server's own page
        // (handler.py:640-641 dispatches every /api/config/<what> to `_config_text`, and anything
        // the dispatch names under that prefix that is not read/check/merge falls through to the
        // save there too).
        .route(
            "/api/config/read",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/check",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/merge",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        .route(
            "/api/config/save",
            post(handler_console::config_editor).fallback(unrouted_fallback),
        )
        // The console chat's config tool: GET gives what the server was started with (handler.py's
        // `_salty`, 164-180 — authorised like the other /api/ routes, not own-page gated), and the
        // two POSTs propose and save a change to the config file (handler.py:638-639 dispatching
        // to `_salty_change`, handler_pages.py:182-217).
        .route(
            "/api/salty/config",
            get(handler_console::salty_config).fallback(unrouted_fallback),
        )
        .route(
            "/api/salty/propose",
            post(handler_console::salty_change).fallback(unrouted_fallback),
        )
        .route(
            "/api/salty/save",
            post(handler_console::salty_change).fallback(unrouted_fallback),
        )
        // The console chat's read-only docs tools: a BM25 search and a page/section read over the
        // docs/ tree. handler.py's `_salty` answers them, authorised like the other /api/ routes —
        // the gate does that check, as these paths are not public.
        .route("/api/docs/search", get(docs_search).fallback(unrouted_fallback))
        .route("/api/docs/read", get(docs_read).fallback(unrouted_fallback))
        .route("/api/logs", get(api_logs).fallback(unrouted_fallback))
        .route("/api/logs/stream", get(api_logs_stream).fallback(unrouted_fallback))
        .route("/api/state/stream", get(api_state_stream).fallback(unrouted_fallback))
        // The status surface handler.py's `do_GET` answers: the shown model's status and slot
        // rows, the Prometheus/JSON metrics scrape, the `/props` server properties, and the
        // `/v1/status` fold. The gate checks their API key like the other non-public paths, as
        // `_authorized` does in Python.
        .route("/status", get(status_page).fallback(unrouted_fallback))
        .route("/metrics", get(metrics_page).fallback(unrouted_fallback))
        .route("/slots", get(slots_page).fallback(unrouted_fallback))
        .route("/props", get(props_page).fallback(unrouted_fallback))
        .route("/v1/status", get(v1_status_page).fallback(unrouted_fallback))
        // The control surface handler.py's `do_POST` answers: the load/unload, sleep/wake and
        // pause controls, the named-model `/v1/load` family, the VRAM reserve, and the engine's
        // trim/trace/cache commands. The gate checks their API key like the other non-public
        // paths, as `_authorized` does in Python; the handlers enforce the own-page/JSON and
        // control-body gates handler.py's dispatch applies before reading any body.
        .route("/load", post(handler_control::load).fallback(unrouted_fallback))
        .route("/unload", post(handler_control::unload).fallback(unrouted_fallback))
        .route("/sleep", post(handler_control::sleep).fallback(unrouted_fallback))
        .route("/wake", post(handler_control::wake).fallback(unrouted_fallback))
        .route("/pause", post(handler_control::pause).fallback(unrouted_fallback))
        .route("/models/load", post(handler_control::model_load).fallback(unrouted_fallback))
        .route("/models/unload", post(handler_control::model_unload).fallback(unrouted_fallback))
        .route("/v1/load", post(handler_control::v1_load).fallback(unrouted_fallback))
        .route("/v1/unload", post(handler_control::v1_unload).fallback(unrouted_fallback))
        .route("/v1/trim", post(handler_control::trim).fallback(unrouted_fallback))
        .route("/v1/trace", post(handler_control::trace).fallback(unrouted_fallback))
        .route("/v1/cache/clear", post(handler_control::cache_clear).fallback(unrouted_fallback))
        .route("/v1/vram", post(handler_control::vram).fallback(unrouted_fallback))
        // handler.py:747's answer-now control: not an own-page route, so only the foreign-page
        // check stands between a request and its body (handler_control.rs documents the rest).
        .route("/v1/answer_now", post(handler_control::answer_now).fallback(unrouted_fallback))
        .route(
            "/v1/chat/completions",
            post(openai::chat_completions).fallback(unrouted_fallback),
        )
        .route("/v1/responses", post(responses::responses).fallback(unrouted_fallback))
        .route("/v1/messages", post(anthropic::messages).fallback(unrouted_fallback))
        .route("/v1/completions", post(handler_raw::completions).fallback(unrouted_fallback))
        .route(
            "/v1/messages/count_tokens",
            post(handler_raw::count_tokens).fallback(unrouted_fallback),
        )
        .route("/tokenize", post(handler_raw::tokenize).fallback(unrouted_fallback))
        .route("/detokenize", post(handler_raw::detokenize).fallback(unrouted_fallback))
        .route("/api/extra/tokencount", post(handler_raw::tokencount).fallback(unrouted_fallback))
        .route("/apply-template", post(handler_raw::apply_template).fallback(unrouted_fallback))
        .route(
            "/api/v1/generate",
            post(handler_raw::kobold_generate).fallback(unrouted_fallback),
        )
        .route(
            "/api/extra/generate/stream",
            post(handler_raw::kobold_generate_stream).fallback(unrouted_fallback),
        )
        .fallback(unrouted_fallback)
        .with_state(state.clone());
    // The gate wraps the WHOLE routed app, not each route, so the target normalisation it does
    // lands before axum matches a path — the way handler.py's `do_GET`/`do_POST` open with
    // `request_path(self.path)` before dispatch. An empty shell hands every request to this one
    // fallback service, so `build_router` still returns a `Router` that `axum::serve` and the
    // tests both accept.
    Router::<()>::new()
        .fallback_service(routed)
        .layer(middleware::from_fn_with_state(state, gate))
        // The stack's body limit: a request body past Python's `max_payload` is a 413 at extraction,
        // before a handler reads it (handler_body.rs's module note). Python enforces the same cap in
        // `handler_body.py`'s `_body` and refuses with a 413 there.
        .layer(DefaultBodyLimit::max(max_payload))
}

/// The answer to a request no route (or no method on a route) claimed, mirroring the tails of
/// handler.py's `do_GET` and `do_POST`: a 405 naming the method for a non-POST on a POST-only
/// route, a 501 for an unserved OpenAI family, and a 404 otherwise (an unknown `/v1/` path in
/// OpenAI's own shape for a POST). The target is normalised first, as handler.py's `request_path`
/// does. Used both as the router's fallback and as each route's method fallback.
async fn unrouted_fallback(req: Request) -> Response {
    let path = handler_routes::request_path(req.uri().path());
    refusal_response(&handler_routes::unrouted(req.method().as_str(), path))
}

/// A [`handler_routes::Refusal`] as an axum response: the JSON body, `application/json`, and any
/// extra headers (the 405's `Allow: POST`).
fn refusal_response(refusal: &handler_routes::Refusal) -> Response {
    let body = serde_json::to_vec(&refusal.body).expect("a refusal body serialises");
    let mut res = Response::new(Body::from(body));
    *res.status_mut() = StatusCode::from_u16(refusal.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let headers = res.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    for (name, value) in &refusal.headers {
        if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(value)) {
            headers.insert(name, value);
        }
    }
    res
}

/// The gate every request passes through before a route sees it, mirroring what handler.py's
/// `do_OPTIONS`, `do_GET` and `do_POST` do before they dispatch: answer a CORS preflight, refuse an
/// unauthorised request, then attach the CORS headers onto the answer. The dispatch itself (which
/// page or API route serves the path) stays axum's; this adds only the two things every request
/// shares. It wraps the whole router, so a request the fallback refuses is gated too.
async fn gate(State(state): State<Arc<AppState>>, mut req: Request, next: Next) -> Response {
    let headers = req.headers().clone();
    let method = req.method().clone();
    let uri = req.uri().clone();

    // A preflight carries no credentials, so it is never checked against the API key (handler.py's
    // `do_OPTIONS`): it is answered with the CORS headers and nothing else.
    if method == Method::OPTIONS {
        return preflight(&state, &uri, &headers);
    }

    // The API key check. handler.py checks it once at the top of `do_POST` (every POST) and per
    // route in `do_GET` (every route but the page and its health checks); over the routes this
    // server serves the effect is the same — a POST always, a non-public GET.
    if needs_auth(&method, handler_routes::request_path(uri.path())) {
        let refusal = handler_routes::unauthorized(
            &state.api_key,
            headers.get(header::AUTHORIZATION).and_then(|value| value.to_str().ok()),
            headers.get("x-api-key").and_then(|value| value.to_str().ok()),
        );
        if let Some(refusal) = refusal {
            return refusal_response(&refusal);
        }
    }

    // handler.py's dispatch normalises the target before it matches any route — `do_GET` and
    // `do_POST` open with `path = request_path(self.path)`, which drops the query, a trailing
    // slash and the /v1/v1 alias — so every route sees the normalised path. This gate wraps the
    // whole router, so the rewrite lands before axum matches: "/v1/models/" reads the list
    // route, as it does in Python. The captured `uri` stays the raw target, as the CORS target
    // is Python's `self.path`.
    let normalized = handler_routes::request_path(uri.path());
    if normalized != uri.path() {
        let target = match uri.query() {
            Some(query) => format!("{normalized}?{query}"),
            None => normalized.to_string(),
        };
        if let Ok(rebuilt) = target.parse::<Uri>() {
            *req.uri_mut() = rebuilt;
        }
    }

    let mut res = next.run(req).await;
    attach_cors(&state, &uri, &headers, &mut res);
    res
}

/// The answer to a CORS preflight (handler.py's `do_OPTIONS`): 204 with the CORS headers, or a 404
/// when the surface does not serve the path. One socket serves every path, so the 404 is only
/// reachable once the API and web listeners are split.
fn preflight(state: &Arc<AppState>, uri: &Uri, headers: &HeaderMap) -> Response {
    if !handler_routes::serves(handler_routes::request_path(uri.path()), None) {
        let body = serde_json::to_vec(&json!({ "error": { "message": "not found" } })).expect("a body serialises");
        let mut res = Response::new(Body::from(body));
        *res.status_mut() = StatusCode::NOT_FOUND;
        res.headers_mut()
            .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
        return res;
    }
    let mut res = Response::new(Body::empty());
    *res.status_mut() = StatusCode::NO_CONTENT;
    attach_cors(state, uri, headers, &mut res);
    res.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from_static("0"));
    res
}

/// Attach the CORS headers handler.py's `_cors` produces onto an answer, for the origins this server
/// serves. The split-page origin decision is false while one socket answers every path (handler.py's
/// `_split_page` needs the API surface); the target's query is stripped inside `cors_headers`.
fn attach_cors(state: &Arc<AppState>, uri: &Uri, headers: &HeaderMap, res: &mut Response) {
    let target = uri.path_and_query().map(|pq| pq.as_str()).unwrap_or_else(|| uri.path());
    let Some(cors) = handler_routes::cors_headers(
        target,
        headers.get(header::ORIGIN).and_then(|value| value.to_str().ok()),
        &state.cors_origins,
        false,
        headers
            .get("access-control-request-headers")
            .and_then(|value| value.to_str().ok()),
    ) else {
        return;
    };
    let out = res.headers_mut();
    for (name, value) in cors {
        if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(&value)) {
            out.insert(name, value);
        }
    }
}

/// Whether a request must carry the API key: every POST (handler.py's `do_POST` authorises once at
/// its top, before any route) and every non-public GET (its `do_GET` authorises each route but the
/// page, its assets, the health checks, the API's own document and the version stub). The tail a GET
/// falls off — the 404 and 405 — is not checked in handler.py; requiring the key for it too is the
/// one deviation here, and it only shows when a key is set and a client probes an unknown path.
fn needs_auth(method: &Method, path: &str) -> bool {
    method == Method::POST || !public_path(path)
}

/// The paths `do_GET` answers without an API key: the page and its assets, the health checks, the
/// API's own document, and the version stub (handler.py's public `do_GET` branches).
fn public_path(path: &str) -> bool {
    matches!(
        path,
        ""
            | "/api-monitor"
            | "/health"
            | "/api/health"
            | "/api/extra/version"
            | "/openapi.json"
            | "/docs"
            | "/redoc"
    ) || path.starts_with("/fonts/")
        || path.starts_with("/web/")
}

/// Python's server.py:404: `sampling_defaults = {**sampling_defaults_from_config(cfg),
/// **a.sampling_launch}` — the model file's `sampling` block with the launch flags that name these
/// keys set over it, which the service then applies to the fields a request leaves out
/// (`ServiceCore::with_defaults`, service.py:73). A bad model-file value refuses the start, as
/// Python's `SystemExit` does. `launch` is that model's `a.sampling_launch`: the sampling keys the
/// command line and the config file set for it, which `parse_settings` collects (config.py:408)
/// into the namespace; the start reads it back per model (server.py:766's `m = checked[i][0]`).
fn sampling_defaults_for(model: &config::ConfiguredModel, launch: &Map<String, Value>) -> Map<String, Value> {
    let mut defaults = match config::sampling_defaults_of(&model.sampling) {
        Ok(defaults) => defaults,
        Err(e) => {
            eprintln!("[server] error: {}: {e}", model.model_name);
            std::process::exit(2);
        }
    };
    // The launch flags win: server.py:404's second spread is `a.sampling_launch`.
    for (key, value) in launch {
        defaults.insert(key.clone(), value.clone());
    }
    defaults
}

/// Python's server.py:429-431: with `--more-samplers` off, a default that sets one of the
/// switch-listed samplers is refused by name — the message `ModelError` carries.
fn more_samplers_refusal(defaults: &Map<String, Value>) -> Option<String> {
    let on = config::more_samplers_on(defaults);
    (!on.is_empty()).then(|| {
        format!(
            "--more-samplers is off: a default that sets {} needs --more-samplers on",
            on.join(", ")
        )
    })
}

/// Python's server.py:432: the engine cannot run `--more-samplers` when its flag list is unknown
/// (the binary would not run) or does not carry the flag.
fn more_samplers_unsupported(known: &Option<std::collections::HashSet<String>>) -> bool {
    match known {
        None => true,
        Some(flags) => !flags.contains("--more-samplers"),
    }
}

/// The per-model service flags Python's `build_model` sets on the service (server.py:470-486),
/// read off the model's own namespace — server.py:766's `m = checked[i][0]`, not settings[0]'s,
/// because they are per-model. Pure data: the namespace's values in, the service's fields out.
#[derive(Clone)]
struct ModelServiceFlags {
    /// server.py:472 `fit_max_tokens=a.fit_max_tokens`: clamp max_tokens to the remaining
    /// context instead of refusing with a 400.
    fit_max_tokens: bool,
    /// server.py:472 `grammar=a.grammar`.
    grammar: bool,
    /// server.py:473 `grammar_engine=bool(a.mock_engine or has_grammar)`.
    grammar_engine: bool,
    /// server.py:475 `gbnf_grammar=gbnf_grammar` — server.py:400's `a.gbnf_grammar == "on"`.
    gbnf_grammar: bool,
    /// server.py:474's first link: the launch's `--video-max-tokens`, `None` when it sets none.
    /// The fallback chain resolves where the boot task has the dialect loaded.
    video_max_tokens: Option<i64>,
    /// server.py:477 `svc.idle_unload_s = a.idle_unload or 0`.
    idle_unload_s: f64,
    /// server.py:478 `svc.idle_sleep_s = a.idle_sleep or 0`.
    idle_sleep_s: f64,
    /// server.py:479 `svc.min_free_vram_mib = a.min_free_vram_mib or 0`.
    min_free_vram_mib: i64,
    /// server.py:480 `svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0`.
    reasoning_budget_tokens: i64,
    /// server.py:481 `svc.reasoning_wrap_up_mode = a.reasoning_wrap_up` (default "model").
    reasoning_wrap_up_mode: String,
    /// server.py:482 `svc.answer_room = a.answer_room` — the namespace holds the answer-room
    /// converter's output: the string "auto" or an integer (config.rs's `ConverterKind::AnswerRoom`).
    answer_room: service_core::AnswerRoom,
    /// server.py:483 `svc.reasoning_effort = a.reasoning_effort` (the lower converter; unset: None).
    reasoning_effort: Option<String>,
    /// server.py:484 `svc.thinking_loop_tokens = a.thinking_loop_tokens` (default 256).
    thinking_loop_tokens: i64,
    /// server.py:485 `svc.thinking_max_codeblocks = a.thinking_max_codeblocks` (default 0).
    thinking_max_codeblocks: i64,
    /// server.py:486 `svc.force_call_on_reopen = a.force_call_on_reopen`.
    force_call_on_reopen: bool,
}

/// `model_service_flags` over one model's namespace. `has_grammar` is the engine-flag probe's
/// answer — server.py:425's `known is not None and "--grammar" in known` — which server.py:473's
/// `grammar_engine=bool(a.mock_engine or has_grammar)` reads with the model's own `--mock-engine`.
fn model_service_flags(args: &config::Namespace, has_grammar: bool) -> ModelServiceFlags {
    let mock_engine = args.get("mock_engine").and_then(Value::as_bool).unwrap_or(false);
    ModelServiceFlags {
        fit_max_tokens: args
            .get("fit_max_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        grammar: args.get("grammar").and_then(Value::as_bool).unwrap_or(true),
        grammar_engine: mock_engine || has_grammar,
        gbnf_grammar: args.get("gbnf_grammar").and_then(Value::as_str) == Some("on"),
        // Python's `or` reads 0 and None alike as absent, so a 0 the table's default holds is
        // the same as unset; the fallback chain resolves in `video_max_tokens_of`.
        video_max_tokens: args
            .get("video_max_tokens")
            .and_then(Value::as_i64)
            .filter(|value| *value != 0),
        idle_unload_s: args.get("idle_unload").and_then(Value::as_f64).unwrap_or(0.0),
        idle_sleep_s: args.get("idle_sleep").and_then(Value::as_f64).unwrap_or(0.0),
        min_free_vram_mib: args
            .get("min_free_vram_mib")
            .and_then(Value::as_i64)
            .unwrap_or(0),
        reasoning_budget_tokens: args
            .get("reasoning_budget_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(0),
        reasoning_wrap_up_mode: args
            .get("reasoning_wrap_up")
            .and_then(Value::as_str)
            .unwrap_or("model")
            .to_string(),
        answer_room: answer_room_of(args.get("answer_room")),
        reasoning_effort: args
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(str::to_string),
        thinking_loop_tokens: args
            .get("thinking_loop_tokens")
            .and_then(Value::as_i64)
            .unwrap_or(256),
        thinking_max_codeblocks: args
            .get("thinking_max_codeblocks")
            .and_then(Value::as_i64)
            .unwrap_or(0),
        force_call_on_reopen: args
            .get("force_call_on_reopen")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    }
}

/// server.py:482's `svc.answer_room = a.answer_room`: the namespace holds the answer-room
/// converter's output — the string "auto" or an integer (config.rs's `ConverterKind::AnswerRoom`,
/// which stores `Value::String("auto")` or `Value::Number`). Python's `config.answer_room` reads
/// the same two forms; anything else, the unset Null included, is `Auto`, the table's default.
fn answer_room_of(value: Option<&Value>) -> service_core::AnswerRoom {
    match value {
        Some(Value::Number(number)) => number.as_i64().map_or(
            service_core::AnswerRoom::Auto,
            service_core::AnswerRoom::Tokens,
        ),
        _ => service_core::AnswerRoom::Auto,
    }
}

/// Python's server.py:474 fallback chain: `a.video_max_tokens or dialect.video_max_tokens or
/// VIDEO_MAX_TOKENS`. `or` reads 0 and None alike as absent, so the launch's value and the
/// dialect's own budget are each skipped when they are 0.
fn video_max_tokens_of(launch: Option<i64>, dialect_value: i64) -> i64 {
    launch
        .filter(|value| *value != 0)
        .or_else(|| (dialect_value != 0).then_some(dialect_value))
        .unwrap_or(vision::VIDEO_MAX_TOKENS as i64)
}

/// Python's server.py:405-406 with `drop_sidecar_vision` (:326-332): `--lazy` on a
/// single-model start drops a sidecar image encoder — only a sidecar holds VRAM
/// before the first request; a dynamic (in-engine) encoder stays, and with several models sharing a config the
/// sidecars stay too.
fn lazy_drops_sidecar(lazy: bool, multi: bool, plan: &config::VisionPlan) -> bool {
    lazy && !multi && matches!(plan, config::VisionPlan::Sidecar(_))
}

/// server.py:96-100 `grammar_entry`: (on, origin) for the startup line when the command line or
/// the config file set grammar; None for the default, which the line then does not show. The words
/// are matched exactly, as Python's `w in names` does — `--grammar=on` is not `--grammar`.
fn grammar_entry_of(on: bool, cli: &[String], used: &[String]) -> Option<(bool, String)> {
    let names = ["--grammar", "--no-grammar"];
    let origin = if cli.iter().any(|word| names.contains(&word.as_str())) {
        "cli"
    } else if used.iter().any(|word| names.contains(&word.as_str())) {
        "config"
    } else {
        ""
    };
    if origin.is_empty() {
        None
    } else {
        Some((on, origin.to_string()))
    }
}

/// server.py:407: a model's shown items — its items less the ones every model shares.
fn banner_shown(items: &[String], shared: &[String]) -> Vec<String> {
    items
        .iter()
        .filter(|item| !shared.contains(item))
        .cloned()
        .collect()
}

/// server.py:755-756: the items every model carries, and only with several models — one model's
/// items are all its own (`if len(ok) > 1 else []`).
fn shared_items_of(items: &[Vec<String>]) -> Vec<String> {
    if items.len() <= 1 {
        return Vec::new();
    }
    items[0]
        .iter()
        .filter(|item| items.iter().skip(1).all(|others| others.contains(item)))
        .cloned()
        .collect()
}

/// server.py:754: `width = max(len(cfgs[i].get("model_name") or "") for i in ok) + 1` — the longest
/// model name's column, plus one; every model's line pads its name to it.
fn banner_width_of(names: &[String]) -> usize {
    names
        .iter()
        .map(|name| name.chars().count())
        .max()
        .map(|width| width + 1)
        .unwrap_or(1)
}

/// server.py:291-292: the start lines a model's skipped top-level settings name. The engine plan's
/// notes and warning (server.py:278-281) have no Rust port yet — the gpu plan is a later item — so
/// a model's start lines are its skipped flags alone.
fn banner_start_lines(skipped: &[String]) -> Vec<String> {
    skipped
        .iter()
        .map(|flag| {
            console::tagged(
                "engine",
                &format!(
                    "{} from the top level: this model has no such flag, skipped",
                    flag.get(2..).unwrap_or(flag)
                ),
            )
        })
        .collect()
}

/// The `vision` value server.py:408's `vision_item` reads, from the model's own `vision` setting:
/// None or "off" carries no encoder (Python's `cfg["vision"]` exists only when vision is on), and
/// a numbered sidecar's card is the setting read as a number, as the model file's does. The
/// dynamic branch reads the cards the engine plan chose — [`vision_gpu_cfg`] feeds it the plan's
/// devices (server.py:282), with the model's `gpu` setting only as the no-plan fallback, and an
/// absent one falls to card 0 (vision.rs's `vision_item`).
fn banner_vision_of(model: &config::ConfiguredModel) -> Option<Value> {
    let mode = model.vision.as_deref()?;
    if mode.is_empty() || mode == "off" {
        return None;
    }
    if mode == "cpu" || mode == "dynamic" {
        return Some(json!({ "mode": mode }));
    }
    match mode.parse::<i64>() {
        Ok(card) => Some(json!({ "mode": card })),
        Err(_) => Some(json!({ "mode": mode })),
    }
}

/// Python's check_model (server.py:257-260): a refused plan names the `--kv` the model's own
/// words requested — `next((v for k, *v in reversed(groups) if k == "--kv"), [])`, so the LAST
/// `--kv` group wins — and the hint rides the refusal. Empty when the words asked for none.
fn kv_hint(words: &[String]) -> String {
    for group in config::engine_groups(words).iter().rev() {
        if group.first().map(String::as_str) == Some("--kv") {
            if let Some(value) = group.get(1) {
                return format!(" (requested --kv {value})");
            }
        }
    }
    String::new()
}

/// The cfg server.py:408's `vision_item` reads: Python's check_model (server.py:282) replaces
/// the model's own `gpu` setting with the engine plan's `devices` — the cards the engine chose,
/// main first — so the dynamic vision item names the engine's choice, not the setting. The
/// setting is the fallback only when no plan exists (the mock engine, server.py:253, resolves
/// none), and a plan without devices falls back like no plan.
fn vision_gpu_cfg(plan_devices: Option<&Value>, model_gpu: &Value) -> Value {
    json!({ "gpu": plan_devices.filter(|v| !v.is_null()).unwrap_or(model_gpu) })
}

/// Python's check_model (server.py:285): `cfg["gpu_smi"] = [c.get("smi", -1) for c in
/// plan.get("cards") or []]` — the plan's cards' nvidia-smi numbers, -1 where the engine
/// named none. None when the plan carries no cards at all.
fn plan_smi_of(plan: &Value) -> Option<Vec<i64>> {
    plan.get("cards")
        .and_then(Value::as_array)
        .map(|cards| {
            cards
                .iter()
                .map(|c| c.get("smi").and_then(Value::as_i64).unwrap_or(-1))
                .collect()
        })
}

/// Python's check_model (server.py:278-281): the engine plan's notes and warning stage as
/// the model's start lines — each note as `[server] <note>`, the warning as
/// `[server] warning: <warning>` — printed with the model's other lines (server.py:414).
/// A plan without notes stages nothing (`plan.get("notes") or []`), and an empty warning
/// is falsy (`if plan.get("warning")`). A non-string note or warning prints by its JSON
/// text; the engine sends strings.
fn plan_note_lines(plan: &Value) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(notes) = plan.get("notes").and_then(Value::as_array) {
        for note in notes {
            match note.as_str() {
                Some(text) => out.push(format!("[server] {text}")),
                None => out.push(format!("[server] {note}")),
            }
        }
    }
    if let Some(warning) = plan
        .get("warning")
        .filter(|w| crate::deepseek41_encoding::py_truthy(w))
    {
        match warning.as_str() {
            Some(text) => out.push(format!("[server] warning: {text}")),
            None => out.push(format!("[server] warning: {warning}")),
        }
    }
    out
}

/// Python's server.py:624-626 and :652: `--max-payload-mib` under 1 is refused before the socket
/// opens, and `shared.max_payload = a.max_payload_mib << 20` is the stack's body limit in bytes.
/// `Err` is the refusal the start aborts on.
fn max_payload_bytes(mib: i64) -> Result<usize, String> {
    if mib < 1 {
        return Err(format!("--max-payload-mib {mib} must be at least 1"));
    }
    Ok((mib as usize) << 20)
}

/// server.py:470-486: the per-model service flags onto the service. `video_max_tokens` is the
/// resolved fallback chain (server.py:474), not the raw launch value.
fn apply_model_service_flags<T>(
    core: &mut service_core::ServiceCore<T>,
    flags: &ModelServiceFlags,
    video_max_tokens: i64,
) where
    T: service_core::CoreTokenizer + text::ControlSource + text::DetokSource,
{
    core.fit_max_tokens = flags.fit_max_tokens;
    core.grammar = flags.grammar;
    core.grammar_engine = flags.grammar_engine;
    core.gbnf_grammar = flags.gbnf_grammar;
    core.video_max_tokens = video_max_tokens;
    core.idle_unload_s = flags.idle_unload_s;
    core.idle_sleep_s = flags.idle_sleep_s;
    core.min_free_vram_mib = flags.min_free_vram_mib;
    core.reasoning_budget_tokens = flags.reasoning_budget_tokens;
    core.reasoning_wrap_up_mode = flags.reasoning_wrap_up_mode.clone();
    core.answer_room = flags.answer_room.clone();
    core.reasoning_effort = flags.reasoning_effort.clone();
    core.thinking_loop_tokens = flags.thinking_loop_tokens;
    core.thinking_max_codeblocks = flags.thinking_max_codeblocks;
    core.force_call_on_reopen = flags.force_call_on_reopen;
}

/// Python's config.py:410-414: the set of cost flags the command line names — `load_totals`
/// lets a price the command line sets win over the totals file's saved one. The scan is over the
/// raw words as typed: `w == flag or w.startswith(flag + "=")`.
fn pricing_cli_of(cli: &[String]) -> std::collections::HashSet<String> {
    let mut set = std::collections::HashSet::new();
    for (flag, attr) in [
        ("--cost-in", "cost_in"),
        ("--cost-out", "cost_out"),
        ("--cost-cache-write", "cost_cache_write"),
        ("--cost-cache-hit", "cost_cache_hit"),
    ] {
        if cli
            .iter()
            .any(|word| word == flag || word.starts_with(&format!("{flag}=")))
        {
            set.insert(attr.to_string());
        }
    }
    set
}

/// server.py:786-789: the prices the launch sets, off settings[0]'s namespace — `a.cost_in` and
/// `a.cost_out` default to 0 (data/flags.toml's :726/:729), the cache prices to unset (None), as
/// the cost converter's missing default leaves them.
#[derive(Clone, Copy)]
struct LaunchPricing {
    cost_in: f64,
    cost_out: f64,
    cost_cache_write: Option<f64>,
    cost_cache_hit: Option<f64>,
}

fn launch_pricing_of(a: &config::Namespace) -> LaunchPricing {
    LaunchPricing {
        cost_in: a.get("cost_in").and_then(Value::as_f64).unwrap_or(0.0),
        cost_out: a.get("cost_out").and_then(Value::as_f64).unwrap_or(0.0),
        cost_cache_write: a.get("cost_cache_write").and_then(Value::as_f64),
        cost_cache_hit: a.get("cost_cache_hit").and_then(Value::as_f64),
    }
}

/// server.py:786-789's four assignments onto the service, set before the saved counters load so a
/// price the command line names is not restored over the file's.
fn apply_launch_pricing<T>(core: &mut service_core::ServiceCore<T>, pricing: &LaunchPricing)
where
    T: service_core::CoreTokenizer + text::ControlSource + text::DetokSource,
{
    core.cost_input_per_million = pricing.cost_in;
    core.cost_output_per_million = pricing.cost_out;
    core.cost_cache_write_per_million = pricing.cost_cache_write;
    core.cost_cache_hit_per_million = pricing.cost_cache_hit;
}

/// server.py:644: `shared.session_headers = tuple(h.strip().lower() for h in
/// (a.session_headers or "").split(",") if h.strip())` — the comma-separated header names the
/// launch prepends to the session-id lookup order, stripped and lowercased; an absent or blank
/// value reads as none, as `(a.session_headers or "")` does.
fn session_headers_of(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_str)
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(|name| name.to_lowercase())
        .collect()
}

/// The namespace's list of strings as plain `String`s — the append-action flags (`--image-dir`,
/// `--image-url-host`) carry their repeated values as an array; an absent or non-array value
/// reads as none, as Python's empty default does.
fn string_list_of(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// server.py:609-610: `--image-url-host`/`--image-dir` name image sources requests from other
/// machines may use; with every model's vision off (and no mock engine to stand one in) they
/// would be refused — image input is off.
fn image_sources_refusal(
    url_hosts: &[String],
    dirs: &[String],
    mock_engine: bool,
    all_vision_off: bool,
) -> bool {
    (!url_hosts.is_empty() || !dirs.is_empty()) && !mock_engine && all_vision_off
}

/// server.py:653-654: the `--host`/`--port` words that name something other than the table
/// default and other than the inherited socket's own address — the ones `--listen-fd` leaves
/// unused, reported as a warning beside the socket's address.
fn ignored_listen_flags(
    given_host: &str,
    given_port: u16,
    actual_host: &str,
    actual_port: u16,
) -> Vec<String> {
    let mut ignored = Vec::new();
    if given_host != DEFAULT_HOST && given_host != actual_host {
        ignored.push(format!("--host {given_host}"));
    }
    if given_port != DEFAULT_PORT && given_port != actual_port {
        ignored.push(format!("--port {given_port}"));
    }
    ignored
}

/// handler.py:942-965: the listening TCP socket already open on descriptor `fd` (`--listen-fd`,
/// as systemd socket activation passes one), adopted instead of binding `--host`/`--port`. A
/// descriptor that holds something else — or a socket that is not listening — is refused, never
/// assumed. Python clears the inheritable bit so no process the server starts holds the API's
/// socket; the processes this server spawns inherit it anyway, as they do today.
fn listen_socket(fd: i64) -> Result<std::net::TcpListener, String> {
    use std::os::fd::FromRawFd;
    if fd < 0 || fd > i32::MAX as i64 {
        return Err(format!("--listen-fd {fd}: not a socket"));
    }
    let fd = fd as libc::c_int;
    let mut sock_type: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_TYPE,
            &mut sock_type as *mut libc::c_int as *mut libc::c_void,
            &mut len,
        )
    };
    if rc != 0 || sock_type != libc::SOCK_STREAM {
        return Err(format!("--listen-fd {fd}: not a socket"));
    }
    let mut accepting: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ACCEPTCONN,
            &mut accepting as *mut libc::c_int as *mut libc::c_void,
            &mut len,
        )
    };
    if rc != 0 || accepting == 0 {
        return Err(format!("--listen-fd {fd}: not a listening TCP socket"));
    }
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
    if flags >= 0 {
        let _ = unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) };
    }
    // Adopted: the listener owns the descriptor from here, as Python's `socket(fileno=fd)` does.
    Ok(unsafe { std::net::TcpListener::from_raw_fd(fd) })
}

/// server.py:422: `vision.cache_limit = a.vision_cache_mib << 20` — the table's default is 1024
/// (data/flags.toml :525), which is what the encoder's own default
/// ([`vision::VISION_CACHE_BYTES`]) already holds; a launch's value replaces it either way.
fn vision_cache_limit(mib: i64) -> usize {
    (mib.max(0) as usize) << 20
}

/// server.py:103-120's opener: Python's `webbrowser.open`, which on Linux runs `xdg-open`. A
/// start that cannot open a browser is not broken — the page simply stays unopened.
fn open_page(url: &str) {
    let _ = std::process::Command::new("xdg-open")
        .arg(url)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
}

/// Print each model's full engine command line (used by `--print-engine-args`).
fn print_engine_commands(
    engine_bin: &Path,
    planned: &[(config::ConfiguredModel, Vec<String>, config::VisionPlan)],
) {
    for (model, args, _) in planned {
        let mut line = engine_bin.to_string_lossy().into_owned();
        line.push_str(" --serve");
        for arg in args {
            line.push(' ');
            line.push_str(arg);
        }
        println!("# {}", model.model_name);
        println!("{line}");
    }
}

/// The engine binary: `--engine-bin` when given, else `bin/basalt` beside the config file.
fn resolve_engine_bin(cli_value: &Option<String>, config_dir: &Path) -> PathBuf {
    match cli_value {
        Some(path) => PathBuf::from(path),
        None => config_dir.join(ENGINE_BIN_RELPATH),
    }
}

/// The encoder a model's vision plan implies (server.py:416-422): `None` when vision is off, the
/// engine's own encoder for `--vision dynamic` (attached to the engine that will drive it, which
/// `Engine`'s `VisionEngine` impl encodes over its pipe), or a started `basalt-vision` sidecar for
/// `cpu` or a GPU number. The sidecar's spec was resolved at config time; starting it here is the
/// one step that can still fail, and a failure stops the server as any other start-up fault does.
fn build_vision(
    plan: config::VisionPlan,
    engine: &engine::Engine,
    media_cache: bool,
) -> Result<Option<vision::Vision>, String> {
    match plan {
        config::VisionPlan::Off => Ok(None),
        config::VisionPlan::Dynamic => {
            let mut v = vision::Vision::engine(media_cache);
            v.attach(Box::new(engine.clone()));
            Ok(Some(v))
        }
        config::VisionPlan::Sidecar(spawn) => {
            let mut v = vision::Vision::new(media_cache);
            v.install_sidecar(spawn)?;
            Ok(Some(v))
        }
    }
}

/// Read the tokenizer out of a model's pack (its vocab and token types). Exits on failure: a model whose
/// tokens cannot be decoded cannot be served.
fn load_tokenizer(model: &config::ConfiguredModel) -> tokenizer::Tokenizer {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    match tokenizer::Tokenizer::from_pack(&model_file) {
        Ok(tokenizer) => tokenizer,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}

/// The model's dialect, selected from its pack the way server.py does (server.py:464-467): the
/// architecture and chat protocol from its `meta`, its chat template (the bundled one when the pack
/// carries none), and the three to `dialect_for`.
fn load_dialect(model: &config::ConfiguredModel) -> Box<dyn dialect::Dialect + Send + Sync> {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    match dialect::dialect_for_pack(&model_file) {
        Ok(dialect) => dialect,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}

/// The `effort_end` every production service renders with: Python's `Service.__init__` sets
/// `self.effort_end = False` (`serve/service_core.py:343`) and no configuration ever changes it,
/// so the reasoning effort is always rendered where the model's own template puts it.
const EFFORT_END: bool = false;

/// The model's chat template (Python's server.py:464-466): the pack's exported
/// `tokenizer/chat_template.jinja`, else the bundled `serve/chat_template.jinja` — the same source
/// `dialect_for_pack` reads for the dialect. [`chat_template::ChatTemplate::new`] compiles it the
/// way Python's `Lazy(lambda: dialect.template(template))` renders it at first use.
fn load_chat_template(
    model: &config::ConfiguredModel,
    uses_template_source: bool,
) -> chat_template::ChatTemplate {
    let model_file = match model_file::ModelFile::open(&model.pack) {
        Ok(model_file) => model_file,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    };
    let source = match model_file.read_str(dialect::CHAT_TEMPLATE_SECTION) {
        Ok(source) => source,
        Err(_) => {
            // Python's server.py:468-470: the bundled template's warning, for a dialect that
            // renders through the template source. (Python additionally checks the pack declares
            // a tokenizer; every pack that reaches here does — `load_tokenizer` has read it.)
            if uses_template_source {
                println!(
                    "{}",
                    console::tagged(
                        "model",
                        &format!(
                            "{}: no chat template in pack; using bundled template",
                            model.model_name
                        ),
                    )
                );
            }
            match std::fs::read_to_string(
                config::root()
                    .join("serve")
                    .join("chat_template.jinja"),
            ) {
                Ok(source) => source,
                Err(error) => {
                    eprintln!(
                        "[server] error: {}: the pack carries no chat template and the bundled one will not read: {error}",
                        model.model_name
                    );
                    std::process::exit(2)
                }
            }
        }
    };
    match chat_template::ChatTemplate::new(&source) {
        Ok(template) => template,
        Err(error) => {
            eprintln!("[server] error: {}: {error}", model.model_name);
            std::process::exit(2)
        }
    }
}

/// handler.py's `/health`: the server's health and the model it is showing. `loaded`, `loading`,
/// `model` and `max_context` are the shown service's own state (Python's `router.shown()`), not a
/// guess from the configured model list — a model whose engine has ended reads `loaded: false`, and
/// a load under way reads `loading: true` (review item 4). With no service shown, nothing is loaded.
async fn health(State(state): State<Arc<AppState>>) -> Response {
    let body = match state.router.shown() {
        Some(svc) => json!({
            "status": "ok",
            "service": SERVICE_NAME,
            "loaded": svc.loaded(),
            "loading": svc.loading(),
            "model": svc.model(),
            "max_context": svc.engine_max_context(),
        }),
        None => json!({
            "status": "ok",
            "service": SERVICE_NAME,
            "loaded": false,
            "loading": false,
            "model": null,
            "max_context": 0,
        }),
    };
    // handler.py:517-524: `--health-loading 503` — a proxy in front takes any 200 as ready, so
    // the load answers 503 with the progress the web page reads, in the shape it reads. Python's
    // base body also carries `percent` (handler.py:514); this port's base body is the slimmer
    // one it has always answered, and the 503 carries the progress as `progress`.
    if state.health_loading_503 {
        if let Some(svc) = state.router.shown() {
            if svc.loading() {
                // Python's message map (handler.py:519-520) keys the load's kind; the "ngram"
                // kind has no Rust LoadKind yet, so it reads as the default below — as Python's
                // `.get(kind, default)` would for any kind outside its map.
                let load = svc.load_progress();
                let kind = load
                    .as_ref()
                    .and_then(|l| l.get("kind"))
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let message = match kind {
                    "ngram" => "loading the n-gram table",
                    "wake" => "waking the model",
                    _ => "loading the model's weights",
                };
                let pct = load
                    .as_ref()
                    .and_then(|l| l.get("percent"))
                    .and_then(Value::as_f64);
                let mut body = body;
                body["status"] = json!("loading");
                body["progress"] = match pct {
                    Some(p) => json!(p / 100.0),
                    None => Value::Null,
                };
                body["message"] = json!(message);
                let mut response = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
                response.headers_mut().insert(
                    header::RETRY_AFTER,
                    HeaderValue::from_str(&crate::startup::RETRY_AFTER_S.to_string())
                        .expect("a Retry-After number"),
                );
                return response;
            }
        }
    }
    Json(body).into_response()
}

/// handler.py's `/v1/models` and `/models`: every configured model's row. "data" is the OpenAI
/// list shape; "models" is what newer Codex builds decode. The rows are the router's: each
/// service's `model_entry` with its load status.
async fn list_models(State(state): State<Arc<AppState>>) -> Json<Value> {
    let models = state.router.models();
    Json(json!({ "object": "list", "data": models, "models": models }))
}

/// handler.py's `_logs`: GET /api/logs?after=<id>&limit=<n> — the newest ring lines after that
/// id, and the newest id. The window query is [`handler_pages::log_window`]'s; the ring is read
/// with `since`, its cursor `after or 0`. The API key gates this route at the request gate.
async fn api_logs(State(state): State<Arc<AppState>>, req: Request) -> Json<Value> {
    let (after, limit) = handler_pages::log_window(req.uri().query());
    let (lines, last) = state.logs.since(after.unwrap_or(0), limit as usize);
    Json(json!({
        "lines": serde_json::to_value(&lines).expect("log lines serialize"),
        "last": last,
    }))
}

/// How often the log stream polls the ring, in milliseconds. Python's `log_stop.wait(.2)`.
const LOG_STREAM_TICK_MS: u64 = 200;
/// How long a quiet log stream stays quiet before an SSE comment, in seconds. Python's `>= 10`.
const LOG_STREAM_HEARTBEAT_S: u64 = 10;

/// The `/api/logs/stream` producer: Python's `stream_logs` loop. The ring's current window goes out as
/// an `event: logs` frame, then the ring is polled every [`LOG_STREAM_TICK_MS`] milliseconds, sending
/// again whenever it holds new lines (or the instance restarted). Every [`LOG_STREAM_HEARTBEAT_S`]
/// seconds of quiet sends an SSE comment so the connection stays alive. The loop ends when the client
/// is gone — `send` fails once the receiver is dropped — and the `permit` (one of the ring's stream
/// slots) is held until then. Python's `log_stop` event has no counterpart here: the server has no
/// shutdown signal, so the disconnect is the stop.
async fn run_log_stream(
    logs: Arc<logbuf::LogBuffer>,
    permit: tokio::sync::OwnedSemaphorePermit,
    after: Option<i64>,
    limit: i64,
    instance: Option<String>,
    tx: tokio::sync::mpsc::UnboundedSender<Result<axum::response::sse::Event, std::convert::Infallible>>,
) {
    let _permit = permit; // one stream slot, held for the life of the stream
    let mut after = after;
    let mut instance = instance;
    let mut initial = true;
    let mut heartbeat = std::time::Instant::now();
    let mut ticker = tokio::time::interval(std::time::Duration::from_millis(LOG_STREAM_TICK_MS));
    loop {
        ticker.tick().await;
        let snapshot = logs.snapshot(after, limit as usize, instance.as_deref());
        if initial || !snapshot.lines.is_empty() || snapshot.reset {
            // Python writes `event: logs\ndata: <json>\n\n`; axum's SSE formatting is equivalent to a
            // browser's EventSource, and the JSON is serde's compact form of the same snapshot dict.
            let event = axum::response::sse::Event::default()
                .event("logs")
                .data(serde_json::to_string(&snapshot).unwrap_or_default());
            if tx.send(Ok(event)).is_err() {
                break; // the client is gone
            }
            after = Some(snapshot.next);
            instance = Some(snapshot.instance_id);
            initial = false;
            heartbeat = std::time::Instant::now();
        } else if heartbeat.elapsed() >= std::time::Duration::from_secs(LOG_STREAM_HEARTBEAT_S) {
            let beat = axum::response::sse::Event::default().comment("heartbeat");
            if tx.send(Ok(beat)).is_err() {
                break;
            }
            heartbeat = std::time::Instant::now();
        }
    }
}

/// logs.py's `stream_logs`: GET /api/logs/stream — a server-sent-events feed of the ring. The query is
/// validated strictly ([`handler_pages::log_stream_query`]); one of the ring's
/// [`logbuf::LOG_STREAM_SLOTS`] stream slots is taken (a 503 when all are busy); then `event: logs`
/// frames stream until the client disconnects. The API key gates this route at the request gate, as
/// it does `/api/logs`.
async fn api_logs_stream(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let (after, limit, instance) = match handler_pages::log_stream_query(req.uri().query()) {
        Ok(parsed) => parsed,
        Err(message) => {
            return json_status_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": { "message": message } }),
            )
        }
    };
    let Some(permit) = state.logs.try_acquire_client() else {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "Too many log streams (maximum 8)" } }),
        );
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let logs = state.logs.clone();
    tokio::spawn(run_log_stream(logs, permit, after, limit, instance, tx));
    let sse = axum::response::sse::Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx));
    axum::response::IntoResponse::into_response(sse)
}

/// ui_state.py's `stream_state` producer loop: wait for the publisher's version to advance, then
/// send the current frame as `event: state` — or an SSE comment once [`ui_state::STATE_HEARTBEAT_S`]
/// seconds pass without one, so the connection stays alive. The loop ends when the client is gone
/// (`send` fails once the receiver is dropped) or the publisher is closed; the `permit` (one of the
/// stream slots) is held until then. Python's `state.cv` wait has no direct counterpart: the
/// publisher's `watch` channel carries the version, and [`ui_state::UIState::is_stopped`] is
/// Python's `stop` event.
async fn run_state_stream(
    ui_state: Arc<ui_state::UIState>,
    permit: tokio::sync::OwnedSemaphorePermit,
    tx: tokio::sync::mpsc::UnboundedSender<Result<axum::response::sse::Event, std::convert::Infallible>>,
) {
    let _permit = permit; // one stream slot, held for the life of the stream
    ui_state.start(); // Python's `state.start()`: spawn the publisher unless it is running.
    let mut rx = ui_state.subscribe();
    let mut version = 0u64; // the client-local `version`, starting at 0 (Python's `version = 0`).
    loop {
        if ui_state.is_stopped() {
            break;
        }
        // Python: `wait_for(lambda: stop or version != state.version, timeout=10)`. When the
        // publisher's version already differs, a frame is ready without waiting.
        if rx.borrow().version == version {
            match tokio::time::timeout(
                std::time::Duration::from_secs(ui_state::STATE_HEARTBEAT_S),
                rx.changed(),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(_)) => break, // the publisher is gone
                Err(_) => {} // the window elapsed: fall through to the heartbeat
            }
        }
        if ui_state.is_stopped() {
            break;
        }
        let published = rx.borrow_and_update().clone();
        // Python: `(edit_frame if edits else frame) if version != state.version else None`. The
        // `edit_frame` twin is deferred, so an advanced version is always the plain frame.
        let event = if version != published.version {
            version = published.version;
            axum::response::sse::Event::default()
                .event("state")
                .data(published.frame.to_string())
        } else {
            axum::response::sse::Event::default().comment("heartbeat")
        };
        if tx.send(Ok(event)).is_err() {
            break; // the client is gone
        }
    }
}

/// ui_state.py's `stream_state`: GET /api/state/stream — a server-sent-events feed of the console
/// state. One of the publisher's [`ui_state::STATE_STREAM_SLOTS`] stream slots is taken (a 503 when
/// all are busy); then versioned `event: state` frames stream until the client disconnects. The API
/// key gates this route at the request gate, as it does `/api/logs`. Python's `edits` flag — which
/// selects the `config_restart` frame for a client that may edit the config — waits on
/// `config_text`, which is not wired up yet.
async fn api_state_stream(State(state): State<Arc<AppState>>) -> Response {
    let router = state.router.clone();
    let ui_state = state
        .ui_state
        .get_or_init(|| Arc::new(ui_state::UIState::new(router)))
        .clone();
    let Some(permit) = ui_state.try_acquire_client() else {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "Too many UI streams (maximum 8)" } }),
        );
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tokio::spawn(run_state_stream(ui_state, permit, tx));
    let sse = axum::response::sse::Sse::new(tokio_stream::wrappers::UnboundedReceiverStream::new(rx));
    axum::response::IntoResponse::into_response(sse)
}

/// handler.py's `_one_model`: OpenAI's model retrieve (GET /v1/models/{id}) — the row the list has
/// for this id, else OpenAI's 404. The name is taken from the raw path the way handler.py takes
/// it (split at "/models/", `unquote`d, slashes trimmed), and a trailing slash reads the list, as
/// Python's dispatch does after `request_path` normalises the target.
async fn one_model(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let path = handler_routes::request_path(req.uri().path());
    if path == "/v1/models" || path == "/models" {
        let models = state.router.models();
        return json_status_response(
            StatusCode::OK,
            &json!({ "object": "list", "data": models, "models": models }),
        );
    }
    let Some(name) = path.splitn(2, "/models/").nth(1) else {
        return not_found_response();
    };
    let name = handler_routes::path_unquote(name).trim_matches('/').to_string();
    let row = state.router.models().into_iter().find(|row| {
        row.get("id").and_then(Value::as_str) == Some(name.as_str())
    });
    match row {
        Some(row) => json_status_response(StatusCode::OK, &row),
        None => json_status_response(StatusCode::NOT_FOUND, &handler_pages::model_row_missing(&name)),
    }
}

/// handler.py's `/openapi.json`: the API's own OpenAPI 3.1 document. The engine build version that
/// `router.build()` carries in handler.py lands with the Router; until then the document reports the
/// "0" fallback that `spec(None)` gives — exactly what Python answers when the server read no build.
async fn openapi_json() -> Json<Value> {
    Json(openapi::spec(None))
}

/// handler.py's `/api/extra/version`: a stub that lets a client believe it is talking to KoboldCpp.
async fn extra_version() -> Json<Value> {
    Json(json!({ "result": "KoboldCpp", "version": "1.122.1-basalt-raw" }))
}

/// handler.py's `/docs`: the Swagger UI page, which loads the spec over a relative URL.
async fn docs_html() -> Response {
    html_response(&openapi::docs_page("/docs"))
}

/// handler.py's `/redoc`: the ReDoc page, which loads the spec over a relative URL.
async fn redoc_html() -> Response {
    html_response(&openapi::docs_page("/redoc"))
}

/// handler.py's `_html`: a page of this server. Another site's page may not frame it — its buttons
/// control the model — so the CSP names only this server's own origin and the trusted origins. No
/// flag sets the trusted origins yet, so they are empty here as `shared.trusted_origins` is in Python.
fn html_response(body: &str) -> Response {
    let mut res = Response::new(Body::from(body.to_string()));
    *res.status_mut() = StatusCode::OK;
    let headers = res.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
    let csp = security::frame_ancestors(&[]);
    headers.insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_str(&csp).expect("the frame-ancestors CSP is a header value"),
    );
    headers.insert(
        header::CONTENT_LENGTH,
        HeaderValue::from_str(&body.len().to_string()).expect("a byte length is a number"),
    );
    res
}

/// handler.py's `/fonts/<name>`: the console's fonts. See [`asset_response`].
async fn font_asset(req: Request) -> Response {
    asset_response(&req, "fonts")
}

/// handler.py's `/web/<name>`: the console's stylesheets, scripts and images. See [`asset_response`].
async fn web_asset(req: Request) -> Response {
    asset_response(&req, "web")
}

/// One static-asset answer, mirroring handler.py's `/fonts/` and `/web/` do_GET branches. The name is
/// re-derived from the *normalised* request path (trailing slashes stripped, as `request_path` does),
/// so the checks handler.py makes — no path separator, a known extension, the file on disk — are the
/// ones applied, and a path that loses its prefix to normalisation is the 404 its fall-through gives.
fn asset_response(req: &Request, kind: &str) -> Response {
    let prefix = if kind == "fonts" { "/fonts/" } else { "/web/" };
    let path = handler_routes::request_path(req.uri().path());
    let Some(name) = path.strip_prefix(prefix) else {
        return not_found_response();
    };
    let base = config::root().join("serve").join("web");
    let file = if kind == "fonts" {
        base.join("fonts").join(name)
    } else {
        base.join(name)
    };
    let Some((content_type, cache_control)) = handler_routes::asset(kind, name, file.is_file()) else {
        return not_found_response();
    };
    match std::fs::read(&file) {
        Ok(body) => {
            let len = body.len();
            let mut res = Response::new(Body::from(body));
            *res.status_mut() = StatusCode::OK;
            let headers = res.headers_mut();
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_str(content_type).expect("an asset content type is a header value"),
            );
            headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
            headers.insert(header::CONTENT_LENGTH, HeaderValue::from(len));
            res
        }
        // It was a file a moment ago; losing that race is a harmless 404.
        Err(_) => not_found_response(),
    }
}

/// handler.py's console shell, served at "/" and "/api-monitor": `index.html`. On the single socket
/// this server runs, no API-origin script is injected — that belongs to the split-port web listener
/// (`api_origin_script`) and lands with server.py.
async fn console_index() -> Response {
    let file = config::root().join("serve").join("web").join("index.html");
    match std::fs::read(&file) {
        Ok(body) => html_response(&String::from_utf8_lossy(&body)),
        Err(_) => not_found_response(),
    }
}

/// The 404 handler.py's asset branches and its tail answer an unknown path with.
fn not_found_response() -> Response {
    let body = serde_json::to_vec(&json!({ "error": { "message": "not found" } })).expect("a body serialises");
    let mut res = Response::new(Body::from(body));
    *res.status_mut() = StatusCode::NOT_FOUND;
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    res
}

/// handler.py's `_salty` `/api/docs/search`: a BM25 search over the docs tree, wrapped in the
/// `{"results": [...]}` envelope the console's chat tools read. A `DocsError` answers with its own
/// status and `{"error": {"message": ...}}`, as `_salty` does. The API-key gate has already run
/// (handler.py authorises these routes in `do_GET` too); a search names no model, so no engine is
/// touched.
async fn docs_search(req: Request) -> Response {
    let q = handler_routes::first_query_param(req.uri().query(), "q").unwrap_or_default();
    match docs_api::INDEX.search(&q) {
        Ok(results) => json_status_response(
            StatusCode::OK,
            &json!({ "results": serde_json::to_value(&results).expect("search hits serialise") }),
        ),
        Err(e) => docs_error_response(&e),
    }
}

/// handler.py's `_salty` `/api/docs/read`: one docs page, or one section of it. See [`docs_search`].
async fn docs_read(req: Request) -> Response {
    let path = handler_routes::first_query_param(req.uri().query(), "path").unwrap_or_default();
    let section = handler_routes::first_query_param(req.uri().query(), "section");
    match docs_api::INDEX.read(&path, section.as_deref()) {
        Ok(result) => json_status_response(
            StatusCode::OK,
            &serde_json::to_value(&result).expect("a read result serialises"),
        ),
        Err(e) => docs_error_response(&e),
    }
}

/// A `DocsError` as `_salty` answers it: the error's own status and `{"error": {"message": ...}}`.
fn docs_error_response(e: &docs_api::DocsError) -> Response {
    json_status_response(
        StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &json!({ "error": { "message": e.message } }),
    )
}

/// A JSON answer at a chosen status, as handler.py's `_json` produces it: the body as
/// `application/json`. The `_cors` it also attaches is `/v1/`-gated, and these paths are not, so
/// nothing else rides along.
fn json_status_response(status: StatusCode, body: &Value) -> Response {
    let bytes = serde_json::to_vec(body).expect("a body serialises");
    let mut res = Response::new(Body::from(bytes));
    *res.status_mut() = status;
    res.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    res
}

/// The 503 the starting guard answers while the server has no model registered — Python's
/// `_starting`: a `server_error` naming the start-up progress, with `Retry-After`. handler.py's
/// `@starting_guard` wraps the whole `do_GET`, and the router's `shown` stands in for the
/// `ServerStarting` it raises before a model is registered.
pub(crate) fn starting_refusal(state: &Arc<AppState>) -> Response {
    handler_raw::model_failure_response(&errors::ServerFailure::ServerStarting(
        state.router.starting_text(),
    ))
}

/// handler.py's `/status` (527-555): the shown model's status body — the live-request merge, the
/// elapsed and rate figures and the `started`/`first_token` pop are `ServiceCore::status_body`'s,
/// the port of the logic the handler inlines.
async fn status_page(State(state): State<Arc<AppState>>) -> Response {
    match state.router.shown() {
        Some(svc) => json_status_response(StatusCode::OK, &svc.status_body()),
        None => starting_refusal(&state),
    }
}

/// handler.py's `/slots` (569-571): the shown model's slot rows as a JSON array. The 503 while
/// starting is the same guard as `/status`'s — `router.shown()` raises `ServerStarting` there too.
async fn slots_page(State(state): State<Arc<AppState>>) -> Response {
    match state.router.shown() {
        Some(svc) => {
            let rows = state.router.slot_rows(&svc);
            json_status_response(StatusCode::OK, &Value::Array(rows))
        }
        None => starting_refusal(&state),
    }
}

/// handler.py's `/props` (566-568 → handler_pages.py's `_props`, 25-60): the llama.cpp
/// server-properties body of the shown (or `?model=`-named) model — the generation defaults under
/// llama.cpp's spellings, the slot total, the template and its caps, the modalities and the
/// `basalt` block. The `?model=` 404 and the starting guard read as `/metrics`'s do; the wait for
/// a load in progress and the "not running" 503 are Python's.
async fn props_page(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let name = handler_routes::first_query_param(req.uri().query(), "model");
    // Python: `svc = router.shown() if name is None else router.service_for(name)`.
    let shown = match &name {
        None => state.router.shown(),
        Some(name) => state.router.service_for(Some(name.as_str())).ok().flatten(),
    };
    let Some(svc) = shown else {
        return match &name {
            None => starting_refusal(&state),
            Some(_) => model_not_found(),
        };
    };
    // Python: `if not router.multi: svc.wait_load()` — a load in progress is waited for, not
    // refused; `(GpuBusy, EngineStuck, EngineDied)` with their `EngineStartError`/`EngineSilent`
    // subclasses answers the 503 `server_error` the mapper writes.
    if !state.router.multi() {
        if let Err(failure) = svc.wait_load() {
            return handler_raw::model_failure_response(&failure);
        }
    }
    // Python: `if not svc.loaded() and not getattr(svc.engine, "unloaded", False)` — an engine
    // that ended without being unloaded is not running; this 503 carries no error type.
    if !svc.loaded() && !svc.engine_unloaded() {
        return json_status_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "error": { "message": "the engine is not running" } }),
        );
    }
    // The sampling keys `/props` keeps, in Python's filter tuple's order, and the two it renames
    // to llama.cpp's spellings (Python's `names` map).
    const SAMPLING_KEYS: [&str; 9] = [
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "penalty_last_n",
    ];
    const RENAMED_SAMPLING: [(&str, &str); 2] = [
        ("repetition_penalty", "repeat_penalty"),
        ("penalty_last_n", "repeat_last_n"),
    ];
    let mut params = Map::new();
    for (key, value) in svc.sampling_defaults() {
        if !SAMPLING_KEYS.contains(&key.as_str()) {
            continue;
        }
        // Python's `names.get(k, k)`: the two renames above, the key itself for the rest.
        let renamed = RENAMED_SAMPLING
            .iter()
            .find(|pair| pair.0 == key.as_str())
            .map_or(key.as_str(), |pair| pair.1);
        params.insert(renamed.to_string(), value);
    }
    // Python: `params["n_predict"] = -1`.
    params.insert("n_predict".to_string(), json!(-1));
    // Python: `version = build["version"] if build else None`; `if version:` reads an absent or
    // empty version as none, so `build_info` stays out and `basalt.version` is null.
    let version = state
        .router
        .build()
        .and_then(|build| build.get("version").cloned())
        .and_then(|value| value.as_str().map(str::to_string))
        .filter(|text| !text.is_empty());
    let video_on = svc.video_on();
    // Python's caps object, serialized under its own field names.
    let caps = serde_json::to_value(svc.chat_template_caps()).expect("the caps are a flat object");
    // Python's dict literal, key for key; the conditional `model_path` and `build_info` and the
    // `basalt` block are inserted below, in their order.
    let mut body = json!({
        "default_generation_settings": {
            "n_ctx": svc.engine_max_context(),
            "params": params,
        },
        "total_slots": state
            .router
            .replicas_for(&svc)
            .iter()
            .map(|replica| replica.slot_stats().total)
            .sum::<i64>(),
        "model_alias": svc.model(),
        "chat_template": svc.template_source(),
        "modalities": { "vision": svc.has_vision(), "video": video_on },
        "models_autoload": svc.supports_restart(),
        "is_sleeping": !svc.loaded(),
        "chat_template_caps": caps,
    })
    .as_object()
    .cloned()
    .unwrap_or_default();
    // Python: `if getattr(svc.engine, "model_path", None): props["model_path"] = ...` — a missing
    // or empty path reads as none.
    if let Some(path) = svc.engine_model_path().filter(|path| !path.is_empty()) {
        body.insert("model_path".to_string(), json!(path));
    }
    // Python: `if version: props["build_info"] = "basalt " + str(version)`.
    if let Some(text) = &version {
        body.insert("build_info".to_string(), json!(format!("basalt {text}")));
    }
    // Python's comment: "video" only where a video can be read — image input on, a model that
    // reads video, FFmpeg found.
    let mut capabilities: Vec<&str> = handler_pages::CAPABILITIES.to_vec();
    if video_on {
        capabilities.push("video");
    }
    body.insert(
        "basalt".to_string(),
        json!({ "version": version, "capabilities": capabilities }),
    );
    json_status_response(StatusCode::OK, &Value::Object(body))
}

/// The 404 an unknown `?model=` answers (handler.py's `{"error": {"message": "model not found"}}`),
/// on both the JSON and the text path.
fn model_not_found() -> Response {
    json_status_response(
        StatusCode::NOT_FOUND,
        &json!({ "error": { "message": "model not found" } }),
    )
}

/// The Prometheus text answer: handler.py's `/metrics` sends `Content-Type: PROM_CT`,
/// `Cache-Control: no-cache` and an explicit `Content-Length` beside the body.
fn prometheus_response(body: &str) -> Response {
    let mut res = Response::new(Body::from(body.to_string()));
    *res.status_mut() = StatusCode::OK;
    let headers = res.headers_mut();
    headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static(prometheus::CONTENT_TYPE),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(body.len()));
    res
}

/// handler.py's `/metrics` (465-492): the Prometheus text exposition when the request asks for it
/// (`?format=prometheus` or an Accept header), else the JSON report of one model (`?model=`) or of
/// the shown model combined. An unknown `?model=` is a 404 on both paths; with no model registered
/// the JSON path answers the starting guard's 503, while the text path renders whatever services
/// exist — none: an empty document — as Python's does.
async fn metrics_page(State(state): State<Arc<AppState>>, req: Request) -> Response {
    let query = req.uri().query();
    let name = handler_routes::first_query_param(query, "model");
    let format = handler_routes::first_query_param(query, "format");
    let accept = req
        .headers()
        .get(header::ACCEPT)
        .and_then(|value| value.to_str().ok());

    if prometheus::wants_prometheus(accept, format.as_deref()) {
        // Python: `svcs = [router.service_for(name)]` (a 404 when it misses), else every service.
        let services: Vec<Arc<dyn router::RouterUnit>> = match &name {
            Some(name) => match state.router.service_for(Some(name.as_str())) {
                Ok(Some(svc)) => vec![svc],
                _ => return model_not_found(),
            },
            None => state.router.services(),
        };
        // The router's report seams state the snapshot as JSON; the renderer reads the typed
        // figures, so the bridge parses one back (`PromSnapshot::from_value`).
        let entries: Vec<(Value, prometheus::PromSnapshot)> = state
            .router
            .prom_entries(&services)
            .into_iter()
            .map(|(report, snapshot)| (report, prometheus::PromSnapshot::from_value(&snapshot)))
            .collect();
        prometheus_response(&prometheus::render_prometheus(&entries))
    } else {
        // Python: `shown = router.shown() if name is None else router.service_for(name)`; the
        // `shown` raises `ServerStarting` (the 503 below), `service_for` answers None (the 404).
        let shown = match &name {
            None => state.router.shown(),
            Some(name) => state.router.service_for(Some(name.as_str())).ok().flatten(),
        };
        match shown {
            Some(svc) => {
                let report = state.router.metrics(
                    &svc,
                    &router::MetricsOpts {
                        combined: name.is_none(),
                        ..router::MetricsOpts::default()
                    },
                );
                json_status_response(StatusCode::OK, &report)
            }
            // Python's `shown()` raises before a model is registered; the guard answers the 503.
            None if name.is_none() => starting_refusal(&state),
            None => model_not_found(),
        }
    }
}

/// handler.py's `/v1/status` (572-578): the shown model's `v1_status` folded with the engine's
/// version, the model list, the swap, the start-up registry and the router's extra fields —
/// `{**status, engine, models, swap, **startup, **extra_fields}`, later keys winning. With no
/// service configured the placeholder `{"service": "basalt"}` stands in and a 200 answers:
/// Python's conditional guards `shown()` here, so the starting guard never fires on this route.
async fn v1_status_page(State(state): State<Arc<AppState>>) -> Response {
    let status = if state.router.services().is_empty() {
        json!({ "service": "basalt" })
    } else {
        // Python's `shown()` raises `ServerStarting` before a model is registered; with a service
        // configured the front stands, so the placeholder is the unreachable defensive default.
        state
            .router
            .shown()
            .map(|svc| svc.v1_status())
            .unwrap_or_else(|| json!({ "service": "basalt" }))
    };
    let mut body = status.as_object().cloned().unwrap_or_default();
    // Python's `build["version"] if build else None`.
    body.insert(
        "engine".to_string(),
        state
            .router
            .build()
            .and_then(|build| build.get("version").cloned())
            .unwrap_or(Value::Null),
    );
    body.insert("models".to_string(), Value::Array(state.router.models()));
    body.insert("swap".to_string(), state.router.swap_status());
    if let Some(startup) = state.router.registry_status() {
        body.insert("startup".to_string(), startup);
    }
    if let Some(extra) = state.router.extra_fields().as_object() {
        for (key, value) in extra {
            body.insert(key.clone(), value.clone());
        }
    }
    json_status_response(StatusCode::OK, &Value::Object(body))
}

#[cfg(test)]
#[path = "../test/test_main.rs"]
mod tests;
