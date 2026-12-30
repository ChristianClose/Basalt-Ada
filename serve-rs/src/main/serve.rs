#[allow(unused_imports)]
use super::*;

pub(crate) async fn finish_boot_and_telemetry(
    router: &Arc<router::Router>,
    registry: &Arc<startup::Registry>,
    model_cache_mib: i64,
    reserve_args: &[Vec<String>],
    open: bool,
    mock_engine: bool,
    lazy: bool,
    host_for_boot: &str,
    port_for_boot: u16,
) {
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
}

pub(crate) async fn serve_http(
    a: &config::Namespace,
    settings0_argv: &[String],
    cli_words: Vec<String>,
    host: String,
    port: u16,
    fixed_listener: Option<std::net::TcpListener>,
    models: Vec<ModelInfo>,
    engines: Arc<std::sync::Mutex<Vec<engine::Engine>>>,
    tokenizers: Vec<Arc<tokenizer::Tokenizer>>,
    router: Arc<router::Router>,
    logs: Arc<logbuf::LogBuffer>,
    has_grammar: bool,
    _mock_engine: bool,
    boot: impl std::future::Future<Output = ()> + Send + 'static,
) {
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
        settings0_argv,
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
    let shutdown_state = Arc::clone(&state);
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
    .with_graceful_shutdown(shutdown_signal(shutdown_state))
    .await
    .expect("server error");
}

pub(crate) async fn shutdown_signal(state: Arc<AppState>) {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }

    let _ = tokio::task::spawn_blocking(move || {
        state.router.stop();
        state.router.stop_telemetry();
        if let Some(ui) = state.ui_state.get() {
            ui.close();
        }
        for svc in state.router.services() {
            for replica in state.router.replicas_for(&svc) {
                let _ = replica.close();
            }
        }
    })
    .await;
}
