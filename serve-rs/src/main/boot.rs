#[allow(unused_imports)]
use super::*;

pub(crate) async fn run_server() {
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
    let boot_shared = BootShared {
        logs: logs_for_boot,
        engines: engines_for_boot,
        router: router_for_boot,
        engine_bin,
        config_dir,
        known,
        sampling_launches,
        more_samplers_flags,
        service_flags,
        pool_modes,
        gpu_values,
        gpu_mode_values,
        gpu_share_values,
        plan_words,
        max_running_lists,
        lazy,
        multi,
        mock_engine,
        open,
        host_for_boot: host_for_boot.clone(),
        port_for_boot,
        banner_items,
        banner_width,
        banner_shared,
        banner_shared_line,
        banner_skipped,
        media_cache_flags,
        vision_cache_mibs,
        image_sources: image_sources_for_boot,
        pricing,
        pricing_cli,
        totals_base,
        totals_reset,
        tokenizers: tokenizers.clone(),
    };
    let boot = async move {
        if !boot_shared.banner_shared_line.0.is_empty() {
            println!("{}", console::tagged("engine", &boot_shared.banner_shared_line.0));
        }
        for (index, (model, args, vision_plan)) in planned.into_iter().enumerate() {
            let planned_job = plan_model_boot(&boot_shared, index, model, args, vision_plan);
            start_and_register_model(&boot_shared, planned_job, &mut totals_owner).await;
        }
        finish_boot_and_telemetry(
            &boot_shared.router,
            &registry,
            model_cache_mib,
            &reserve_args,
            boot_shared.open,
            boot_shared.mock_engine,
            boot_shared.lazy,
            &boot_shared.host_for_boot,
            boot_shared.port_for_boot,
        )
        .await;
    };
    serve_http(
        &a, &settings[0].argv, cli_words, host, port, fixed_listener, models, engines, tokenizers,
        router, logs, has_grammar, mock_engine, boot,
    )
    .await;
}
