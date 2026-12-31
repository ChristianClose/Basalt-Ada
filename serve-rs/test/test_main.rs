use super::*;

#[test]
fn the_totals_file_is_shared_alone_and_per_model_when_several() {
    // server.py:776-782: one model keeps '<config>.totals.json'; several sharing a config each
    // keep their own. No totals file configured: none.
    assert_eq!(startup_totals_path(None, false, "A").unwrap(), None);
    assert_eq!(startup_totals_path(None, true, "A").unwrap(), None);
    assert_eq!(
        startup_totals_path(Some("/m/basalt_config.totals.json"), false, "A").unwrap(),
        Some("/m/basalt_config.totals.json".to_string())
    );
    assert_eq!(
        startup_totals_path(Some("/m/basalt_config.totals.json"), true, "Qwen 3.8 FN").unwrap(),
        Some("/m/basalt_config.totals.qwen3.8fn.json".to_string())
    );
    // A name with nothing to slug raises, as Python's totals_path_for_model does.
    assert!(startup_totals_path(Some("/m/c.totals.json"), true, " / ").is_err());
}

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// Review item 7's guard: every flag of the table's `[server]` section reaches the
/// namespace `main` reads its launch options from — all 81 of them, at Python's defaults
/// when nothing is given. The table is embedded in the binary (flag_table.rs's
/// `include_str`), so this reads the same words the server does.
#[test]
fn every_server_flag_reaches_the_namespace_at_its_default() {
    let parser = config::build_parser();
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    assert_eq!(settings.len(), 1, "no config file: model_settings returns one namespace");
    let a = &settings[0].args;
    // Python's defaults for flags the server reads today, spelled out so that neither a
    // change to the table nor one to build_parser can move both sides together.
    for (key, expected) in [
        ("host", json!("127.0.0.1")),
        ("port", json!(8080)),
        ("grammar", json!(true)),
        ("api_key", json!("")),
        ("api_key_file", json!("")),
        ("model_cache_mib", json!(0)),
        ("max_loaded_models", json!(1)),
        ("max_queue", json!(0)),
    ] {
        assert_eq!(a.get(key), Some(&expected), "{key} is not at its Python default");
    }
    // Every [server] flag of data/flags.toml has its key in the namespace.
    let server = flag_table::load().get("server").expect("the [server] section");
    let mut count = 0;
    for (name, _entry) in server {
        let dest = name.replace('-', "_");
        assert!(a.contains_key(&dest), "the namespace has no {dest} (from --{name})");
        count += 1;
    }
    assert_eq!(count, 81, "the [server] section grew or shrank");
}

/// The two words the flag table does not know are split off the command line before the
/// table parser sees them, wherever they sit; everything else rides on untouched.
#[test]
fn the_rust_only_words_are_split_off_before_the_table_sees_them() {
    let (print, help, rest) = split_rust_only_words(&words(&[
        "--config", "x.json", "--print-engine-args", "--max-queue", "5",
    ]));
    assert!(print && !help);
    assert_eq!(rest, words(&["--config", "x.json", "--max-queue", "5"]));
    let (print, help, rest) = split_rust_only_words(&words(&["-h", "--host", "0.0.0.0"]));
    assert!(!print && help);
    assert_eq!(rest, words(&["--host", "0.0.0.0"]));
    let (print, _help, rest) =
        split_rust_only_words(&words(&["--script", "s.py", "--print-engine-args"]));
    assert!(print);
    assert_eq!(rest, words(&["--script", "s.py"]));
}

/// server.py:619-641 over the namespace's values: an empty `--api-key` is refused by
/// scanning the words (the config file's included — Python's `used_argv`), the key file
/// is the alternative to `--api-key` and not a second source, and an absent key reads as
/// the table's default, "".
#[test]
fn an_empty_api_key_is_refused_by_scanning_the_words() {
    assert_eq!(
        api_key_text(&words(&["--config", "x.json", "--api-key", ""]), "", "").unwrap_err(),
        "--api-key is empty (give a key, or leave it out)"
    );
    assert!(api_key_text(&words(&["--api-key=   "]), "", "").is_err());
    assert!(api_key_text(&words(&["--api-key="]), "", "").is_err());
    assert_eq!(api_key_text(&[], "secret", "").unwrap(), "secret");
    assert_eq!(api_key_text(&[], "", "").unwrap(), "");
    assert_eq!(
        api_key_text(&[], "secret", "keyfile").unwrap_err(),
        "give --api-key or --api-key-file, not both"
    );
}

/// The `--port` the namespace holds, as the u16 the socket binds: the table's default
/// when absent, and a value outside the range refused the way clap's `u16` refused it.
#[test]
fn the_port_reads_off_the_namespace() {
    let mut a = config::Namespace::new();
    assert_eq!(port_of(&a).unwrap(), 8080, "absent: the table's default");
    a.insert("port".to_string(), json!(9090));
    assert_eq!(port_of(&a).unwrap(), 9090);
    a.insert("port".to_string(), json!(99999));
    assert!(port_of(&a).is_err());
}

/// Phase 4a: the per-model service flags at the namespace's defaults — Python's defaults for
/// server.py:470-486's fields, read with no engine flag list and no `--mock-engine`.
#[test]
fn the_model_service_flags_read_the_namespace_at_python_defaults() {
    let parser = config::build_parser();
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    let flags = model_service_flags(&settings[0].args, false);
    assert!(!flags.fit_max_tokens);
    assert!(flags.grammar, "the table's default is on");
    assert!(!flags.grammar_engine, "no engine probe, no mock engine");
    assert!(!flags.gbnf_grammar);
    assert_eq!(flags.video_max_tokens, None);
    assert_eq!(flags.idle_unload_s, 0.0);
    assert_eq!(flags.idle_sleep_s, 0.0);
    assert_eq!(flags.min_free_vram_mib, 0);
    assert_eq!(flags.reasoning_budget_tokens, 0);
    assert_eq!(flags.reasoning_wrap_up_mode, "model");
    assert_eq!(flags.answer_room, service_core::AnswerRoom::Auto);
    assert_eq!(flags.reasoning_effort, None);
    assert_eq!(flags.thinking_loop_tokens, 256);
    assert_eq!(flags.thinking_max_codeblocks, 0);
    assert!(!flags.force_call_on_reopen);
    // The fallbacks themselves: a namespace that names none of the keys reads the same
    // defaults — the table's defaults ride on the parsed namespace, and these are what a
    // hand-built one gets.
    let bare = model_service_flags(&config::Namespace::new(), false);
    assert!(bare.grammar);
    assert!(!bare.grammar_engine);
    assert_eq!(bare.thinking_loop_tokens, 256);
    assert_eq!(bare.thinking_max_codeblocks, 0);
    assert_eq!(bare.reasoning_wrap_up_mode, "model");
    assert_eq!(bare.answer_room, service_core::AnswerRoom::Auto);
    assert_eq!(bare.video_max_tokens, None);
}

/// Phase 4a: the words set the flags — every field of server.py:470-486 read off the
/// namespace's values, including the `grammar_engine=bool(a.mock_engine or has_grammar)`
/// computation with the mock engine standing in for the probe.
#[test]
fn the_model_service_flags_read_the_words_that_set_them() {
    let parser = config::build_parser();
    let cli = words(&[
        "--fit-max-tokens",
        "--no-grammar",
        "--gbnf-grammar",
        "on",
        "--video-max-tokens",
        "4096",
        "--idle-unload",
        "30",
        "--idle-sleep",
        "60",
        "--min-free-vram-mib",
        "512",
        "--reasoning-budget-tokens",
        "100",
        "--reasoning-wrap-up",
        "bare",
        "--answer-room",
        "512",
        "--reasoning-effort",
        "high",
        "--thinking-loop-tokens",
        "64",
        "--thinking-max-codeblocks",
        "6",
        "--force-call-on-reopen",
        "--mock-engine",
    ]);
    let settings = config::model_settings(&parser, &cli, None, None).expect("settings");
    let flags = model_service_flags(&settings[0].args, false);
    assert!(flags.fit_max_tokens);
    assert!(!flags.grammar, "--no-grammar turns it off");
    assert!(flags.grammar_engine, "the mock engine's own flags stand in");
    assert!(flags.gbnf_grammar);
    assert_eq!(flags.video_max_tokens, Some(4096));
    assert_eq!(flags.idle_unload_s, 30.0);
    assert_eq!(flags.idle_sleep_s, 60.0);
    assert_eq!(flags.min_free_vram_mib, 512);
    assert_eq!(flags.reasoning_budget_tokens, 100);
    assert_eq!(flags.reasoning_wrap_up_mode, "bare");
    assert_eq!(flags.answer_room, service_core::AnswerRoom::Tokens(512));
    assert_eq!(flags.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(flags.thinking_loop_tokens, 64);
    assert_eq!(flags.thinking_max_codeblocks, 6);
    assert!(flags.force_call_on_reopen);
    // server.py:473's other half: the engine's flag list alone decides `grammar_engine`
    // when no mock engine is given.
    let parser = config::build_parser();
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    assert!(model_service_flags(&settings[0].args, true).grammar_engine);
    assert!(!model_service_flags(&settings[0].args, false).grammar_engine);
    assert!(model_service_flags(&settings[0].args, true).grammar_engine);
}

/// The flags reach the service: server.py:470-486's assignments land on the `ServiceCore`,
/// with the video budget the resolved fallback chain and not the raw launch value.
#[test]
fn the_service_flags_reach_the_service() {
    let mut core = service_core::ServiceCore::new(
        Arc::new(RowEngine {
            max_context: 4096,
            alive: Some(true),
        }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        "qwen4",
        None,
    );
    let mut a = config::Namespace::new();
    a.insert("fit_max_tokens".to_string(), json!(true));
    a.insert("grammar".to_string(), json!(false));
    a.insert("gbnf_grammar".to_string(), json!("on"));
    a.insert("video_max_tokens".to_string(), json!(4096));
    a.insert("idle_unload".to_string(), json!(30.0));
    a.insert("idle_sleep".to_string(), json!(60.0));
    a.insert("min_free_vram_mib".to_string(), json!(512));
    a.insert("reasoning_budget_tokens".to_string(), json!(100));
    a.insert("reasoning_wrap_up".to_string(), json!("bare"));
    a.insert("answer_room".to_string(), json!(512));
    a.insert("reasoning_effort".to_string(), json!("high"));
    a.insert("thinking_loop_tokens".to_string(), json!(64));
    a.insert("thinking_max_codeblocks".to_string(), json!(6));
    a.insert("force_call_on_reopen".to_string(), json!(true));
    let flags = model_service_flags(&a, true);
    apply_model_service_flags(&mut core, &flags, video_max_tokens_of(flags.video_max_tokens, 0));
    assert!(core.fit_max_tokens);
    assert!(!core.grammar);
    assert!(core.grammar_engine);
    assert!(core.gbnf_grammar);
    assert_eq!(core.video_max_tokens, 4096);
    assert_eq!(core.idle_unload_s, 30.0);
    assert_eq!(core.idle_sleep_s, 60.0);
    assert_eq!(core.min_free_vram_mib, 512);
    assert_eq!(core.reasoning_budget_tokens, 100);
    assert_eq!(core.reasoning_wrap_up_mode, "bare");
    assert_eq!(core.answer_room, service_core::AnswerRoom::Tokens(512));
    assert_eq!(core.reasoning_effort.as_deref(), Some("high"));
    assert_eq!(core.thinking_loop_tokens, 64);
    assert_eq!(core.thinking_max_codeblocks, 6);
    assert!(core.force_call_on_reopen);
    // The fallback chain's last link: no launch value, no dialect budget — 8192.
    let bare = config::Namespace::new();
    let bare_flags = model_service_flags(&bare, false);
    let mut core2 = service_core::ServiceCore::new(
        Arc::new(RowEngine {
            max_context: 4096,
            alive: Some(true),
        }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        "qwen4",
        None,
    );
    apply_model_service_flags(&mut core2, &bare_flags, video_max_tokens_of(bare_flags.video_max_tokens, 0));
    assert_eq!(core2.video_max_tokens, vision::VIDEO_MAX_TOKENS as i64);
    assert!(!core2.grammar_engine, "the default namespace reads grammar on");
    assert!(core2.grammar);
}

/// Python's server.py:474 fallback chain: `a.video_max_tokens or dialect.video_max_tokens
/// or VIDEO_MAX_TOKENS` — `or` reads 0 and None alike as absent.
#[test]
fn the_video_max_tokens_fallback_chain_follows_python() {
    assert_eq!(video_max_tokens_of(Some(4096), 8192), 4096, "the launch's value wins");
    assert_eq!(video_max_tokens_of(None, 4096), 4096, "else the dialect's own budget");
    assert_eq!(video_max_tokens_of(Some(0), 4096), 4096, "0 is absent to `or`");
    assert_eq!(video_max_tokens_of(None, 0), 8192, "else VIDEO_MAX_TOKENS");
    assert_eq!(video_max_tokens_of(Some(0), 0), 8192);
}

/// server.py:482's `svc.answer_room = a.answer_room` over the namespace's answer-room
/// converter output: the string "auto" or an integer; anything else is `Auto`.
#[test]
fn the_answer_room_reads_auto_and_integers() {
    assert_eq!(answer_room_of(None), service_core::AnswerRoom::Auto);
    assert_eq!(answer_room_of(Some(&json!("auto"))), service_core::AnswerRoom::Auto);
    assert_eq!(answer_room_of(Some(&json!(512))), service_core::AnswerRoom::Tokens(512));
    assert_eq!(answer_room_of(Some(&json!(0))), service_core::AnswerRoom::Tokens(0));
}

/// Python's server.py:405-406 with `drop_sidecar_vision` (:326-332): `--lazy` drops a
/// sidecar encoder only, and only on a single-model start; a dynamic encoder stays.
#[test]
fn lazy_drops_only_a_sidecar_and_only_when_alone() {
    let sidecar = config::VisionPlan::Sidecar(vision::SpawnSpec {
        args: words(&["basalt-vision"]),
        env: None,
    });
    assert!(lazy_drops_sidecar(true, false, &sidecar));
    assert!(!lazy_drops_sidecar(true, true, &sidecar), "several models keep their sidecars");
    assert!(!lazy_drops_sidecar(false, false, &sidecar), "without --lazy nothing drops");
    assert!(!lazy_drops_sidecar(true, false, &config::VisionPlan::Dynamic));
    assert!(!lazy_drops_sidecar(true, false, &config::VisionPlan::Off));
}

/// Python's server.py:624-626: `--max-payload-mib` under 1 is refused with its message, and
/// server.py:652's `shared.max_payload = a.max_payload_mib << 20` is the cap in bytes.
#[test]
fn the_payload_cap_refuses_below_one_mib() {
    assert_eq!(max_payload_bytes(256).unwrap(), 256 * 1024 * 1024);
    assert_eq!(max_payload_bytes(1).unwrap(), 1024 * 1024);
    assert_eq!(
        max_payload_bytes(0).unwrap_err(),
        "--max-payload-mib 0 must be at least 1"
    );
    assert_eq!(
        max_payload_bytes(-3).unwrap_err(),
        "--max-payload-mib -3 must be at least 1"
    );
}

/// The cap threads to the stack's body limit: `build_router_limited` refuses a body past it
/// with a 413 at extraction, and lets one within it through.
#[tokio::test]
async fn the_payload_cap_threads_to_the_stack_body_limit() {
    use tower::ServiceExt; // for `oneshot`
    let state =
        state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let request = |size: usize| {
        Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from(([127, 0, 0, 1], 4000))))
            .header("Content-Type", "application/json")
            .body(Body::from(vec![b'x'; size]))
            .unwrap()
    };
    let resp = build_router_limited(state.clone(), 8).oneshot(request(9)).await.unwrap();
    assert_eq!(resp.status().as_u16(), 413, "a 9-byte body past an 8-byte cap is a 413");
    let resp = build_router_limited(state, 8).oneshot(request(8)).await.unwrap();
    assert_ne!(resp.status().as_u16(), 413, "an 8-byte body within the cap reaches the handler");
}

/// config.py:410-414: the cost flags the command line names — `load_totals` lets those win
/// over the totals file's saved prices. The scan reads `--flag value` and `--flag=value`
/// alike, and nothing else puts a name in the set.
#[test]
fn the_pricing_cli_set_names_the_cost_flags_the_command_line_gives() {
    assert!(pricing_cli_of(&[]).is_empty());
    assert!(pricing_cli_of(&words(&["--config", "x.json", "--cost-in-ish", "1"])).is_empty());
    let set = pricing_cli_of(&words(&["--cost-in", "3.0", "--cost-out=1.5"]));
    assert!(set.contains("cost_in") && set.contains("cost_out"));
    assert_eq!(set.len(), 2);
    let set = pricing_cli_of(&words(&["--cost-cache-write", "0.5", "--cost-cache-hit", "0.1"]));
    assert!(set.contains("cost_cache_write") && set.contains("cost_cache_hit"));
    assert_eq!(set.len(), 2);
}

/// server.py:786-789: the launch's prices — cost-in/cost-out default to 0, the cache prices
/// to unset — and they reach the service's fields, the default launch included.
#[test]
fn the_launch_prices_reach_the_service() {
    let new_core = || {
        service_core::ServiceCore::new(
            Arc::new(RowEngine {
                max_context: 4096,
                alive: Some(true),
            }),
            text::ByteTokenizer,
            Box::new(qwen::Qwen::new()),
            "qwen4",
            None,
        )
    };
    let parser = config::build_parser();
    // The default launch: zeros and unsets, and the service keeps them.
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    let pricing = launch_pricing_of(&settings[0].args);
    assert_eq!(pricing.cost_in, 0.0);
    assert_eq!(pricing.cost_out, 0.0);
    assert_eq!(pricing.cost_cache_write, None);
    assert_eq!(pricing.cost_cache_hit, None);
    let mut core = new_core();
    apply_launch_pricing(&mut core, &pricing);
    assert_eq!(core.cost_input_per_million, 0.0);
    assert_eq!(core.cost_cache_write_per_million, None);
    // The words set the prices, and they reach the service.
    let cli = words(&[
        "--cost-in",
        "3.5",
        "--cost-out",
        "7.25",
        "--cost-cache-write",
        "0.5",
        "--cost-cache-hit",
        "0.1",
    ]);
    let settings = config::model_settings(&parser, &cli, None, None).expect("settings");
    let pricing = launch_pricing_of(&settings[0].args);
    assert_eq!(pricing.cost_in, 3.5);
    assert_eq!(pricing.cost_out, 7.25);
    assert_eq!(pricing.cost_cache_write, Some(0.5));
    assert_eq!(pricing.cost_cache_hit, Some(0.1));
    let mut core = new_core();
    apply_launch_pricing(&mut core, &pricing);
    assert_eq!(core.cost_input_per_million, 3.5);
    assert_eq!(core.cost_output_per_million, 7.25);
    assert_eq!(core.cost_cache_write_per_million, Some(0.5));
    assert_eq!(core.cost_cache_hit_per_million, Some(0.1));
}

/// server.py:644 over the namespace's value: the configured session-header extras, stripped
/// and lowercased; an absent or blank value reads as none, as `(a.session_headers or "")` does.
#[test]
fn the_session_headers_read_the_comma_separated_names() {
    assert!(session_headers_of(None).is_empty());
    assert!(session_headers_of(Some(&json!(""))).is_empty());
    assert!(session_headers_of(Some(&json!(" , "))).is_empty());
    assert_eq!(
        session_headers_of(Some(&json!(" X-Flow ,x-session-id,," ))),
        words(&["x-flow", "x-session-id"])
    );
    // The parsed namespace carries the table's default (""), which reads as none.
    let parser = config::build_parser();
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    assert!(session_headers_of(settings[0].args.get("session_headers")).is_empty());
}

/// server.py:609-616: the image sources' refusal and the empty-start default. Python refuses
/// `--image-url-host`/`--image-dir` when every model's vision is off and there is no mock
/// engine; a start that names none carries the empty `ImageSources`.
#[test]
fn the_image_sources_refusal_and_default_follow_python() {
    let hosts = words(&["example.com"]);
    let dirs = words(&["/imgs"]);
    assert!(image_sources_refusal(&hosts, &[], false, true), "vision off, no mock: refused");
    assert!(image_sources_refusal(&[], &dirs, false, true));
    assert!(!image_sources_refusal(&hosts, &dirs, true, true), "a mock engine stands in");
    assert!(!image_sources_refusal(&hosts, &dirs, false, false), "a model's vision is on");
    assert!(!image_sources_refusal(&[], &[], false, true), "nothing named: nothing to refuse");
    // The namespace's append values read as plain lists; an absent one reads as none.
    assert_eq!(string_list_of(None), Vec::<String>::new());
    assert_eq!(string_list_of(Some(&json!(["a", "b"]))), words(&["a", "b"]));
    let empty = image_source::image_sources_of(&[], &[], false).expect("empty names parse");
    assert!(empty.url_hosts.is_empty() && empty.dirs.is_empty() && !empty.remote_only);
    // A named directory must exist, as Python's check does.
    let parsed =
        image_source::image_sources_of(&["example.com"], &["/tmp"], true).expect("parse");
    assert_eq!(parsed.url_hosts.len(), 1);
    assert_eq!(parsed.dirs, words(&["/tmp"]));
    assert!(parsed.remote_only);
    // The refusal reads every model's vision off its own namespace, the table default "off".
    let parser = config::build_parser();
    let settings = config::model_settings(&parser, &[], None, None).expect("settings");
    let all_off = settings
        .iter()
        .all(|s| s.args.get("vision").and_then(Value::as_str).unwrap_or("off") == "off");
    assert!(all_off, "the default namespace has vision off");
    let settings = config::model_settings(
        &parser,
        &words(&["--vision", "dynamic"]),
        None,
        None,
    )
    .expect("settings");
    let all_off = settings
        .iter()
        .all(|s| s.args.get("vision").and_then(Value::as_str).unwrap_or("off") == "off");
    assert!(!all_off, "--vision dynamic turns image input on");
}

/// server.py:653-654: the `--host`/`--port` words `--listen-fd` leaves unused — a word that
/// differs from the table default and from the socket's own address.
#[test]
fn the_ignored_listen_flags_name_only_what_the_socket_replaces() {
    assert!(ignored_listen_flags("127.0.0.1", 8080, "10.0.0.5", 9090).is_empty());
    assert_eq!(
        ignored_listen_flags("0.0.0.0", 8080, "10.0.0.5", 9090),
        words(&["--host 0.0.0.0"])
    );
    assert!(
        ignored_listen_flags("127.0.0.1", 9090, "10.0.0.5", 9090).is_empty(),
        "the port matches the socket"
    );
    assert_eq!(
        ignored_listen_flags("0.0.0.0", 9090, "10.0.0.5", 8080),
        words(&["--host 0.0.0.0", "--port 9090"])
    );
}

/// handler.py:942-965 over a real descriptor: a listening TCP socket is adopted with its own
/// address, a descriptor that is not one is refused, never assumed.
#[test]
fn the_listen_fd_socket_is_adopted_with_its_own_address() {
    use std::os::fd::{AsRawFd, IntoRawFd};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("an ephemeral port binds");
    let expected = listener.local_addr().unwrap();
    let fd = listener.into_raw_fd();
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        assert!(flags >= 0);
        assert_eq!(libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC), 0);
    }
    let adopted = listen_socket(fd as i64).expect("a listening socket is adopted");
    assert_eq!(adopted.local_addr().unwrap(), expected);
    let cloexec = unsafe { libc::fcntl(adopted.as_raw_fd(), libc::F_GETFD) };
    assert_ne!(cloexec & libc::FD_CLOEXEC, 0, "listen_socket sets FD_CLOEXEC");
    // A descriptor that holds something else — a plain file — is refused.
    let file = std::fs::File::open("/dev/null").expect("/dev/null opens");
    assert!(listen_socket(file.into_raw_fd() as i64).is_err());
    assert!(listen_socket(-1).is_err());
    // A socket that is not listening — a connected stream — is refused too. The Err path
    // never takes the descriptor, so the stream keeps owning it.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").expect("binds");
    let client = std::net::TcpStream::connect(probe.local_addr().unwrap()).expect("connects");
    let (_accepted, _) = probe.accept().expect("the handshake completes");
    assert!(
        listen_socket(client.as_raw_fd() as i64).is_err(),
        "a connected stream is not a listening socket"
    );
}

/// server.py:422: `vision.cache_limit = a.vision_cache_mib << 20` — the table's default 1024
/// is what the encoder's own default already holds.
#[test]
fn the_vision_cache_limit_shifts_the_mib_budget() {
    assert_eq!(vision_cache_limit(1024), vision::VISION_CACHE_BYTES);
    assert_eq!(vision_cache_limit(0), 0);
    assert_eq!(vision_cache_limit(1), 1024 * 1024);
    assert_eq!(vision_cache_limit(-5), 0, "a negative budget is clamped, as the parser refuses it");
}

/// server.py:96-100: the grammar item's origin — the command line's or the config file's words,
/// matched exactly; None when neither set it, and the line then shows no grammar item.
#[test]
fn grammar_entry_names_the_origin_the_grammar_flag_came_from() {
    assert_eq!(
        grammar_entry_of(true, &words(&["--grammar"]), &[]),
        Some((true, "cli".to_string()))
    );
    // The command line wins when both name it, and --no-grammar is its own word.
    assert_eq!(
        grammar_entry_of(false, &words(&["--no-grammar"]), &words(&["--grammar"])),
        Some((false, "cli".to_string()))
    );
    assert_eq!(
        grammar_entry_of(true, &[], &words(&["--no-grammar"])),
        Some((true, "config".to_string()))
    );
    // An exact word only: "--grammar=on" is not "--grammar", and an unrelated word says nothing.
    assert_eq!(grammar_entry_of(true, &words(&["--grammar=on"]), &[]), None);
    assert_eq!(
        grammar_entry_of(true, &words(&["--gpu", "0"]), &words(&["--gpu", "0"])),
        None
    );
}

/// server.py:407: the shown items are the model's less the ones every model shares.
#[test]
fn the_banner_shown_drops_the_shared_items() {
    assert_eq!(
        banner_shown(&words(&["a", "b", "c"]), &words(&["b"])),
        words(&["a", "c"])
    );
    assert_eq!(banner_shown(&words(&["a"]), &[]), words(&["a"]));
    assert_eq!(banner_shown(&[], &words(&["a"])), Vec::<String>::new());
}

/// server.py:755-756: the shared items need several models, and only the ones all of them carry.
#[test]
fn the_shared_items_are_the_ones_every_model_carries() {
    assert_eq!(shared_items_of(&[words(&["a", "b"])]), Vec::<String>::new());
    assert_eq!(
        shared_items_of(&[words(&["a", "b"]), words(&["b", "c"])]),
        words(&["b"])
    );
    assert_eq!(
        shared_items_of(&[words(&["a"]), words(&["b"])]),
        Vec::<String>::new()
    );
}

/// server.py:754: every name padded to the longest column plus one.
#[test]
fn the_banner_width_is_the_longest_name_plus_one() {
    assert_eq!(banner_width_of(&words(&["qwen4", "abc"])), 6);
    assert_eq!(banner_width_of(&words(&["one"])), 4);
    assert_eq!(banner_width_of(&[]), 1);
}

/// server.py:291-292: the skipped top-level settings' start lines, under the engine label.
#[test]
fn the_start_lines_name_the_skipped_top_level_flags() {
    assert_eq!(
        banner_start_lines(&words(&["--gpu-plan"])),
        vec![console::tagged(
            "engine",
            "gpu-plan from the top level: this model has no such flag, skipped"
        )]
    );
    assert_eq!(banner_start_lines(&[]), Vec::<String>::new());
}

/// The vision item the banner shows (server.py:408): where the encoder runs, read off the
/// model's own vision setting — a numbered sidecar's card, the dynamic first card, or cpu.
#[test]
fn the_banner_vision_item_reads_the_models_vision_setting() {
    let mut model = config::ConfiguredModel {
        pack: "/srv/q.basalt".into(),
        model_name: "qwen4".to_string(),
        gpu: None,
        vision: None,
        engine_entries: Map::new(),
        sampling: Map::new(),
    };
    // No setting, or "off": no encoder, no item.
    assert_eq!(banner_vision_of(&model), None);
    model.vision = Some("off".to_string());
    assert_eq!(banner_vision_of(&model), None);
    model.vision = Some("dynamic".to_string());
    assert_eq!(banner_vision_of(&model), Some(json!({ "mode": "dynamic" })));
    model.vision = Some("2".to_string());
    assert_eq!(banner_vision_of(&model), Some(json!({ "mode": 2 })));
    // The item itself, over the model's gpu setting as the card list.
    model.gpu = Some("0,1".to_string());
    model.vision = Some("dynamic".to_string());
    assert_eq!(
        vision::vision_item(banner_vision_of(&model).as_ref(), &json!({ "gpu": model.gpu }))
            .as_deref(),
        Some("vision=gpu0")
    );
    model.vision = Some("2".to_string());
    assert_eq!(
        vision::vision_item(banner_vision_of(&model).as_ref(), &json!({ "gpu": model.gpu }))
            .as_deref(),
        Some("vision=gpu2")
    );
    model.vision = Some("cpu".to_string());
    assert_eq!(
        vision::vision_item(banner_vision_of(&model).as_ref(), &json!({ "gpu": model.gpu }))
            .as_deref(),
        Some("vision=cpu")
    );
}

/// The `--model`/`--alias` refusal `model_settings` keeps: a config file and either word
/// together is refused before the file is read (config.rs:4274-4284).
#[test]
fn model_and_alias_are_refused_when_a_config_file_is_given() {
    let parser = config::build_parser();
    let error = config::model_settings(
        &parser,
        &words(&["--config", "x.json", "--model", "m.basalt"]),
        None,
        None,
    )
    .expect_err("--model with a config file is refused");
    assert!(
        error.contains("--model is not supported when using a config file"),
        "{error}"
    );
    let error = config::model_settings(
        &parser,
        &words(&["--config", "x.json", "--alias", "q", "--model", "m.basalt"]),
        None,
        None,
    )
    .expect_err("--alias and --model together are refused");
    assert!(
        error.contains("--model and --alias are not supported when using a config file"),
        "{error}"
    );
}

/// A `MakeWriter` that collects everything written to it, so a test can assert on
/// what the installed subscriber actually emitted.
#[derive(Clone)]
struct CaptureWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CaptureWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CaptureWriter {
    type Writer = CaptureWriter;
    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

/// Item 5: with `RUST_LOG` unset the server must still show INFO, so its operational
/// `tracing::info!` messages (engine start, "ready: http://…") are visible. Bare
/// `fmt::init()` defaults to ERROR only and dropped them.
#[test]
fn the_default_log_filter_lets_info_events_through() {
    let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let writer = CaptureWriter(std::sync::Arc::clone(&buf));
    let subscriber = tracing_subscriber::fmt::Subscriber::builder()
        .with_writer(writer.clone())
        .with_ansi(false)
        .with_env_filter(log_filter_from(None))
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("the ready marker");
    });
    let out = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
    assert!(
        out.contains("the ready marker"),
        "an INFO event must reach the output under the default (RUST_LOG unset) \
             filter; fmt::init()'s ERROR-only default dropped it. Got: {out:?}"
    );
}

/// Item 5 (other half): an explicit `RUST_LOG` is still honoured — at `warn`, INFO is
/// dropped and WARN is kept.
#[test]
fn an_explicit_rust_log_level_is_respected() {
    let buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let writer = CaptureWriter(std::sync::Arc::clone(&buf));
    let subscriber = tracing_subscriber::fmt::Subscriber::builder()
        .with_writer(writer.clone())
        .with_ansi(false)
        .with_env_filter(log_filter_from(Some("warn")))
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("the dropped marker");
        tracing::warn!("the kept marker");
    });
    let out = String::from_utf8_lossy(&buf.lock().unwrap()).into_owned();
    assert!(
        !out.contains("the dropped marker"),
        "INFO should be dropped when RUST_LOG=warn; got: {out:?}"
    );
    assert!(
        out.contains("the kept marker"),
        "WARN should pass when RUST_LOG=warn; got: {out:?}"
    );
}

/// **Review items 2 and 3: the server answers while its models are still starting.** The
/// socket used to open only after every engine had reached READY, so a client that connected
/// during a slow multi-model boot got a refused connection and `/health` — the route that
/// exists to report a load in progress — could never be reached. The router now exists empty
/// with a registry attached, so the start's progress is reportable and `/health` answers from
/// the first moment the port is open.
#[tokio::test]
async fn the_server_answers_before_any_engine_has_started() {
    // The router as main() builds it: no services, the config's slots attached.
    let router = router::Router::new(Vec::new(), router::RouterConfig::default())
        .expect("an empty router builds");
    let registry = Arc::new(startup::Registry::new(vec![(
        "m".to_string(),
        "m.basalt".to_string(),
        None,
    )]));
    router.attach_registry(Arc::clone(&registry));
    assert!(
        router.registering(),
        "the server reports itself as still registering"
    );
    let text = router.starting_text();
    assert!(
        text.contains("0 of 1"),
        "the start's progress names the one model still to come; got {text:?}"
    );

    // A served state over that router, with no engine behind it — the state a request meets
    // during the boot.
    let state = Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: vec![ModelInfo {
            name: "m".to_string(),
        }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: Arc::clone(&router),
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    });
    let (status, body, _) = routed(state.clone(), "GET", "/health").await;
    assert_eq!(
        status,
        200,
        "/health answers while the engine is still loading; got {body}"
    );
    assert_eq!(body["loaded"], json!(false), "nothing is loaded yet");
    // The model list comes from the config's slots, so it is already there.
    let (status, models, _) = routed(state, "GET", "/v1/models").await;
    assert_eq!(status, 200, "the model list answers during the boot");
    assert_eq!(
        models["data"].as_array().map(|rows| rows.len()).unwrap_or(0),
        1,
        "the configured model is listed before its engine starts; got {models}"
    );

    // Once the start is over the server stops reporting itself as registering.
    registry.finish();
    assert!(!router.registering(), "the registration is finished");
}

/// An empty router — these test states carry no models, so there are no services to route.
fn empty_router() -> Arc<router::Router> {
    router::Router::new(Vec::new(), router::RouterConfig::default())
        .expect("an empty router builds")
}

fn state_with(models: Vec<ModelInfo>) -> Arc<AppState> {
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models,
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: empty_router(),
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// logs.py's `stream_logs` refusals, through the real router: a bad query is a 400 carrying the
/// validation message, and a ring with all [`logbuf::LOG_STREAM_SLOTS`] slots busy answers the
/// next stream a 503.
#[tokio::test]
async fn the_log_stream_route_refuses_a_bad_query_and_a_full_ring() {
    let state = state_with(vec![]);
    let (status, body, _) = routed(state.clone(), "GET", "/api/logs/stream?limit=0").await;
    assert_eq!(status, 400);
    assert_eq!(
        body,
        json!({"error": {"message": "after must be non-negative; limit must be 1..500"}})
    );

    let mut permits = Vec::new();
    for _ in 0..logbuf::LOG_STREAM_SLOTS {
        permits.push(state.logs.try_acquire_client().expect("a stream slot is free"));
    }
    let (status, body, _) = routed(state.clone(), "GET", "/api/logs/stream").await;
    assert_eq!(status, 503);
    assert_eq!(body, json!({"error": {"message": "Too many log streams (maximum 8)"}}));
    drop(permits);
}

/// The log-stream producer: the ring's current window goes out as the first frame, a line added
/// later reaches the next, and the producer ends once the client is gone. Python's `stream_logs`
/// loop — its 200 ms poll is real-time here; the frame contents are the snapshot serialisation
/// test's concern.
#[tokio::test]
async fn the_log_stream_producer_frames_the_ring_and_stops_on_disconnect() {
    let logs = Arc::new(logbuf::LogBuffer::new());
    logs.add("srv", "first line");
    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let permit = logs.try_acquire_client().expect("a stream slot");
    let producer_logs = logs.clone();
    let producer = tokio::spawn(run_log_stream(producer_logs, permit, None, 500, None, tx));

    let first = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .expect("the initial frame arrives")
        .expect("the producer sends it");
    assert!(first.is_ok());

    logs.add("srv", "second line");
    let second = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .expect("a frame for the new line arrives")
        .expect("the producer sends it");
    assert!(second.is_ok());

    // The client is gone; a later line makes the producer's next send fail, which ends it.
    drop(rx);
    logs.add("srv", "a line no one reads");
    tokio::time::timeout(std::time::Duration::from_secs(2), producer)
        .await
        .expect("the producer ends when the client is gone")
        .expect("the producer task joins cleanly");
}

/// ui_state.py's `stream_state` refusal, through the real router: a publisher with all
/// [`ui_state::STATE_STREAM_SLOTS`] slots busy answers the next stream a 503.
#[tokio::test]
async fn the_state_stream_route_refuses_a_full_publisher() {
    let state = state_with(vec![]);
    let router = state.router.clone();
    let ui_state = state
        .ui_state
        .get_or_init(|| Arc::new(ui_state::UIState::new(router)))
        .clone();
    let mut permits = Vec::new();
    for _ in 0..ui_state::STATE_STREAM_SLOTS {
        permits.push(ui_state.try_acquire_client().expect("a stream slot is free"));
    }
    let (status, body, _) = routed(state.clone(), "GET", "/api/state/stream").await;
    assert_eq!(status, 503);
    assert_eq!(body, json!({"error": {"message": "Too many UI streams (maximum 8)"}}));
    drop(permits);
}

/// The state-stream producer: the publisher's first frame goes out, and the producer ends once
/// the client is gone. Python's `stream_state` loop — its 1 s publish period is real-time here;
/// the frame contents are the publisher's concern.
#[tokio::test]
async fn the_state_stream_producer_frames_and_stops_on_disconnect() {
    let ui_state = Arc::new(ui_state::UIState::new(empty_router()));
    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let permit = ui_state.try_acquire_client().expect("a stream slot");
    let producer_ui = ui_state.clone();
    let producer = tokio::spawn(run_state_stream(producer_ui, permit, tx));

    let first = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .expect("the first frame arrives")
        .expect("the producer sends it");
    assert!(first.is_ok());

    // The client is gone; the producer's next send fails, which ends it. The publisher
    // republishes every second, so the producer notices within that window.
    drop(rx);
    tokio::time::timeout(std::time::Duration::from_secs(3), producer)
        .await
        .expect("the producer ends when the client is gone")
        .expect("the producer task joins cleanly");
}

/// The same, with an API key and a CORS origin set — the configuration the auth and preflight
/// tests below exercise.
fn state_with_access(api_key: &str, cors_origin: &str) -> Arc<AppState> {
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: Vec::new(),
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: empty_router(),
        grammar: GrammarOptions::default(),
        api_key: api_key.to_string(),
        cors_origins: vec![cors_origin.to_string()],
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// handler.py's `/health`: the shown model's real state. A loaded engine reads `loaded: true`
/// with its own model and context (review item 4 — the old code hardcoded these from the
/// configured model list, not from the service).
#[tokio::test]
async fn health_reports_loaded_model() {
    let state = state_with_service(
        "qwen4",
        Arc::new(RowEngine {
            max_context: 262144,
            alive: Some(true),
        }),
    );
    let (status, body, _) = routed(state, "GET", "/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["loaded"], true);
    assert_eq!(body["loading"], false);
    assert_eq!(body["model"], "qwen4");
    assert_eq!(body["max_context"], 262144);
}

/// Item 4's core regression: a model whose engine has ended reads `loaded: false`. The old code
/// hardcoded `loaded: true` whenever a model was configured, so a dead engine still read loaded.
#[tokio::test]
async fn health_reports_not_loaded_when_the_engine_is_dead() {
    let state = state_with_service(
        "qwen4",
        Arc::new(RowEngine {
            max_context: 262144,
            alive: Some(false),
        }),
    );
    let (status, body, _) = routed(state, "GET", "/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["loaded"], false);
    assert_eq!(body["model"], "qwen4");
}

/// Item 4's other half: a load under way reads `loading: true`. The old code hardcoded
/// `loading: false`.
#[tokio::test]
async fn health_reports_loading_while_a_load_runs() {
    let mut core = service_core::ServiceCore::new(
        Arc::new(RowEngine {
            max_context: 4096,
            alive: Some(true),
        }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        "qwen4",
        None,
    );
    core.loading = true;
    let state = state_from_unit(service_unit::ServiceUnit::new(core, None));
    let (status, body, _) = routed(state, "GET", "/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["loading"], true);
    assert_eq!(body["model"], "qwen4");
}

/// With no service shown — nothing configured, nothing registered — health reads nothing loaded.
#[tokio::test]
async fn health_reports_unloaded_when_no_models() {
    let (status, body, _) = routed(state_with(Vec::new()), "GET", "/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "ok");
    assert_eq!(body["loaded"], false);
    assert_eq!(body["loading"], false);
    assert_eq!(body["model"], Value::Null);
}

/// handler.py:517-524: `--health-loading 503` answers the load a 503 with the progress and
/// the message the web page reads, instead of the 200 the default answers. The flag is
/// server.py:627's `shared.health_loading_503`; without it the same load reads 200.
#[tokio::test]
async fn health_answers_503_while_loading_when_the_flag_says() {
    let loading_state = |kind: service_core::LoadKind| {
        let mut core = service_core::ServiceCore::new(
            Arc::new(RowEngine {
                max_context: 4096,
                alive: Some(true),
            }),
            text::ByteTokenizer,
            Box::new(qwen::Qwen::new()),
            "qwen4",
            None,
        );
        core.loading = true;
        core.load_kind = kind;
        let mut state = state_from_unit(service_unit::ServiceUnit::new(core, None));
        Arc::get_mut(&mut state).unwrap().health_loading_503 = true;
        state
    };
    // The 200 default: a load under way reads `loading: true` with status ok (the test above).
    let state = state_from_unit(service_unit::ServiceUnit::new(
        {
            let mut core = service_core::ServiceCore::new(
                Arc::new(RowEngine {
                    max_context: 4096,
                    alive: Some(true),
                }),
                text::ByteTokenizer,
                Box::new(qwen::Qwen::new()),
                "qwen4",
                None,
            );
            core.loading = true;
            core
        },
        None,
    ));
    let (status, body, _) = routed(state.clone(), "GET", "/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["loading"], true);

    // The flag: 503, the load's shape, the message for a weights load, and the Retry-After
    // (startup.py:16's 5 seconds). No engine progress to report: progress reads null.
    let (status, body, headers) = routed(loading_state(service_core::LoadKind::Weights), "GET", "/health").await;
    assert_eq!(status, 503);
    assert_eq!(body["status"], "loading");
    assert_eq!(body["message"], "loading the model's weights");
    assert_eq!(body["progress"], Value::Null);
    assert_eq!(body["loading"], true);
    assert_eq!(headers.get("retry-after").and_then(|v| v.to_str().ok()), Some("5"));

    // A wake reads its own message (handler.py:519-520's map).
    let (_, body, _) =
        routed(loading_state(service_core::LoadKind::Wake), "GET", "/health").await;
    assert_eq!(body["message"], "waking the model");
}

/// server.py:685-686: the Router's flags come off the namespace, at the table's defaults
/// when nothing is given. `--max-running` is a per-model entry flag with its readers in
/// later phases, so it is not one of these.
#[test]
fn the_router_config_reads_the_namespace() {
    let parser = config::build_parser();
    let defaults = config::model_settings(&parser, &[], None, None).expect("settings");
    let base = router_config_of(&defaults[0].args);
    assert_eq!(base.max_loaded, 1, "the table's default");
    assert_eq!(base.max_queue, 0, "0: no limit");
    assert_eq!(base.queue_timeout, 0.0, "0: no limit");
    assert!(!base.pool_spread);
    assert_eq!(base.cache_mib, 0, "the cache lands later, by set_cache (server.py:812-813)");

    let given = config::model_settings(
        &parser,
        &words(&[
            "--max-loaded-models", "3",
            "--max-queue", "7",
            "--queue-timeout", "2.5",
            "--pool-spread",
        ]),
        None,
        None,
    )
    .expect("settings");
    let cfg = router_config_of(&given[0].args);
    assert_eq!(cfg.max_loaded, 3);
    assert_eq!(cfg.max_queue, 7);
    assert_eq!(cfg.queue_timeout, 2.5);
    assert!(cfg.pool_spread);
}

/// handler.py's `_logs`: GET /api/logs answers the newest ring lines after a cursor, and the
/// newest id. The ring is the server's log buffer; `after` pages forward, `limit` caps the
/// page to the newest lines, and an absent or non-number cursor reads as the lenient default.
#[tokio::test]
async fn the_logs_route_answers_the_ring_window() {
    let state = state_with(Vec::new());
    state.logs.add("srv", "first");
    state.logs.add("srv", "second");
    state.logs.add("srv", "third");
    // No cursor: the whole ring, and its newest id.
    let (status, body, _) = routed(state.clone(), "GET", "/api/logs").await;
    assert_eq!(status, 200);
    assert_eq!(body["last"], 3);
    let lines = body["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 3);
    assert_eq!(lines[0]["id"], json!(1));
    assert_eq!(lines[0]["src"], json!("srv"));
    assert_eq!(lines[0]["msg"], json!("first"));
    // A cursor pages forward: only the lines above it.
    let (_, body, _) = routed(state.clone(), "GET", "/api/logs?after=1").await;
    assert_eq!(body["last"], 3);
    let lines = body["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["msg"], json!("second"));
    // A limit caps the page to the newest lines.
    let (_, body, _) = routed(state.clone(), "GET", "/api/logs?limit=2").await;
    let lines = body["lines"].as_array().unwrap();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["msg"], json!("second"));
    assert_eq!(lines[1]["msg"], json!("third"));
}

/// A scripted engine for the router-backed states below: the facts the model row reads.
struct RowEngine {
    max_context: u64,
    alive: Option<bool>,
}
impl service_core::EngineFacts for RowEngine {
    fn max_context(&self) -> u64 {
        self.max_context
    }
    fn alive(&self) -> Option<bool> {
        self.alive
    }
}

/// A state with one real service named `name` behind `engine`, so the model routes have a row.
fn state_with_service(name: &str, engine: Arc<dyn service_core::EngineFacts>) -> Arc<AppState> {
    state_with_service_totals(name, engine, None)
}

/// The same, with the service's totals file at `totals_path` — the console's costing routes
/// set the prices and reset the window on it.
fn state_with_service_totals(
    name: &str,
    engine: Arc<dyn service_core::EngineFacts>,
    totals_path: Option<PathBuf>,
) -> Arc<AppState> {
    let mut core = service_core::ServiceCore::new(
        engine,
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        None,
    );
    core.totals_path = totals_path;
    let unit = service_unit::ServiceUnit::new(core, None);
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: Vec::new(),
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// handler.py's `/v1/models` (and its `/models` alias): the router's rows under both keys,
/// each the service's `model_entry` — the OpenAI model object with its load status, the
/// context as `meta.n_ctx` and `context_length` (test_live_usage.py's
/// test_model_discovery_and_props, down to the facts these states carry).
#[tokio::test]
async fn the_models_list_answers_the_router_rows() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    for path in ["/v1/models", "/models"] {
        let (status, body, _) = routed(state.clone(), "GET", path).await;
        assert_eq!(status, 200, "{path}");
        assert_eq!(body["object"], "list");
        let rows = body["data"].as_array().unwrap();
        assert_eq!(rows.len(), 1, "{path}");
        assert_eq!(rows[0]["id"], "basalt");
        assert_eq!(rows[0]["object"], "model");
        assert_eq!(rows[0]["status"]["value"], "loaded");
        assert_eq!(rows[0]["meta"]["n_ctx"], 4096);
        assert_eq!(rows[0]["context_length"], 4096);
        // "models" carries the same rows the newer Codex builds decode.
        assert_eq!(body["models"], body["data"]);
    }
    // A trailing slash reads the list, as Python's dispatch does after normalising the target.
    let (status, body, _) = routed(state, "GET", "/v1/models/").await;
    assert_eq!(status, 200);
    assert_eq!(body["object"], "list");
}

/// A `VisionEngine` whose only job is to answer `video_state` — the encoder's video
/// capability, as `--vision dynamic` reads it from the engine's start lines (the mock
/// service_core.rs's `VideoOnEngine` is).
struct PropsVisionEngine {
    state: &'static str,
}

impl vision::VisionEngine for PropsVisionEngine {
    fn encode_images(
        &mut self,
        _jobs: &[(std::path::PathBuf, std::path::PathBuf)],
        _register: bool,
    ) -> Result<Vec<String>, String> {
        Ok(Vec::new())
    }
    fn encode_video(
        &mut self,
        _video: &std::path::Path,
        _out: &std::path::Path,
        _words: &str,
    ) -> Result<String, String> {
        Ok(String::new())
    }
    fn video_state(&self) -> Option<String> {
        Some(self.state.to_string())
    }
}

/// The router-backed state of one service unit — the shape production builds.
fn state_from_unit(unit: service_unit::ServiceUnit<text::ByteTokenizer>) -> Arc<AppState> {
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: Vec::new(),
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// **Review item 8: the model cache's plan.** Python's `model_cache_plan` (server.py:542-560)
/// turns the budget, the models' own `--ram-reserve-mib` and the machine's RAM into the cache
/// and the RAM floor. The router carried `RouterConfig::default()` — `cache_mib: 0` — so in
/// production the cache never existed, `has_cache()` was false and the park guard never started.
#[test]
fn the_model_cache_plan_floors_under_the_highest_reserve() {
    // Off: no cache, no floor.
    assert_eq!(model_cache_plan(0, &[Some(4096)], Some(32_768)), Ok((0, 0)));
    // The floor is the highest reserve of any model plus the margin, so the cache ends a parked
    // model before the engines' own RAM guard acts.
    assert_eq!(
        model_cache_plan(8192, &[Some(1024), Some(4096), Some(2048)], Some(32_768)),
        Ok((8192, 4096 + RAM_FLOOR_BEAT_MIB)),
        "the highest reserve sets the floor"
    );
    // A model whose engine sets no reserve is assumed to keep the default one.
    assert_eq!(
        model_cache_plan(8192, &[Some(512), None], Some(32_768)),
        Ok((8192, RAM_RESERVE_DEFAULT_MIB + RAM_FLOOR_BEAT_MIB)),
        "a missing reserve falls back to the default"
    );
    // A machine whose total is unknown is not checked against.
    assert_eq!(
        model_cache_plan(1_000_000, &[Some(1024)], None),
        Ok((1_000_000, 1024 + RAM_FLOOR_BEAT_MIB)),
        "an unknown total refuses nothing"
    );
}

/// A budget the machine cannot park refuses the start, naming the numbers (server.py:555-557).
#[test]
fn a_model_cache_bigger_than_the_machine_can_park_refuses_the_start() {
    let err = model_cache_plan(30_000, &[Some(2048)], Some(32_768)).unwrap_err();
    assert_eq!(
        err,
        "--model-cache-mib 30000 is more than this machine can park: 32768 MiB of RAM, 3072 MiB \
             of it kept free (ram-reserve-mib 2048)",
        "the refusal names the budget, the RAM, the floor and the reserve"
    );
    // Exactly the room available is enough; one MiB over is not.
    assert_eq!(
        model_cache_plan(32_768 - 3072, &[Some(2048)], Some(32_768)),
        Ok((29_696, 3072))
    );
}

/// The `--ram-reserve-mib` the floor reads comes off each engine's own command line
/// (server.py:554).
#[test]
fn the_ram_reserve_is_read_off_each_engine_command_line() {
    assert_eq!(
        ram_reserve_of(&["--serve".to_string(), "--ram-reserve-mib".to_string(), "3072".to_string()]),
        Some(3072)
    );
    assert_eq!(
        ram_reserve_of(&["--serve".to_string(), "--ctx-size".to_string(), "4096".to_string()]),
        None,
        "an engine that sets no reserve has none"
    );
    // A trailing flag with no value, and a value that is not a number, are both "none".
    assert_eq!(ram_reserve_of(&["--ram-reserve-mib".to_string()]), None);
    assert_eq!(
        ram_reserve_of(&["--ram-reserve-mib".to_string(), "many".to_string()]),
        None
    );
}

/// **Review item 6: a model's `sampling` block reaches the requests it serves.** The whole
/// defaults machinery existed here — `ServiceCore::new` takes them, `with_defaults` applies them,
/// and the `/props` route reports them — but the start passed `None`, so the map was always empty
/// and `with_defaults` returned the request untouched. Python builds them at server.py:404 from
/// the entry's `sampling` block. This drives the same function the start calls and then the
/// service it feeds.
#[test]
fn a_models_sampling_block_becomes_the_generation_defaults_it_serves() {
    let config = config::from_text(
        r#"{ "models": [ { "model": "/srv/q.basalt",
                              "sampling": { "temperature": 0.7, "top_k": 40, "seed": 5,
                                            "repetition_penalty": 1.1 } } ] }"#,
        std::path::Path::new("/srv"),
    )
    .expect("the config parses");
    let model = &config.models[0];
    let defaults = sampling_defaults_for(model, &Map::new());
    let expected: Map<String, Value> = serde_json::from_value(json!({
        "temperature": 0.7, "top_k": 40, "seed": 5, "repetition_penalty": 1.1
    }))
    .expect("the expected defaults are an object");
    assert_eq!(
        defaults, expected,
        "the block's values become the defaults, each key checked"
    );

    let core = service_core::ServiceCore::new(
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        "q",
        Some(defaults),
    );
    // A request that leaves the fields out inherits them.
    assert_eq!(
        core.with_defaults(Some(&json!({ "max_tokens": 8 }))),
        json!({ "max_tokens": 8, "temperature": 0.7, "top_k": 40, "seed": 5,
                "repetition_penalty": 1.1 }),
        "the request's own fields win, the rest come from the model"
    );
    // A greedy request takes no default penalty (service_core.py:488-489): its own penalties
    // stay, the preset's would still move its argmax.
    assert_eq!(
        core.with_defaults(Some(&json!({ "temperature": 0 }))),
        json!({ "temperature": 0, "top_k": 40, "seed": 5 }),
        "a greedy request drops the default penalties"
    );
}

/// **Review item 6's deferred half: the launch flags override the model file.** Python's
/// server.py:404 spreads `a.sampling_launch` over the config's defaults; the Rust merge used to
/// stop at the config half, so a `--temperature` on the command line changed nothing.
#[test]
fn the_launch_flags_override_the_models_sampling_block() {
    let config = config::from_text(
        r#"{ "models": [ { "model": "/srv/q.basalt",
                              "sampling": { "temperature": 0.7, "top_k": 40 } } ] }"#,
        std::path::Path::new("/srv"),
    )
    .expect("the config parses");
    let model = &config.models[0];
    let launch: Map<String, Value> =
        serde_json::from_value(json!({ "temperature": 0.9, "seed": 5 })).expect("an object");
    let defaults = sampling_defaults_for(model, &launch);
    assert_eq!(
        defaults,
        serde_json::from_value(json!({
            "temperature": 0.9, "top_k": 40, "seed": 5
        }))
        .expect("the expected defaults are an object"),
        "the launch flags win over the model file; its other keys survive"
    );
}

/// The command line's sampling flags reach the service's defaults through the namespace:
/// `model_settings` builds each model's `sampling_launch` (config.py:408) and the start merges
/// it over the model file's block (server.py:404). `--top-k 0` is the no-cut value and must
/// survive the merge as 0 — it is a setting, not an absence.
#[test]
fn a_command_line_sampling_flag_reaches_the_defaults_through_the_namespace() {
    let text = r#"{ "models": [ { "model": "/srv/q.basalt",
                                     "sampling": { "temperature": 0.7, "top_k": 40 } } ] }"#;
    let parser = config::build_parser();
    let settings = config::model_settings(
        &parser,
        &words(&["--config", "/srv/basalt.json", "--temperature", "0.9", "--top-k", "0"]),
        None,
        Some(text),
    )
    .expect("the settings parse");
    let launch = settings[0]
        .args
        .get("sampling_launch")
        .and_then(Value::as_object)
        .cloned()
        .expect("the namespace carries the launch flags");
    let config = config::from_text(text, std::path::Path::new("/srv")).expect("the config parses");
    let defaults = sampling_defaults_for(&config.models[0], &launch);
    assert_eq!(
        defaults,
        serde_json::from_value(json!({ "temperature": 0.9, "top_k": 0 })).expect("an object"),
        "the command line's values win over the model file's"
    );
}

// server.py:429-431: the refusal names the keys a default sets; 0 and 1 are off for tfs.
#[test]
fn more_samplers_refusal_names_the_keys_a_default_sets() {
    let on: Map<String, Value> = serde_json::from_value(json!({ "tfs": 0.5 })).expect("an object");
    let message = more_samplers_refusal(&on).expect("a default that sets tfs is refused");
    assert!(
        message.contains("tfs") && message.contains("--more-samplers on"),
        "the message names the key and the fix: {message}"
    );
    let off: Map<String, Value> =
        serde_json::from_value(json!({ "tfs": 0.0, "typical": 1.0 })).expect("an object");
    assert_eq!(more_samplers_refusal(&off), None, "0 or 1 is off for both");
    assert_eq!(more_samplers_refusal(&Map::new()), None, "nothing set refuses nothing");
}

// server.py:257-260: a refused plan names the `--kv` the model's own words requested,
// when they asked for one.
#[test]
fn the_kv_hint_names_the_models_requested_kv() {
    let words: Vec<String> =
        ["--kv", "q8_0", "--temp"].iter().map(|w| w.to_string()).collect();
    assert_eq!(kv_hint(&words), " (requested --kv q8_0)");
    let plain: Vec<String> = ["--temp"].iter().map(|w| w.to_string()).collect();
    assert_eq!(kv_hint(&plain), "", "no --kv names nothing");
    // server.py:259 reads the LAST `--kv` group (`reversed(groups)`).
    let twice: Vec<String> =
        ["--kv", "q4_0", "--kv", "q8_0"].iter().map(|w| w.to_string()).collect();
    assert_eq!(kv_hint(&twice), " (requested --kv q8_0)");
}

// server.py:278-281: the engine plan's notes and warning stage as the model's start
// lines — each note as `[server] <note>`, the warning as `[server] warning: <warning>`
// — and server.py:414 prints them with the model's other lines.
#[test]
fn the_plan_notes_and_warning_stage_as_start_lines() {
    let plan = json!({ "notes": ["placed on card 2"], "warning": "slow load" });
    assert_eq!(
        plan_note_lines(&plan),
        vec![
            "[server] placed on card 2".to_string(),
            "[server] warning: slow load".to_string()
        ]
    );
    assert_eq!(plan_note_lines(&json!({})), Vec::<String>::new());
    // server.py:280: `if plan.get("warning")` — an empty warning is falsy, stages nothing.
    assert_eq!(
        plan_note_lines(&json!({ "warning": "" })),
        Vec::<String>::new()
    );
    // server.py:278: `plan.get("notes") or []` — an empty list stages nothing.
    assert_eq!(plan_note_lines(&json!({ "notes": [] })), Vec::<String>::new());
}

// server.py:282 over :408: the cfg the vision item reads carries the engine plan's
// devices — the engine's own choice — and the model's raw `gpu` setting is only the
// fallback (the mock engine, server.py:253, resolves no plan).
#[test]
fn the_vision_item_reads_the_plan_devices_not_the_raw_setting() {
    assert_eq!(
        vision_gpu_cfg(Some(&json!(["2"])), &json!("0")),
        json!({ "gpu": ["2"] }),
        "the plan's devices replace the raw setting"
    );
    assert_eq!(vision_gpu_cfg(None, &json!("0")), json!({ "gpu": "0" }));
    assert_eq!(
        vision_gpu_cfg(Some(&Value::Null), &json!("0")),
        json!({ "gpu": "0" }),
        "a plan without devices falls back like no plan"
    );
    // The item itself, over the plan's devices: a dynamic vision model on a plan that
    // chose card 2 names gpu2, not the card the setting asked for.
    let vision = json!({ "mode": "dynamic" });
    assert_eq!(
        vision::vision_item(
            Some(&vision),
            &vision_gpu_cfg(Some(&json!(["2"])), &json!(null))
        ),
        Some("vision=gpu2".to_string())
    );
}

// server.py:432: the capability follows the engine's own flag list.
#[test]
fn the_more_samplers_capability_follows_the_engine_flag_list() {
    let none: Option<std::collections::HashSet<String>> = None;
    assert!(
        more_samplers_unsupported(&none),
        "an engine that would not run supports nothing"
    );
    let grammar_only: std::collections::HashSet<String> =
        ["--grammar".to_string()].into_iter().collect();
    assert!(
        more_samplers_unsupported(&Some(grammar_only)),
        "the flag is not in the list"
    );
    let both: std::collections::HashSet<String> = [
        "--grammar".to_string(),
        "--more-samplers".to_string(),
    ]
    .into_iter()
    .collect();
    assert!(!more_samplers_unsupported(&Some(both)), "the engine lists it");
}

/// The entry's `sampling` block is server-side: it must not become an engine flag. Before the
/// loader fix, `from_text` left it in `engine_entries` and production's `engine_args` — the
/// planned build the start runs before anything spawns — refused the whole config with
/// "engine.sampling: expected a string or number, or true/false for a switch".
#[test]
fn the_sampling_block_stays_out_of_the_engine_command() {
    let config = config::from_text(
        r#"{ "models": [ { "model": "/srv/q.basalt",
                              "sampling": { "temperature": 0.7 } } ] }"#,
        std::path::Path::new("/srv"),
    )
    .expect("the config parses");
    let model = &config.models[0];
    let args = config::engine_args(model, &Map::new()).expect("the engine command builds");
    assert!(
        !args.iter().any(|w| w == "--sampling"),
        "the block is not an engine flag: {args:?}"
    );
    assert!(
        args.iter().any(|w| w == "/srv/q.basalt"),
        "the pack path is still there: {args:?}"
    );
    assert_eq!(
        model.sampling.get("temperature"),
        Some(&json!(0.7)),
        "the block is still read as the model's defaults"
    );
}

/// A state whose one service carries the real qwen chat template, the sampling defaults
/// `test_answer_now.py` sets on `svc`, and `engine` — the `/props` shape production builds.
fn state_with_props_service(
    name: &str,
    engine: Arc<dyn service_core::EngineFacts>,
) -> Arc<AppState> {
    let core = service_core::ServiceCore::new(
        engine,
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        Some(
            json!({ "temperature": 1.0, "repetition_penalty": 1.1 })
                .as_object()
                .expect("the defaults are an object")
                .clone(),
        ),
    )
    .with_template(
        chat_template::ChatTemplate::new(include_str!("../../serve/chat_template.jinja"))
            .expect("the qwen template compiles"),
        false,
    );
    state_from_unit(service_unit::ServiceUnit::new(core, None))
}

/// test_live_usage.py's `test_model_discovery_and_props` + test_answer_now.py's
/// `test_capabilities_in_props`: the `/props` server-properties body — the generation defaults
/// under llama.cpp's spellings with `n_predict`, the template source, the modalities, the slot
/// total, the caps and the `basalt` block — down to the facts these states carry. The engine
/// carries no model file and no build, so `model_path` and `build_info` stay out exactly as
/// Python's unconfigured service leaves them out.
#[tokio::test]
async fn the_props_endpoint_answers_the_server_properties() {
    let state = state_with_props_service(
        "basalt",
        Arc::new(RowEngine {
            max_context: 262144,
            alive: Some(true),
        }),
    );
    let (status, body, _) = routed(state.clone(), "GET", "/props").await;
    assert_eq!(status, 200);
    // Python's `set(props)` assertion: the nine keys — no `model_path`, no `build_info`.
    let mut keys: Vec<&str> = body
        .as_object()
        .expect("a JSON object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "basalt",
            "chat_template",
            "chat_template_caps",
            "default_generation_settings",
            "is_sleeping",
            "modalities",
            "model_alias",
            "models_autoload",
            "total_slots"
        ]
    );
    // Python's `svc.sampling_defaults` under the `names` renames, with `n_predict`.
    assert_eq!(
        body["default_generation_settings"]["params"],
        json!({ "temperature": 1.0, "repeat_penalty": 1.1, "n_predict": -1 })
    );
    assert_eq!(body["default_generation_settings"]["n_ctx"], json!(262144));
    assert_eq!(
        body["chat_template"],
        include_str!("../../serve/chat_template.jinja")
    );
    assert_eq!(body["total_slots"], json!(1));
    assert_eq!(body["model_alias"], "basalt");
    assert_eq!(body["is_sleeping"], json!(false));
    // The mock engine has no `restart`, so the models do not autoload.
    assert_eq!(body["models_autoload"], json!(false));
    // The qwen dialect's caps, and no vision or video on a service started without image input.
    assert_eq!(
        body["chat_template_caps"],
        json!({
            "supports_tool_calls": true,
            "supports_parallel_tool_calls": true,
            "supports_reasoning_effort": true,
            "supports_system_role": true,
            "supports_preserve_reasoning": true
        })
    );
    assert_eq!(
        body["modalities"],
        json!({ "vision": false, "video": false })
    );
    // Python's `props["basalt"]` with no build: the version null and the base capabilities.
    assert_eq!(
        body["basalt"],
        json!({ "version": null, "capabilities": ["answer_now", "logprobs", "documents"] })
    );
    // The named model answers the same body; an unknown `?model=` is the 404.
    let (status, _, _) = routed(state.clone(), "GET", "/props?model=basalt").await;
    assert_eq!(status, 200);
    let (status, body, _) = routed(state, "GET", "/props?model=not-loaded").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "model not found");
}

/// test_answer_now.py's `test_capabilities_in_props` video loop: "video" rides the
/// capabilities and the `video` modality only while the encoder reads video — image input on,
/// a model that reads video (the qwen dialect's `video_pad`), and FFmpeg found.
#[tokio::test]
async fn the_props_video_capability_follows_the_encoder() {
    let base = ["answer_now", "logprobs", "documents"];
    for (encoder_state, expects_video) in [
        ("on FFmpeg 8 (test)", true),
        ("off no FFmpeg libraries found", false),
    ] {
        let mut core = service_core::ServiceCore::new(
            Arc::new(RowEngine {
                max_context: 4096,
                alive: Some(true),
            }),
            text::ByteTokenizer,
            Box::new(qwen::Qwen::new()),
            "basalt",
            None,
        )
        .with_template(
            chat_template::ChatTemplate::new(include_str!("../../serve/chat_template.jinja"))
                .expect("the qwen template compiles"),
            false,
        );
        // Python: `self.svc.vision = type("V", (), {"video_state": ...})()` — a service whose
        // encoder answers the given video state.
        let mut vision = vision::Vision::new(false);
        vision.attach(Box::new(PropsVisionEngine { state: encoder_state }));
        core.vision = Some(Arc::new(std::sync::Mutex::new(vision)));
        let app = state_from_unit(service_unit::ServiceUnit::new(core, None));
        let (status, body, _) = routed(app, "GET", "/props").await;
        assert_eq!(status, 200, "{encoder_state}");
        assert_eq!(
            body["modalities"]["vision"],
            json!(true),
            "{encoder_state}"
        );
        assert_eq!(
            body["modalities"]["video"],
            json!(expects_video),
            "{encoder_state}"
        );
        let capabilities: Vec<&str> = body["basalt"]["capabilities"]
            .as_array()
            .expect("the capabilities are an array")
            .iter()
            .map(|value| value.as_str().expect("a capability name"))
            .collect();
        // Python: `list(CAPABILITIES) + (["video"] if svc.video_on() else [])`.
        let mut expected: Vec<&str> = base.to_vec();
        if expects_video {
            expected.push("video");
        }
        assert_eq!(capabilities, expected, "{encoder_state}");
    }
}

/// test_live_usage.py's not-running 503: an engine that ended without being unloaded is not
/// running; the 503 carries the message and no error type.
#[tokio::test]
async fn the_props_endpoint_refuses_an_engine_that_is_not_running() {
    let state = state_with_props_service(
        "basalt",
        Arc::new(RowEngine {
            max_context: 4096,
            alive: Some(false),
        }),
    );
    let (status, body, _) = routed(state, "GET", "/props").await;
    assert_eq!(status, 503);
    assert_eq!(body["error"]["message"], "the engine is not running");
    assert!(body["error"].get("type").is_none());
}

/// test_openai_surface.py's test_the_models_retrieve_answers_the_one_model: the row the list
/// has for an id, answered for that id — through both the `/v1/` path and the alias.
#[tokio::test]
async fn the_models_retrieve_answers_the_one_model() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let (status, body, _) = routed(state.clone(), "GET", "/v1/models/basalt").await;
    assert_eq!(status, 200);
    assert_eq!(body["id"], "basalt");
    assert_eq!(body["object"], "model");
    let (status, body, _) = routed(state, "GET", "/models/basalt").await;
    assert_eq!(status, 200);
    assert_eq!(body["id"], "basalt");
}

/// test_openai_surface.py's test_an_unknown_model_retrieve_is_openais_not_found.
#[tokio::test]
async fn an_unknown_model_retrieve_is_openais_not_found() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let (status, body, _) = routed(state, "GET", "/v1/models/not-a-model").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["code"], "model_not_found");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "The model 'not-a-model' does not exist");
}

/// A POST through the real router carrying a JSON body.
async fn routed_post(state: Arc<AppState>, uri: &str, body: Value) -> (u16, Value) {
    use tower::ServiceExt; // for `oneshot`
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::from(serde_json::to_vec(&body).expect("the body serialises")))
        .unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// A POST whose answer is read as raw text rather than parsed as JSON — the KoboldAI stream route
/// answers `text/event-stream`, which is not a JSON document.
async fn routed_post_text(state: Arc<AppState>, uri: &str, body: Value) -> (u16, String) {
    use tower::ServiceExt; // for `oneshot`
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .body(Body::from(serde_json::to_vec(&body).expect("the body serialises")))
        .unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// A POST through the real router with a raw body and headers: the control routes' gates
/// (content type, Origin, body size) are header-level, so the body is bytes rather than
/// serialised JSON, and the answer's headers are read alongside its body. The peer is a
/// loopback one, as the console's own page reaches the server.
async fn routed_post_raw(
    state: Arc<AppState>,
    uri: &str,
    body: Vec<u8>,
    headers: &[(&str, &str)],
) -> (u16, Value, axum::http::HeaderMap) {
    routed_post_peer(state, uri, body, headers, std::net::SocketAddr::from(([127, 0, 0, 1], 4000))).await
}

/// The same from a given peer address: the console's config editor reads the peer off
/// ConnectInfo, as handler.py reads `self.client_address` for its `on_this_machine` and
/// `may_save` calls.
async fn routed_post_peer(
    state: Arc<AppState>,
    uri: &str,
    body: Vec<u8>,
    headers: &[(&str, &str)],
    peer: std::net::SocketAddr,
) -> (u16, Value, axum::http::HeaderMap) {
    use tower::ServiceExt; // for `oneshot`
    let mut builder = Request::builder().method("POST").uri(uri).extension(axum::extract::ConnectInfo(peer));
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::from(body)).unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null), headers)
}

/// test_sleep_control.py's test_controls_require_auth_and_safe_json_origin, for the gates
/// every control route shares: a foreign Origin is 403 in the route's own words, a non-JSON
/// content type (or none) is 415, and the same host's page passes to the dispatch.
#[tokio::test]
async fn the_control_routes_gate_on_json_and_the_own_page() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    // A foreign Origin: the route's own description words the refusal (test_sleep_control.py:173).
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/sleep",
        b"{}".to_vec(),
        &[("Content-Type", "application/json"), ("Origin", "https://foreign.invalid")],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "the model can be put to sleep or woken only from the server's own page"
    );
    // The same host's page: the gate passes and the dispatch answers (the engine cannot
    // sleep, so the control's unsupported refusal, 501, is what comes back).
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/sleep",
        b"{}".to_vec(),
        &[
            ("Content-Type", "application/json"),
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
        ],
    )
    .await;
    assert_eq!(status, 501);
    assert_eq!(body["status"], "unsupported");
    // A non-JSON content type: 415 (test_sleep_control.py:174) — and no content type at all.
    for headers in [
        vec![("Content-Type", "text/plain")],
        vec![],
    ] {
        let (status, body, _) = routed_post_raw(state.clone(), "/wake", b"{}".to_vec(), &headers).await;
        assert_eq!(status, 415, "{headers:?}");
        assert_eq!(body["error"]["message"], "send application/json");
    }
    // A GET on a control route is not found, as handler.py's `do_GET` tail answers it.
    let (status, body, _) = routed(state, "GET", "/sleep").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "not found");
}

/// handler.py's `/api/monitor` (456-463) and `/api/monitor/clear` (604-606) over the real
/// router: the empty ring with its per-model capacity, a named request's record or its 404,
/// a blank id reading as no id, and the clear gated as an own-page control route.
#[tokio::test]
async fn the_monitor_routes_answer_the_console() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    // No requests recorded: the empty ring, its in-flight count and the record capacity.
    let (status, body, _) = routed(state.clone(), "GET", "/api/monitor").await;
    assert_eq!(status, 200);
    assert_eq!(body["requests"], json!([]));
    assert_eq!(body["in_flight"], 0);
    assert_eq!(body["capacity"], 100);
    // A named request no model keeps: the 404. A blank id reads as no id (the full ring).
    let (status, body, _) = routed(state.clone(), "GET", "/api/monitor?id=zzz").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "request not found");
    let (status, _, _) = routed(state.clone(), "GET", "/api/monitor?id=").await;
    assert_eq!(status, 200);
    // A recorded request: begun and finished on this thread, as the request path will do.
    let services = state.router.services();
    let mon = services[0].monitor().expect("the service carries a monitor");
    let handle = mon.begin("/v1/chat/completions", &json!({ "model": "basalt" }));
    let id = handle.lock().unwrap().id.clone();
    mon.finish();
    let (status, body, _) = routed(state.clone(), "GET", "/api/monitor").await;
    assert_eq!(status, 200);
    let requests = body["requests"].as_array().unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0]["id"], json!(id));
    assert_eq!(requests[0]["model"], json!("basalt"));
    assert_eq!(requests[0]["state"], json!("completed"));
    // The named request answers on its own.
    let (status, body, _) = routed(state.clone(), "GET", &format!("/api/monitor?id={id}")).await;
    assert_eq!(status, 200);
    assert_eq!(body["id"], json!(id));
    // A foreign Origin: the route's own description words the refusal.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/monitor/clear",
        b"{}".to_vec(),
        &[("Content-Type", "application/json"), ("Origin", "https://foreign.invalid")],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "the request monitor can be cleared only from the server's own page"
    );
    // A non-JSON content type: 415 — and an oversized body: the control cap's 413.
    let (status, body, _) =
        routed_post_raw(state.clone(), "/api/monitor/clear", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 415);
    assert_eq!(body["error"]["message"], "send application/json");
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/monitor/clear",
        vec![b' '; 65537],
        &[("Content-Type", "application/json")],
    )
    .await;
    assert_eq!(status, 413);
    assert_eq!(body["error"]["message"], "control request body is limited to 64 KiB");
    // The server's own page: the finished request is forgotten, the count left is none.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/monitor/clear",
        b"{}".to_vec(),
        &[
            ("Content-Type", "application/json"),
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
        ],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({ "remaining": 0 }));
    let (_, body, _) = routed(state, "GET", "/api/monitor").await;
    assert_eq!(body["requests"], json!([]));
}

/// handler.py's `/api/pricing` (707-731) over the real router: the shown model's prices set,
/// the totals answered with them folded in, and the gates the dispatch puts on the route.
#[tokio::test]
async fn the_pricing_route_sets_the_prices() {
    let dir = std::env::temp_dir().join(format!("basalt-pricing-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let state = state_with_service_totals(
        "basalt",
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        Some(dir.join("totals.json")),
    );
    // A foreign Origin: the route's own description words the refusal.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/pricing",
        b"{}".to_vec(),
        &[("Origin", "https://foreign.invalid"), ("Content-Type", "application/json")],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "pricing can be changed only from the server's own page"
    );
    // The set itself: the price changes and the totals answer with it folded in — the cache
    // prices left unset take the plain input price (serve/totals.py:133-134).
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/pricing",
        b"{\"cost_input_per_million\": 3.0}".to_vec(),
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], json!("ok"));
    assert_eq!(body["changed"], json!(["cost_input_per_million"]));
    assert_eq!(body["totals"]["cost_input_per_million"], json!(3.0));
    assert_eq!(body["totals"]["cost_cache_hit_per_million"], json!(3.0));
    assert_eq!(body["totals"]["requests"], 0);
    // A null price is accepted and costs at zero (Python's `or 0`).
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/pricing",
        b"{\"cost_input_per_million\": null}".to_vec(),
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["totals"]["cost_input_per_million"], json!(0.0));
    // The validation: a string, a bool and a negative number are each the request's fault.
    for (payload, message) in [
        (
            b"{\"cost_input_per_million\": \"3\"}".to_vec(),
            "cost_input_per_million: a number or null",
        ),
        (
            b"{\"cost_input_per_million\": true}".to_vec(),
            "cost_input_per_million: a number or null",
        ),
        (
            b"{\"cost_output_per_million\": -1.5}".to_vec(),
            "cost_output_per_million: a non-negative number or null",
        ),
    ] {
        let note = format!("{payload:?}");
        let (status, body, _) = routed_post_raw(
            state.clone(),
            "/api/pricing",
            payload,
            &[
                ("Origin", "http://localhost:8080"),
                ("Host", "localhost:8080"),
                ("Content-Type", "application/json"),
            ],
        )
        .await;
        assert_eq!(status, 400, "{note}");
        assert_eq!(body["error"]["message"], message);
    }
    // A non-JSON content type: 415. An oversized body: the cap's 413. A non-object: 400.
    let (status, _, _) = routed_post_raw(state.clone(), "/api/pricing", b"{}".to_vec(), &[]).await;
    assert_eq!(status, 415);
    let (status, _, _) = routed_post_raw(
        state.clone(),
        "/api/pricing",
        vec![b' '; 65537],
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 413);
    let (status, body, _) = routed_post_raw(
        state,
        "/api/pricing",
        b"[]".to_vec(),
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "send a JSON object");
}

/// handler.py's `/api/totals-reset` (733-745) over the real router: the totals file moved
/// aside and named in the answer, the rewritten file starting fresh, and the no-file and
/// gate refusals.
#[tokio::test]
async fn the_totals_reset_route_moves_the_file() {
    let dir = std::env::temp_dir().join(format!("basalt-totals-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let totals_path = dir.join("totals.json");
    std::fs::write(
        &totals_path,
        b"{\"prompt\": 7, \"reused\": 0, \"written\": 0, \"prompt_ms\": 1.0, \"decode_ms\": 2.0}",
    )
    .unwrap();
    let state = state_with_service_totals(
        "basalt",
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        Some(totals_path.clone()),
    );
    // The gate: a foreign Origin.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/totals-reset",
        b"{}".to_vec(),
        &[("Origin", "https://foreign.invalid"), ("Content-Type", "application/json")],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "totals can be reset only from the server's own page"
    );
    // The reset: the old window's file moved aside and named, the rewritten one starting fresh.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/api/totals-reset",
        b"{}".to_vec(),
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], json!("reset"));
    let previous = body["previous"].as_str().expect("the answer names the previous file");
    assert_eq!(Path::new(previous), totals_path.with_extension("prev.json"));
    let moved: Value = serde_json::from_slice(&std::fs::read(previous).unwrap()).unwrap();
    assert_eq!(moved["prompt"], 7);
    let fresh: Value = serde_json::from_slice(&std::fs::read(&totals_path).unwrap()).unwrap();
    assert_eq!(fresh["prompt"], 0);
    // A service without a totals file: the 400 naming the missing configuration.
    let state = state_with_service_totals(
        "basalt",
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        None,
    );
    let (status, body, _) = routed_post_raw(
        state,
        "/api/totals-reset",
        b"{}".to_vec(),
        &[
            ("Origin", "http://localhost:8080"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "no totals file configured");
}

/// A config file for the editor routes' tests: `test_config_text.py`'s TEXT shape, minimal.
const CONFIG_TEXT: &str = r#"{
  "version": 2,
  "server": { "port": 8080 },
  "engine": {
    "kv": "fp8"
  },
  "models": [
    { "model": "m.basalt", "alias": "a" }
  ]
}
"#;

/// A state with one registered model and the console's config editor over `config_path` —
/// the shape handler.py's `_config_text` drives. The server's own page reaches it from a
/// loopback peer with no API key set.
fn state_with_config(name: &str, config_path: &std::path::Path) -> Arc<AppState> {
    let core = service_core::ServiceCore::new(
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        None,
    );
    let unit = service_unit::ServiceUnit::new(core, None);
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    // The editor's argv carries `--mock-engine` and the config path, as the port's own
    // fixture gives it: the mock engine is what keeps the file free of the start-up's
    // "needs --model and the engine binary" problem, so a save passes.
    let editor = config_edit::ConfigEditor::new(
        Some(&config_path.to_string_lossy()),
        vec![
            "--mock-engine".to_string(),
            "--config".to_string(),
            config_path.to_string_lossy().into_owned(),
        ],
        None,
    );
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: Vec::new(),
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: Some(Arc::new(config_text::ConfigText::new(editor))),
        // server.py:616's `shared.settings_view`: what the server was started with, for
        // GET /api/salty/config. The command line here is the mock engine's.
        settings_view: config::settings_view(
            Some(&config_path.to_string_lossy()),
            &["--mock-engine".to_string(), "--config".to_string(), config_path.to_string_lossy().into_owned()],
        )
        .ok(),
        health_loading_503: false,
    })
}

/// handler.py's `_config_text` (handler_pages.py:219-260) over the real router: read gives
/// the file as text, check its problems, merge puts an edit on the file as it is now, and
/// save writes it — 409 when the revision is another one by now, 403 from a peer that is
/// not this machine's, and 409 while the server has no editor at all.
#[tokio::test]
async fn the_config_editor_routes_edit_the_file() {
    let dir = std::env::temp_dir().join(format!("basalt-config-routes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("basalt_config.json");
    std::fs::write(&path, CONFIG_TEXT).unwrap();
    let state = state_with_config("basalt", &path);
    let own = [
        ("Origin", "http://localhost:8080"),
        ("Host", "localhost:8080"),
        ("Content-Type", "application/json"),
    ];
    // A foreign Origin: the route's own description words the refusal.
    let (status, body, headers) = routed_post_raw(
        state.clone(),
        "/api/config/read",
        b"{}".to_vec(),
        &[
            ("Origin", "https://foreign.invalid"),
            ("Host", "localhost:8080"),
            ("Content-Type", "application/json"),
        ],
    )
    .await;
    assert_eq!(status, 403, "body: {body} headers: {headers:?}");
    assert_eq!(
        body["error"]["message"],
        "the config can be read only from the server's own page"
    );
    // read: the file as text with its revision.
    let (status, body, _) = routed_post_raw(state.clone(), "/api/config/read", b"{}".to_vec(), &own).await;
    assert_eq!(status, 200);
    let text = body["text"].as_str().expect("the read answers the file's text");
    let revision = body["revision"].as_str().expect("the read answers a revision");
    assert!(text.contains("\"port\": 8080"), "the read gives the file: {text}");
    // check: the text's problems by line.
    let payload = json!({ "text": text }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/config/check", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200);
    assert!(body["problems"].is_array(), "the check answers its problems: {body}");
    // merge: an edit put on the file as it is now.
    let edited = text.replace("8080", "8081");
    let payload = json!({ "base": text, "text": edited, "picks": ["mine"] }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/config/merge", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200);
    assert_eq!(body["revision"], json!(revision));
    // save: the edited text over the file the revision names.
    let payload = json!({ "text": edited, "revision": revision }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/config/save", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200, "the save answers: {body}");
    assert_eq!(body["status"], json!("saved"));
    assert_eq!(body["file"], json!("basalt_config.json"));
    assert!(std::fs::read_to_string(&path).unwrap().contains("8081"));
    // A stale revision: the file is another one by now — the 409.
    let payload = json!({ "text": text, "revision": revision }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/config/save", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["message"], "the config file changed on disk");
    // A peer that is not this machine's, with no API key: the save's 403.
    let payload = json!({ "text": edited, "revision": "stale" }).to_string();
    let (status, body, _) = routed_post_peer(
        state.clone(),
        "/api/config/save",
        payload.as_bytes().to_vec(),
        &own,
        "203.0.113.7:4000".parse().unwrap(),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "without an API key the config can be changed only from a browser on the server's own machine or its private network"
    );
    // A server without the editor: the 409 before anything else.
    let bare = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let (status, body, _) = routed_post_raw(bare, "/api/config/read", b"{}".to_vec(), &own).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["message"], "this server's settings are not known");
}

/// handler.py's `_salty` and `_salty_change` (handler_pages.py:164-217) through the real
/// router: GET gives what the server was started with, a propose says what a change to the
/// config file would do with nothing written, and a save makes it — 409 when the revision is
/// another one by now, with the change proposed again against it, and 400 for a field the
/// route does not know.
#[tokio::test]
async fn the_salty_routes_change_the_config_file() {
    let dir = std::env::temp_dir().join(format!("basalt-salty-routes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("basalt_config.json");
    std::fs::write(&path, CONFIG_TEXT).unwrap();
    let state = state_with_config("basalt", &path);
    let own = [
        ("Origin", "http://localhost:8080"),
        ("Host", "localhost:8080"),
        ("Content-Type", "application/json"),
    ];
    // GET /api/salty/config: what the server was started with, through the editor's view —
    // the command line as typed and the config file as written, secrets dropped.
    let (status, body, _) = routed(state.clone(), "GET", "/api/salty/config").await;
    assert_eq!(status, 200, "the settings view answers: {body}");
    let command_line = body["command_line"].as_array().expect("the view answers the command line");
    assert!(command_line.contains(&json!("--mock-engine")), "the view answers the command line: {body}");
    assert!(body["config"].is_object(), "the view answers the config: {body}");
    // POST /api/salty/propose: what a change would do, with nothing written.
    let payload = json!({ "target": "server", "changes": { "port": 8081 } }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/salty/propose", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200, "the proposal answers: {body}");
    assert_eq!(body["target"], json!("server"));
    assert!(std::fs::read_to_string(&path).unwrap().contains("8080"), "the proposal writes nothing");
    // A field the route does not know: Python's ValueError wording, 400.
    let payload = json!({ "target": "server", "changes": { "port": 8081 }, "extra": 1 }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/salty/propose", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 400);
    assert_eq!(
        body["error"]["message"],
        "send {\"target\": BLOCK, \"changes\": {KEY: VALUE}}, or {\"target\": BLOCK, \"remove\": true}"
    );
    // `remove` that is not true or false: the same.
    let payload = json!({ "target": "server", "remove": "yes" }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/salty/propose", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "remove: true or false");
    // POST /api/salty/save: the proposal's own revision makes it (the port's save_via).
    let payload = json!({ "target": "server", "changes": { "port": 8081 } }).to_string();
    let (status, proposal, _) = routed_post_raw(state.clone(), "/api/salty/propose", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200);
    let revision = proposal["revision"].as_str().expect("the proposal carries a revision").to_string();
    let payload = json!({ "target": "server", "changes": { "port": 8081 }, "revision": revision }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/salty/save", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 200, "the save answers: {body}");
    assert_eq!(body["status"], json!("saved"));
    assert!(std::fs::read_to_string(&path).unwrap().contains("8081"));
    // A stale revision: the 409 carries the change proposed again against the file.
    let payload = json!({ "target": "server", "changes": { "port": 8082 }, "revision": revision }).to_string();
    let (status, body, _) = routed_post_raw(state.clone(), "/api/salty/save", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["message"], "the config file changed since this was proposed");
    assert!(body["proposal"].is_object(), "the 409 proposes the change again: {body}");
    // A peer that is not this machine's, with no API key: the save's 403.
    let payload = json!({ "target": "server", "changes": { "port": 8083 }, "revision": "stale" }).to_string();
    let (status, body, _) = routed_post_peer(
        state.clone(),
        "/api/salty/save",
        payload.as_bytes().to_vec(),
        &own,
        "203.0.113.7:4000".parse().unwrap(),
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "without an API key the config can be changed only from a browser on the server's own machine or its private network"
    );
    // A server that has not finished starting: the 409 before anything else, on both routes.
    let bare = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let payload = json!({ "target": "server" }).to_string();
    let (status, body, _) = routed_post_raw(bare.clone(), "/api/salty/propose", payload.as_bytes().to_vec(), &own).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["message"], "this server's settings are not known");
    let (status, body, _) = routed(bare, "GET", "/api/salty/config").await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["message"], "this server's settings are not known");
}

/// The control routes' body validation (test_sleep_control.py:175-179 and
/// test_pause_control.py's shapes): a body that is not an object, not JSON, not shaped
/// right, or oversized is refused before the dispatch runs.
#[tokio::test]
async fn the_control_routes_reject_malformed_bodies() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    // Not an object (test_sleep_control.py:175).
    let (status, body, _) = routed_post_raw(state.clone(), "/sleep", b"[]".to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "send a JSON object");
    // Not JSON (test_sleep_control.py:176).
    let (status, body, _) = routed_post_raw(state.clone(), "/sleep", b"{bad".to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    // The wrong shape (test_sleep_control.py:177).
    let (status, body, _) =
        routed_post_raw(state.clone(), "/sleep", br#"{"model":"other","x":1}"#.to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "send an empty JSON object, or {\"model\": NAME}");
    // A named model that is not configured: the dispatch's 404 (test_sleep_control.py:178).
    let (status, body, _) =
        routed_post_raw(state.clone(), "/sleep", br#"{"model":"other"}"#.to_vec(), &json).await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "model not found");
    // Oversized: 413 in the API's error shape (test_sleep_control.py:179).
    let (status, body, _) = routed_post_raw(state.clone(), "/sleep", vec![b' '; 65537], &json).await;
    assert_eq!(status, 413);
    assert_eq!(body["error"]["message"], "the request body is larger than 64 KiB");
    // /pause's shapes differ (handler.py:662-666).
    let (status, body, _) =
        routed_post_raw(state.clone(), "/pause", br#"{"model":"x"}"#.to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "send an empty JSON object, or {\"unload\": true|false}");
    let (status, body, _) =
        routed_post_raw(state.clone(), "/pause", br#"{"unload":"yes"}"#.to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "unload: true or false");
    let (status, body, _) =
        routed_post_raw(state.clone(), "/pause", br#"{"unload":null}"#.to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "unload: true or false");
}

/// test_pause_control.py's test_pause_refuses_new_requests_with_retry_after and
/// test_wake_resumes_acceptance, and test_sleep_control.py's unsupported mapping: the pause
/// stands and answers, the unload it was asked for answers its status, a sleep on an engine
/// without the seam answers its refusal, and the wake answers the service's own wake — the
/// loaded engine is already awake, so the wake succeeds (test_pause_control.py:139-142). The
/// handler's status mapping is what these test.
#[tokio::test]
async fn the_pause_and_wake_controls_answer_the_router() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    // POST /pause: the pause stands (test_pause_control.py:66).
    let (status, body, _) = routed_post_raw(state.clone(), "/pause", b"{}".to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({ "status": "paused" }));
    // The unload it was asked for: nothing loaded answers "not loaded" either way
    // (test_pause_control.py:100-106's shape).
    let (status, body, _) =
        routed_post_raw(state.clone(), "/pause", br#"{"unload": true}"#.to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "paused");
    assert_eq!(body["unload"], "not loaded");
    // POST /sleep: RowEngine carries no sleep seam, so the service answers the engine's
    // "cannot sleep" refusal — the reason rides the body (handler.py:657-659), and 501 is the
    // unsupported control's code (handler.py:655; test_sleep_control.py:101-107's shape).
    let (status, body, _) = routed_post_raw(state.clone(), "/sleep", b"{}".to_vec(), &json).await;
    assert_eq!(status, 501);
    assert_eq!(body["status"], "unsupported");
    assert_eq!(body["reason"], "this engine cannot sleep");
    // POST /wake: the service's own wake — the loaded engine is already awake, so the wake
    // answers it (test_pause_control.py's test_wake_resumes_acceptance: 200 {"status":"awake"}).
    let (status, body, _) = routed_post_raw(state.clone(), "/wake", b"{}".to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({ "status": "awake" }));
}

/// handler.py's /load, /unload and the /v1/load family: the shown model loads ahead of a
/// request, the unload answers the engine's status, a named model that is not configured is
/// the caller's 404, and the named load answers the status, the model's v1_status and the
/// engine's version.
#[tokio::test]
async fn the_load_family_loads_and_answers_the_models_status() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    // POST /load: the shown model loads (handler.py:616-621).
    let (status, body, _) = routed_post_raw(state.clone(), "/load", b"{}".to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({ "status": "loaded" }));
    // POST /unload: the engine's unload answer, worded as Python's `{"status": r}` (handler.py:614).
    let (status, body, _) = routed_post_raw(state.clone(), "/unload", b"{}".to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body, json!({ "status": "unsupported" }));
    // The named family: a model that is not configured is the caller's 404 (handler.py:679-681).
    for path in ["/v1/load", "/models/load", "/v1/unload", "/models/unload"] {
        let (status, body, _) =
            routed_post_raw(state.clone(), path, br#"{"model":"ghost"}"#.to_vec(), &json).await;
        assert_eq!(status, 404, "{path}");
        assert_eq!(body, json!({ "error": { "message": "model not found" } }), "{path}");
    }
    // The named load: the status, the model's v1_status and the engine's version
    // (handler.py:705-706). The engine version is null without a build to read.
    let (status, body, _) =
        routed_post_raw(state.clone(), "/v1/load", br#"{"model":"basalt"}"#.to_vec(), &json).await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "loaded");
    assert!(body.get("engine").is_some());
    // The control-body gate: /load's oversized body is refused in the control shape
    // (handler_pages.py:72-74), not the API's.
    let (status, body, _) = routed_post_raw(state.clone(), "/load", vec![b' '; 65537], &json).await;
    assert_eq!(status, 413);
    assert_eq!(body["error"]["message"], "control request body is limited to 64 KiB");
}

/// test_trim.py, test_trace.py, test_cache_clear.py and test_vram_queue.py's refusal
/// mappings: the engine's "cannot" answers — a trim and a vram refusal are the request's own
/// fault (the outer `except ValueError`, handler.py:857-863), while the trace and cache
/// refusals are 409 server_error (handler.py:779-781, 790-792).
#[tokio::test]
async fn the_engine_command_routes_map_their_refusals() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    let (status, body, _) = routed_post_raw(state.clone(), "/v1/trim", b"{}".to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "this engine cannot trim its memory");
    // /v1/vram: the engine cannot resize its VRAM use — the refusal is the request's own
    // fault (handler.py:764-772 catches only the EngineDied family, like /v1/trim).
    let (status, body, _) = routed_post_raw(state.clone(), "/v1/vram", b"{}".to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(
        body["error"]["message"],
        "this engine cannot resize its VRAM use"
    );
    // The body's own gate: a `reserve_mib` that is not a whole number of MiB (handler.py:765-
    // 767) is refused in the control shape before the engine is asked.
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/vram",
        br#"{"reserve_mib": "x"}"#.to_vec(),
        &json,
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(
        body["error"]["message"],
        "reserve_mib: a whole number of MiB (0 or more), or null for the start's"
    );
    let (status, body, _) = routed_post_raw(state.clone(), "/v1/trace", b"{}".to_vec(), &json).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["message"], "this engine cannot dump a trace");
    let (status, body, _) =
        routed_post_raw(state.clone(), "/v1/cache/clear", b"{}".to_vec(), &json).await;
    assert_eq!(status, 409);
    assert_eq!(body["error"]["type"], "server_error");
    assert_eq!(body["error"]["message"], "this engine has no conversation cache");
}

/// handler.py:747-755's answer-now route: a named request takes the signal and is answered
/// 200 with its state; a session header names the session's newest running request, as
/// `_session_id` feeds it (handler.py:752).
#[tokio::test]
async fn the_answer_now_route_signals_a_running_request() {
    let state =
        state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    let named = state.router.live_open("chatcmpl-9", None, None);
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/answer_now",
        br#"{"request_id": "chatcmpl-9"}"#.to_vec(),
        &json,
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(
        body,
        json!({"object": "answer_now", "request_id": "chatcmpl-9", "state": "queued"})
    );
    assert!(named.answer_now_is_set());
    let older = state.router.live_open("chatcmpl-1", Some("s"), None);
    let newest = state.router.live_open("chatcmpl-2", Some("s"), None);
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/answer_now",
        b"{}".to_vec(),
        &[("Content-Type", "application/json"), ("x-session-id", "s")],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(
        body,
        json!({"object": "answer_now", "request_id": "chatcmpl-2", "state": "queued"})
    );
    assert!(newest.answer_now_is_set());
    assert!(!older.answer_now_is_set());
}

/// The refusals handler.py:753-754 answers with their own status and body: naming no target
/// is a 400 (live.py's `no_target`), an unknown id the not-found shape, and a `request_id`
/// that is not a string the request's own fault (handler.py:749-750's ValueError).
#[tokio::test]
async fn the_answer_now_route_carries_its_refusals() {
    let state =
        state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let json = [("Content-Type", "application/json")];
    let (status, body, _) =
        routed_post_raw(state.clone(), "/v1/answer_now", b"{}".to_vec(), &json).await;
    assert_eq!(status, 400);
    assert_eq!(
        body,
        json!({"error": {"type": "invalid_request_error", "code": "no_target",
                         "message": "name the request: request_id, or session_id (or a session header)"}})
    );
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/answer_now",
        br#"{"request_id": "nope"}"#.to_vec(),
        &json,
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(
        body,
        json!({"error": {"type": "not_found_error", "code": "unknown_request",
                         "message": "no running or recent request nope"}})
    );
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/answer_now",
        br#"{"request_id": 5}"#.to_vec(),
        &json,
    )
    .await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "request_id: a string");
}

/// handler.py:597's foreign-page check, for a /v1 control route: without an API key another
/// site's page is refused in the forbidden shape before the own-page gate's 403; with one,
/// the foreign-page check stands down and the own-page gate answers instead.
#[tokio::test]
async fn a_foreign_page_cannot_reach_a_v1_control_route_without_a_key() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let (status, body, _) = routed_post_raw(
        state.clone(),
        "/v1/load",
        br#"{"model":"basalt"}"#.to_vec(),
        &[("Content-Type", "application/json"), ("Origin", "https://foreign.invalid")],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(body["error"]["type"], "forbidden");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("web pages of https://foreign.invalid may not use this server without an API key"),
        "{}",
        body["error"]["message"]
    );
    // With a key the foreign-page check stands down; the own-page gate's 403 answers.
    let keyed = state_with_access("s3cret", "https://chat.example.com");
    let (status, body, _) = routed_post_raw(
        keyed,
        "/v1/load",
        br#"{"model":"basalt"}"#.to_vec(),
        &[
            ("Content-Type", "application/json"),
            ("Origin", "https://foreign.invalid"),
            ("Authorization", "Bearer s3cret"),
        ],
    )
    .await;
    assert_eq!(status, 403);
    assert_eq!(
        body["error"]["message"],
        "the model can be loaded or unloaded only from the server's own page"
    );
}

/// A state whose one service carries the real qwen chat template and whose `models` lists it —
/// the shape production builds, so a raw route that renders through the service resolves.
fn state_with_templated_service(name: &str) -> Arc<AppState> {
    let core = service_core::ServiceCore::new(
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        None,
    )
    .with_template(
        chat_template::ChatTemplate::new(include_str!("../../serve/chat_template.jinja"))
            .expect("the qwen template compiles"),
        false,
    );
    let unit = service_unit::ServiceUnit::new(core, None);
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: vec![ModelInfo {
            name: name.to_string(),
        }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// Python's server.py:464-470: the service's chat template is the pack's exported one when the
/// pack carries it, and the bundled `serve/chat_template.jinja` otherwise — the same section
/// `dialect_for_pack` reads, with the same fallback.
#[test]
fn the_chat_template_loads_from_the_pack_or_the_bundled_fallback() {
    let configured = |pack: PathBuf| config::ConfiguredModel {
        pack,
        model_name: "m".to_string(),
        gpu: None,
        vision: None,
        engine_entries: Map::new(),
        sampling: Map::new(),
    };
    // A pack carrying its own template: the service renders that one.
    let dir = std::env::temp_dir().join("basalt_rs_main_chat_template_test");
    std::fs::create_dir_all(&dir).unwrap();
    let pack = model_file::tests::write_pack(
        &dir,
        &[("tokenizer/chat_template.jinja", b"pack template".as_slice())],
    );
    let template = load_chat_template(&configured(pack), true);
    assert_eq!(template.source(), "pack template");
    // A pack carrying none: the bundled template, as the warning describes.
    let dir = std::env::temp_dir().join("basalt_rs_main_chat_template_test_bare");
    std::fs::create_dir_all(&dir).unwrap();
    let pack = model_file::tests::write_pack(&dir, &[("meta", b"{}".as_slice())]);
    let template = load_chat_template(&configured(pack), true);
    let bundled = std::fs::read_to_string(
        config::root()
            .join("serve")
            .join("chat_template.jinja"),
    )
    .expect("the bundled template reads");
    assert_eq!(template.source(), bundled);
}

/// POST /apply-template renders the request through the model's service: the prompt comes back
/// under "prompt", whether the request names the model or leaves the raw route's optional model
/// to the shown (first) one.
#[tokio::test]
async fn the_apply_template_route_renders_the_prompt() {
    let state = state_with_templated_service("basalt");
    for request in [
        json!({ "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "model": "basalt", "messages": [{ "role": "user", "content": "hi" }] }),
    ] {
        let (status, body) = routed_post(state.clone(), "/apply-template", request).await;
        assert_eq!(status, 200);
        let prompt = body["prompt"].as_str().expect("the prompt is a string");
        assert!(!prompt.is_empty());
        assert!(
            prompt.contains("hi"),
            "the rendered prompt carries the user text: {prompt}"
        );
    }
}

/// One model loaded: an unknown name is still served by the only model (#456), and the reply is
/// the served model's rendering, not a 404.
#[tokio::test]
async fn the_apply_template_route_serves_an_unknown_model_with_the_only_one() {
    let state = state_with_templated_service("basalt");
    let (status, body) = routed_post(
        state,
        "/apply-template",
        json!({ "model": "nope", "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(status, 200);
    let prompt = body["prompt"].as_str().expect("the prompt is a string");
    assert!(!prompt.is_empty());
    assert!(
        prompt.contains("hi"),
        "the rendered prompt carries the user text: {prompt}"
    );
}

/// A response format the template cannot honour is the request's own 400, carried through the
/// service's refusal.
#[tokio::test]
async fn the_apply_template_route_carries_the_render_refusal() {
    let state = state_with_templated_service("basalt");
    let (status, body) = routed_post(
        state,
        "/apply-template",
        json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "response_format": { "type": "bogus" },
        }),
    )
    .await;
    assert_eq!(status, 400);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("response_format"),
        "the refusal names response_format: {body}"
    );
}

/// POST /v1/completions validates the request before the run: a non-string prompt, a list of more
/// than one, an `n` other than 1, and a non-string `suffix` are each a 400, exactly as Python's
/// `_completions` refuses them.
#[tokio::test]
async fn the_completions_route_refuses_a_bad_request() {
    let state = state_with_templated_service("basalt");
    for request in [
        json!({ "prompt": 5 }),
        json!({ "prompt": ["a", "b"] }),
        json!({ "prompt": "hi", "n": 2 }),
        json!({ "prompt": "hi", "suffix": 7 }),
    ] {
        let (status, body) = routed_post(state.clone(), "/v1/completions", request.clone()).await;
        assert_eq!(status, 400, "the request {request} should be a 400");
        assert!(
            body["error"]["message"].as_str().is_some(),
            "the 400 carries a message: {body}"
        );
    }
}

/// With several models configured, an unknown name on /v1/completions is the raw routes' 404
/// naming it — the #456 single-model fallback serves only a server with one model.
#[tokio::test]
async fn the_completions_route_unknown_model_is_a_404() {
    let state = state_with_services(&["basalt", "other"]);
    let (status, body) = routed_post(
        state,
        "/v1/completions",
        json!({ "model": "nope", "prompt": "hi" }),
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "The model 'nope' does not exist");
}

/// A scripted engine for the /v1/completions generation test: it replays a fixed token script as
/// the generated reply and records every prompt it is handed, mirroring service_raw.rs's
/// RawReplayEngine (serve/engine/mock.py's MockEngine). The reply's end token is part of the
/// script; the raw path recognises it and ends the reply with "stop".
struct CompletionsScriptEngine {
    max_context: u64,
    script: Vec<u32>,
    prompts: Arc<std::sync::Mutex<Vec<Vec<u32>>>>,
}
impl crate::service_core::EngineFacts for CompletionsScriptEngine {
    fn max_context(&self) -> u64 {
        self.max_context
    }
    fn generate(
        &self,
        pass: &mut crate::service_core::EnginePass<'_>,
        emit: &mut dyn FnMut(crate::engine_solo::SoloYield) -> crate::engine_solo::SoloFlow,
    ) -> Result<(), crate::engine_solo::SoloFailure> {
        // Record the prompt the engine was handed: the raw path sends it as-is, no template.
        let ids: Vec<u32> = match &mut pass.prompt {
            crate::service_core::PassPrompt::Ids(v) => v.to_vec(),
            crate::service_core::PassPrompt::Text(pt) => pt.ids(),
        };
        self.prompts.lock().unwrap().push(ids);
        let cap = pass.cap.max(0) as usize;
        let cancel = pass.cancel;
        for &tok in self.script.iter().take(cap) {
            if cancel.is_set() {
                return Ok(());
            }
            if emit(crate::engine_solo::SoloYield::Token(crate::logprobs::PickToken {
                id: tok as i64,
                lp: None,
            })) == crate::engine_solo::SoloFlow::Stop
            {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// A state whose one service runs on a scripted engine, so /v1/completions has a reply to return.
/// Returns the state and the engine's prompt log.
fn state_with_scripted_service(
    name: &str,
    script: Vec<u32>,
) -> (Arc<AppState>, Arc<std::sync::Mutex<Vec<Vec<u32>>>>) {
    let prompts: Arc<std::sync::Mutex<Vec<Vec<u32>>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let facts: Arc<dyn crate::service_core::EngineFacts> = Arc::new(CompletionsScriptEngine {
        max_context: 200000,
        script,
        prompts: Arc::clone(&prompts),
    });
    let core = crate::service_core::ServiceCore::new(
        facts,
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        None,
    );
    let unit = service_unit::ServiceUnit::new(core, None);
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    let state = Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: vec![ModelInfo {
            name: name.to_string(),
        }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    });
    (state, prompts)
}

/// The reply the scripted engine generates for the generation tests: "hello" then the end token.
fn hello_script() -> Vec<u32> {
    let mut script = text::ByteTokenizer.encode_simple("hello", true);
    script.extend_from_slice(&text::ByteTokenizer.encode_simple(crate::qwen4::IM_END, true));
    script
}

/// POST /v1/completions runs the raw prompt through the model's service and answers the OpenAI
/// text_completion: the scripted reply comes back under choices[0].text, the end token ends it
/// with "stop", and the usage counts. The raw path is single-pass and sends the prompt as-is — no
/// template — so the engine sees exactly the prompt that was sent.
#[tokio::test]
async fn the_completions_route_answers_the_completion() {
    let (state, prompts) = state_with_scripted_service("basalt", hello_script());
    let (status, body) = routed_post(
        state,
        "/v1/completions",
        json!({ "model": "basalt", "prompt": "hi" }),
    )
    .await;
    assert_eq!(status, 200, "the completion should be served: {body}");
    assert_eq!(body["object"], "text_completion");
    assert!(
        body["id"].as_str().unwrap().starts_with("cmpl-"),
        "the id is a cmpl- id: {body}"
    );
    assert_eq!(body["model"], "basalt");
    assert_eq!(body["choices"][0]["text"], "hello");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        body["usage"]["completion_tokens"], 5,
        "the end token is not counted"
    );
    let seen = prompts.lock().unwrap().clone();
    assert_eq!(seen.len(), 1, "the raw path is single-pass");
    assert_eq!(text::ByteTokenizer.decode(&seen[0]), "hi");
    assert_eq!(body["usage"]["prompt_tokens"], seen[0].len() as i64);
    assert_eq!(
        body["usage"]["total_tokens"],
        seen[0].len() as i64 + 5
    );
}

/// With `echo`, the reply carries the prompt around the completion, as Python's `_completions`
/// `body_text` does (`prompt + full + suffix` under echo; an empty suffix adds nothing).
#[tokio::test]
async fn the_completions_route_echoes_the_prompt() {
    let (state, _prompts) = state_with_scripted_service("basalt", hello_script());
    let (status, body) = routed_post(
        state,
        "/v1/completions",
        json!({ "model": "basalt", "prompt": "hi", "echo": true }),
    )
    .await;
    assert_eq!(status, 200, "the completion should be served: {body}");
    assert_eq!(body["choices"][0]["text"], "hihello");
}

/// POST /api/v1/generate runs the raw prompt through the model's service and answers the horde's
/// `{"results": [{"text": ...}]}`: the scripted reply comes back and the end token ends it, with
/// the stop string trimmed (koboldcpp's default).
#[tokio::test]
async fn the_kobold_route_answers_the_generation() {
    let (state, _prompts) = state_with_scripted_service("basalt", hello_script());
    let (status, body) = routed_post(
        state,
        "/api/v1/generate",
        json!({ "model": "basalt", "prompt": "hi" }),
    )
    .await;
    assert_eq!(status, 200, "the generation should be served: {body}");
    assert_eq!(body["results"][0]["text"], "hello");
}

/// The KoboldAI validation refusals: a non-string prompt, a `stop_sequence` that is not a list of
/// strings, and a `trim_stop` that is not a bool are each a 400 before the run starts.
#[tokio::test]
async fn the_kobold_route_refuses_a_bad_request() {
    let (state, _prompts) = state_with_scripted_service("basalt", hello_script());
    for request in [
        json!({ "model": "basalt", "prompt": 5 }),
        json!({ "model": "basalt" }),
        json!({ "model": "basalt", "prompt": "hi", "stop_sequence": 5 }),
        json!({ "model": "basalt", "prompt": "hi", "stop_sequence": ["a", 2] }),
        json!({ "model": "basalt", "prompt": "hi", "trim_stop": 5 }),
    ] {
        let (status, body) =
            routed_post(state.clone(), "/api/v1/generate", request.clone()).await;
        assert_eq!(status, 400, "{request} should be refused, got {body}");
        assert!(body["error"]["message"].is_string(), "{request} gave {body}");
    }
}

/// The stream route answers SSE: one `{"token": ...}` per piece and a closing
/// `{"text", "events": null, "finish_reason"}`, with the reply carried through.
#[tokio::test]
async fn the_kobold_stream_route_answers_the_generation() {
    let (state, _prompts) = state_with_scripted_service("basalt", hello_script());
    let (status, body) = routed_post_text(
        state,
        "/api/extra/generate/stream",
        json!({ "model": "basalt", "prompt": "hi" }),
    )
    .await;
    assert_eq!(status, 200);
    assert!(body.contains("data: "), "the stream carries SSE events: {body}");
    assert!(body.contains("token"), "each piece is a token event: {body}");
    assert!(body.contains("finish_reason"), "the stream closes with a finish: {body}");
    assert!(body.contains("hello"), "the reply comes through: {body}");
}

/// A small byte-alphabet tokenizer (the 256 byte tokens plus one control token), so any text is
/// encoded one id per character — the tokencount route test counts exactly.
fn test_tokenizer() -> tokenizer::Tokenizer {
    let mut tokens: Vec<String> =
        (0u32..256).map(|b| tokenizer::byte_to_unicode(b as u8).to_string()).collect();
    tokens.push("<|im_end|>".to_string());
    let mut types = vec![1u8; 256];
    types.push(3); // <|im_end|> is CONTROL
    let mut vocab: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    for (i, t) in tokens.iter().enumerate() {
        vocab.insert(t.clone(), i as u32);
    }
    tokenizer::Tokenizer::from_full(vocab, types, &[], "qwen35").expect("builds")
}

/// A state with one model, its service behind the router, and its tokenizer, so the raw
/// tokenizer routes resolve the model through the router and then read `state.tokenizers`.
fn state_with_tokenizer(name: &str) -> Arc<AppState> {
    let core = service_core::ServiceCore::new(
        Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
        text::ByteTokenizer,
        Box::new(qwen::Qwen::new()),
        name,
        None,
    );
    let unit = service_unit::ServiceUnit::new(core, None);
    let services: Vec<Arc<dyn router::RouterUnit>> = vec![Arc::new(unit)];
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: vec![ModelInfo { name: name.to_string() }],
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: vec![Arc::new(test_tokenizer())],
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// POST /api/extra/tokencount counts the prompt with the shown model's tokenizer: the count comes
/// back under results[0].value, whether the request names the model or leaves the raw route's
/// optional model to the shown (first) one.
#[tokio::test]
async fn the_tokencount_route_counts_the_prompt() {
    let state = state_with_tokenizer("basalt");
    for request in [json!({ "prompt": "ab" }), json!({ "model": "basalt", "prompt": "ab" })] {
        let (status, body) = routed_post(state.clone(), "/api/extra/tokencount", request).await;
        assert_eq!(status, 200);
        assert_eq!(
            body["results"][0]["value"],
            json!(2),
            "each character is one byte-alphabet token: {body}"
        );
    }
}

/// One model loaded: an unknown name is still served by the only model's tokenizer (#456).
#[tokio::test]
async fn the_tokencount_route_serves_an_unknown_model_with_the_only_one() {
    let state = state_with_tokenizer("basalt");
    let (status, body) =
        routed_post(state, "/api/extra/tokencount", json!({ "model": "nope", "prompt": "ab" })).await;
    assert_eq!(status, 200);
    assert_eq!(
        body["results"][0]["value"],
        json!(2),
        "the only model's tokenizer counts: {body}"
    );
}

/// POST /v1/messages/count_tokens counts the request's prompt through the model's service: the
/// count comes back under "input_tokens", whether the request names the model or leaves it to the
/// shown (first) one.
#[tokio::test]
async fn the_count_tokens_route_counts_the_prompt() {
    let state = state_with_templated_service("basalt");
    for request in [
        json!({ "messages": [{ "role": "user", "content": "hi" }] }),
        json!({ "model": "basalt", "messages": [{ "role": "user", "content": "hi" }] }),
    ] {
        let (status, body) = routed_post(state.clone(), "/v1/messages/count_tokens", request).await;
        assert_eq!(status, 200);
        let count = body["input_tokens"].as_u64().expect("the count is a number");
        assert!(count > 0, "the rendered prompt counts to at least one token: {body}");
    }
}

/// One model loaded: an unknown name is still served by the only model's service (#456).
#[tokio::test]
async fn the_count_tokens_route_serves_an_unknown_model_with_the_only_one() {
    let state = state_with_templated_service("basalt");
    let (status, body) = routed_post(
        state,
        "/v1/messages/count_tokens",
        json!({ "model": "nope", "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(status, 200);
    assert!(body["input_tokens"].as_u64().expect("a count") > 0);
}

/// A request carrying media is refused before rendering: this service was started without image
/// input, so its image gate (`_check_images`) answers the --vision reason.
#[tokio::test]
async fn the_count_tokens_route_refuses_media() {
    let state = state_with_templated_service("basalt");
    let (status, body) = routed_post(
        state,
        "/v1/messages/count_tokens",
        json!({
            "messages": [{ "role": "user", "content": [
                { "type": "text", "text": "look" },
                { "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AA" } }
            ] }]
        }),
    )
    .await;
    assert_eq!(status, 400);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("started without image input (--vision)"),
        "the refusal names the missing vision engine: {body}"
    );
}

/// A state with several services, so `router.multi` is true and the single-model fallback does
/// not apply: an unknown name is a 404, not the shown model's answer.
fn state_with_services(names: &[&str]) -> Arc<AppState> {
    let services: Vec<Arc<dyn router::RouterUnit>> = names
        .iter()
        .map(|name| {
            let core = service_core::ServiceCore::new(
                Arc::new(RowEngine { max_context: 4096, alive: Some(true) }),
                text::ByteTokenizer,
                Box::new(qwen::Qwen::new()),
                name,
                None,
            );
            let unit: Arc<dyn router::RouterUnit> =
                Arc::new(service_unit::ServiceUnit::new(core, None));
            unit
        })
        .collect();
    let built = router::Router::new(services, router::RouterConfig::default())
        .expect("the router builds");
    Arc::new(AppState {
        logs: Arc::new(logbuf::LogBuffer::new()),
        ui_state: std::sync::OnceLock::new(),
        models: names
            .iter()
            .map(|name| ModelInfo { name: name.to_string() })
            .collect(),
        engines: Arc::new(std::sync::Mutex::new(Vec::new())),
        tokenizers: Vec::new(),
        router: built,
        grammar: GrammarOptions::default(),
        api_key: String::new(),
        cors_origins: Vec::new(),
        host_names: Vec::new(),
        session_headers: Vec::new(),
        config_text: None,
        settings_view: None,
        health_loading_503: false,
    })
}

/// With several models configured, an unknown name is the raw routes' 404 naming it — the #456
/// single-model fallback serves only a server with one model.
#[tokio::test]
async fn an_unknown_model_is_a_404_when_several_are_configured() {
    let state = state_with_services(&["basalt", "other"]);
    let (status, body) = routed_post(
        state,
        "/apply-template",
        json!({ "model": "nope", "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "The model 'nope' does not exist");
    assert_eq!(body["error"]["code"], "model_not_found");
}

/// A blank model name is not "no name": with one model loaded it is still a 404, because the
/// #456 fallback serves only a non-blank unknown name (a conversation must name its model).
#[tokio::test]
async fn a_blank_model_name_is_a_404_even_with_one_model() {
    let state = state_with_templated_service("basalt");
    let (status, body) = routed_post(
        state,
        "/apply-template",
        json!({ "model": "   ", "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["message"], "The model '   ' does not exist");
}

/// A model-required route with no model and no service registered answers the ServerStarting 503
/// with its Retry-After header — Python's `_starting` (handler.py:330-375).
#[tokio::test]
async fn a_model_required_route_with_no_service_answers_the_starting_503() {
    use tower::ServiceExt; // for `oneshot`
    let req = Request::builder()
        .method("POST")
        .uri("/v1/messages/count_tokens")
        .body(Body::from(
            serde_json::to_vec(&json!({ "messages": [{ "role": "user", "content": "hi" }] }))
                .expect("the body serialises"),
        ))
        .expect("the request builds");
    let resp = build_router(state_with(Vec::new())).oneshot(req).await.unwrap();
    assert_eq!(resp.status().as_u16(), 503);
    assert_eq!(
        resp.headers().get("retry-after").and_then(|v| v.to_str().ok()),
        Some("5")
    );
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["error"]["type"], "server_error");
}

/// The chat routes resolve their model through the router the way handler.py:793-807's shared
/// dispatch does (test_model_name.py's `assert_name_404`): with several models configured, an
/// unknown name is a 404 in the shape of the API called — Anthropic's not_found_error for
/// /v1/messages, the responses model_not_found for /v1/chat/completions and /v1/responses.
#[tokio::test]
async fn the_chat_routes_answer_an_unknown_model_with_the_api_404() {
    let state = state_with_services(&["basalt", "other"]);
    let cases = [
        (
            "/v1/messages",
            json!({ "model": "nope", "messages": [{ "role": "user", "content": "hi" }] }),
        ),
        (
            "/v1/chat/completions",
            json!({ "model": "nope", "messages": [{ "role": "user", "content": "hi" }] }),
        ),
        ("/v1/responses", json!({ "model": "nope", "input": "hi" })),
    ];
    for (path, body) in cases {
        let (status, resp) = routed_post(state.clone(), path, body).await;
        assert_eq!(status, 404, "{path}");
        let want = if path == "/v1/messages" {
            json!({ "type": "error",
                    "error": { "type": "not_found_error", "message": "model: nope" } })
        } else {
            json!({ "error": { "message": "The model 'nope' does not exist",
                               "type": "invalid_request_error", "param": "model",
                               "code": "model_not_found" } })
        };
        assert_eq!(resp, want, "{path}");
    }
}

/// test_model_name.py's `assert_no_name_404`: with several models configured, a request that names
/// no model is a 404 saying the model is required, in the shape of the API called.
#[tokio::test]
async fn the_chat_routes_answer_a_missing_model_with_a_required_404() {
    let state = state_with_services(&["basalt", "other"]);
    let cases = [
        ("/v1/messages", json!({ "messages": [{ "role": "user", "content": "hi" }] })),
        ("/v1/chat/completions", json!({ "messages": [{ "role": "user", "content": "hi" }] })),
        ("/v1/responses", json!({ "input": "hi" })),
    ];
    for (path, body) in cases {
        let (status, resp) = routed_post(state.clone(), path, body).await;
        assert_eq!(status, 404, "{path}");
        let want = if path == "/v1/messages" {
            json!({ "type": "error",
                    "error": { "type": "not_found_error", "message": "model: required" } })
        } else {
            json!({ "error": { "message": "model is required", "type": "invalid_request_error",
                               "param": "model", "code": "model_not_found" } })
        };
        assert_eq!(resp, want, "{path}");
    }
}

/// The body limit `build_router` sets, reproduced. Python's `max_payload` is 256 MiB, but the
/// HTTP stack's default body limit is 2 MiB, so before the fix a body between the two was a 413
/// that Python would have accepted. This one is 3 MiB of non-JSON: within the 256 MiB cap the
/// limit must not refuse it, so the handler answers (400 for the bad JSON), not the limit's 413.
/// Mirrors test_chunked_body.py's oversized-body refusals at the production limit.
#[tokio::test]
async fn a_body_past_the_stacks_default_but_within_the_cap_reaches_the_handler() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let body = vec![b'x'; 3 * 1024 * 1024]; // 3 MiB: past the stack's 2 MiB default, within 256 MiB.
    let (status, _, _) = routed_post_raw(
        state,
        "/v1/chat/completions",
        body,
        &[("Content-Type", "application/json")],
    )
    .await;
    assert_ne!(
        status,
        413,
        "a 3 MiB body is within Python's 256 MiB cap, so the body limit must not refuse it"
    );
}

/// The cap itself: a body past Python's `max_payload` (256 MiB) is a 413 at extraction, before a
/// handler reads it — the stack's body limit standing in for handler_body.py's `_body` cap.
#[tokio::test]
async fn a_body_past_the_cap_is_a_413() {
    let state = state_with_service("basalt", Arc::new(RowEngine { max_context: 4096, alive: Some(true) }));
    let body = vec![b'x'; MAX_PAYLOAD_BYTES + 1]; // One byte past 256 MiB.
    let (status, _, _) = routed_post_raw(
        state,
        "/v1/chat/completions",
        body,
        &[("Content-Type", "application/json")],
    )
    .await;
    assert_eq!(status, 413, "a body past the 256 MiB cap is a 413");
}

#[test]
fn engine_bin_falls_back_beside_the_config() {
    let resolved = resolve_engine_bin(&None, Path::new("/srv/basalt"));
    assert_eq!(resolved, PathBuf::from("/srv/basalt/bin/basalt"));

    let explicit = resolve_engine_bin(&Some("/opt/bin/basalt".to_string()), Path::new("/srv"));
    assert_eq!(explicit, PathBuf::from("/opt/bin/basalt"));
}

/// Send one request through the real router (the axum fallback wiring, not just the pure
/// function) and read its status, JSON body and headers back.
async fn routed(state: Arc<AppState>, method: &str, uri: &str) -> (u16, Value, axum::http::HeaderMap) {
    use tower::ServiceExt; // for `oneshot`
    let req = Request::builder()
        .method(method)
        .uri(uri)
        // The peer address every request carries in production (the connect-info service);
        // a loopback one, as the console's own page reaches the server.
        .extension(axum::extract::ConnectInfo(std::net::SocketAddr::from(([127, 0, 0, 1], 4000))))
        .body(Body::empty())
        .unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body, headers)
}

/// A request no route claimed is refused the way handler.py's do_GET/do_POST tails refuse it,
/// through the real router: 404 for an unknown path, 501 for an unserved family, 405 with
/// `Allow: POST` for a GET on a POST-only route, and OpenAI's shape for an unknown POST /v1/.
#[tokio::test]
async fn a_request_no_route_claimed_is_refused_like_handler_py() {
    // A GET to an unknown path: 404, not found.
    let (status, body, _) = routed(state_with(vec![]), "GET", "/nope").await;
    assert_eq!(status, 404);
    assert_eq!(body, json!({"error": {"message": "not found"}}));

    // A GET to an unserved OpenAI family: 501 naming what the server serves.
    let (status, body, _) = routed(state_with(vec![]), "GET", "/v1/files").await;
    assert_eq!(status, 501);
    assert_eq!(body["error"]["code"], "unsupported_endpoint");

    // A GET to a POST-only route with no GET route: 405 with Allow: POST.
    let (status, body, headers) = routed(state_with(vec![]), "GET", "/v1/completions").await;
    assert_eq!(status, 405);
    assert_eq!(headers.get("Allow").and_then(|v| v.to_str().ok()), Some("POST"));
    assert_eq!(body["error"]["message"], "/v1/completions answers a POST, not a GET");

    // A POST to an unknown /v1/ path: 404 in OpenAI's own shape, which clients parse.
    let (status, body, _) = routed(state_with(vec![]), "POST", "/v1/nope").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["code"], "unknown_url");
    assert_eq!(body["error"]["message"], "Invalid URL (POST /v1/nope)");
}

/// A wrong method on a KNOWN route goes through the same tail refusal (handler.py's do_GET
/// answers a GET on a POST-only route with its JSON 405; do_POST answers an unknown path with
/// its 404), not axum's bare 405.
#[tokio::test]
async fn a_wrong_method_on_a_known_route_is_refused_like_handler_py() {
    // A GET on the registered POST route /v1/chat/completions: the JSON 405, Allow: POST.
    let (status, body, headers) = routed(state_with(vec![]), "GET", "/v1/chat/completions").await;
    assert_eq!(status, 405);
    assert_eq!(headers.get("Allow").and_then(|v| v.to_str().ok()), Some("POST"));
    assert_eq!(
        body["error"]["message"],
        "/v1/chat/completions answers a POST, not a GET"
    );

    // A POST on the GET route /v1/models: an unknown /v1/ path in OpenAI's shape (do_POST's tail).
    let (status, body, _) = routed(state_with(vec![]), "POST", "/v1/models").await;
    assert_eq!(status, 404);
    assert_eq!(body["error"]["code"], "unknown_url");
    assert_eq!(body["error"]["message"], "Invalid URL (POST /v1/models)");

    // A POST on the GET route /health (not /v1/): a plain 404.
    let (status, body, _) = routed(state_with(vec![]), "POST", "/health").await;
    assert_eq!(status, 404);
    assert_eq!(body, json!({"error": {"message": "not found"}}));
}

/// Send one request through the real router with the given request headers and read its status,
/// JSON body and response headers back.
async fn routed_with(
    state: Arc<AppState>,
    method: &str,
    uri: &str,
    headers: &[(&str, &str)],
) -> (u16, Value, axum::http::HeaderMap) {
    use tower::ServiceExt; // for `oneshot`
    let mut builder = Request::builder().method(method).uri(uri);
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let req = builder.body(Body::empty()).unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body, headers)
}

/// A CORS preflight is answered 204 with the CORS headers and no body, for a listed origin — and
/// it is never checked against the API key (handler.py's `do_OPTIONS`).
#[tokio::test]
async fn a_preflight_is_answered_with_the_cors_headers() {
    let state = state_with_access("s3cret", "https://chat.example.com");
    let (status, _, headers) = routed_with(
        state,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("Origin", "https://chat.example.com"),
            ("Access-Control-Request-Headers", "authorization, content-type"),
        ],
    )
    .await;
    assert_eq!(status, 204);
    assert_eq!(
        headers.get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
        Some("https://chat.example.com")
    );
    assert_eq!(
        headers.get("access-control-allow-methods").and_then(|v| v.to_str().ok()),
        Some("GET, POST, OPTIONS")
    );
    // The origin branch adds Vary: Origin.
    assert_eq!(headers.get("vary").and_then(|v| v.to_str().ok()), Some("Origin"));
    // The requested headers are echoed back.
    assert_eq!(
        headers.get("access-control-allow-headers").and_then(|v| v.to_str().ok()),
        Some("authorization, content-type")
    );
    assert_eq!(
        headers.get("access-control-expose-headers").and_then(|v| v.to_str().ok()),
        Some("X-Request-Id")
    );
    assert_eq!(headers.get("content-length").and_then(|v| v.to_str().ok()), Some("0"));
}

/// The CORS headers ride an ordinary answer too, not only a preflight — test_live_usage.py asserts
/// them on `GET /v1/models`.
#[tokio::test]
async fn the_cors_headers_ride_an_ordinary_answer() {
    let state = state_with_access("s3cret", "https://chat.example.com");
    let (status, body, headers) = routed_with(
        state,
        "GET",
        "/v1/models",
        &[
            ("Origin", "https://chat.example.com"),
            ("Authorization", "Bearer s3cret"),
        ],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["object"], "list");
    assert_eq!(
        headers.get("access-control-allow-origin").and_then(|v| v.to_str().ok()),
        Some("https://chat.example.com")
    );
    assert_eq!(headers.get("vary").and_then(|v| v.to_str().ok()), Some("Origin"));
}

/// With an API key set, a request that does not carry it (or carries the wrong one) is refused 401
/// in the OpenAI authentication_error shape; the right key passes. handler.py's `_authorized`.
#[tokio::test]
async fn the_api_key_is_required_once_it_is_set() {
    let state = state_with_access("s3cret", "https://chat.example.com");

    // No key on a non-public GET: 401.
    let (status, body, _) = routed_with(state.clone(), "GET", "/v1/models", &[]).await;
    assert_eq!(status, 401);
    assert_eq!(body["error"]["type"], "authentication_error");
    assert_eq!(body["error"]["message"], "missing or wrong API key");

    // The wrong key: 401.
    let (status, _, _) =
        routed_with(state.clone(), "GET", "/v1/models", &[("Authorization", "Bearer wrong")]).await;
    assert_eq!(status, 401);

    // The right key as a Bearer token: passes.
    let (status, body, _) =
        routed_with(state.clone(), "GET", "/v1/models", &[("Authorization", "Bearer s3cret")]).await;
    assert_eq!(status, 200);
    assert_eq!(body["object"], "list");

    // The right key as the x-api-key header: passes.
    let (status, _, _) =
        routed_with(state.clone(), "GET", "/v1/models", &[("x-api-key", "s3cret")]).await;
    assert_eq!(status, 200);

    // A POST is checked too (do_POST authorises every POST): no key, 401.
    let (status, _, _) = routed_with(state.clone(), "POST", "/v1/chat/completions", &[]).await;
    assert_eq!(status, 401);
}

/// The page and its health checks are answered without a key even when one is set (handler.py's
/// public `do_GET` branches). `/health` is public here; `/v1/models` is not.
#[tokio::test]
async fn the_public_paths_are_answered_without_a_key() {
    let state = state_with_access("s3cret", "https://chat.example.com");
    // GET /health with no key: answered (public), not 401.
    let (status, _, _) = routed_with(state, "GET", "/health", &[]).await;
    assert_eq!(status, 200);
}

/// handler.py:506's `("/health", "/api/health")`: the alias answers exactly what the health
/// check answers — the same status and the same body.
#[tokio::test]
async fn the_api_health_route_is_an_alias_of_health() {
    let state = state_with(vec![]);
    let (status, body, _) = routed(state.clone(), "GET", "/health").await;
    let (alias_status, alias_body, _) = routed(state, "GET", "/api/health").await;
    assert_eq!(status, 200);
    assert_eq!(body["status"], "ok");
    assert_eq!(alias_status, status);
    assert_eq!(alias_body, body);
}

/// The raw response body as text — the documentation pages are HTML, which `routed`'s JSON parse
/// would read as `Null`.
async fn routed_text(state: Arc<AppState>, method: &str, uri: &str) -> String {
    use tower::ServiceExt; // for `oneshot`
    let req = Request::builder().method(method).uri(uri).body(Body::empty()).unwrap();
    let resp = build_router(state).oneshot(req).await.unwrap();
    let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// handler.py's OverHttp.test_the_server_answers_the_spec_and_the_pages: `/openapi.json` answers
/// the whole OpenAPI document, and `/docs` and `/redoc` render the pages that load it. The version
/// is the "0" fallback until the Router's build version lands.
#[tokio::test]
async fn the_server_answers_the_spec_and_the_pages() {
    let state = state_with(vec![]);

    // The API's own document.
    let (status, body, headers) = routed(state.clone(), "GET", "/openapi.json").await;
    assert_eq!(status, 200);
    assert_eq!(body["openapi"], "3.1.0");
    assert_eq!(body["info"]["version"], "0"); // the engine build version lands with the Router
    assert!(body["paths"]["/v1/chat/completions"].is_object());
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );

    // The two pages render the spec by a relative URL and carry _html's frame-ancestors CSP.
    for (path, marker) in [("/docs", "swagger-ui-bundle"), ("/redoc", "redoc.standalone")] {
        let (status, _, headers) = routed_with(state.clone(), "GET", path, &[]).await;
        assert_eq!(status, 200);
        assert_eq!(
            headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("text/html; charset=utf-8")
        );
        assert!(
            headers
                .get(header::CONTENT_SECURITY_POLICY)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .starts_with("frame-ancestors 'self'"),
            "{path} does not carry the frame-ancestors CSP"
        );
        let text = routed_text(state.clone(), "GET", path).await;
        assert!(text.contains(marker), "{path} does not render {marker}");
    }
}

/// handler.py's OverHttp.test_the_pages_need_no_key_but_the_api_does: the API's own document, its
/// two pages and the version stub are public even when a key is set; the keyed API is not.
#[tokio::test]
async fn the_pages_need_no_key_but_the_api_does() {
    let state = state_with_access("k3y", "https://chat.example.com");
    for path in ["/openapi.json", "/docs", "/redoc"] {
        let (status, _, _) = routed_with(state.clone(), "GET", path, &[]).await;
        assert_eq!(status, 200, "{path} should be answered without the key");
    }
    // The version stub is public too, and answers the KoboldCpp shape clients expect.
    let (status, body, _) = routed_with(state.clone(), "GET", "/api/extra/version", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(body["result"], "KoboldCpp");
    assert_eq!(body["version"], "1.122.1-basalt-raw");
    // The keyed API without its key: 401.
    let (status, _, _) = routed_with(state, "GET", "/v1/models", &[]).await;
    assert_eq!(status, 401);
}

/// handler.py's console static surface over the real router: the shell at "/" and "/api-monitor",
/// the fonts and the web assets served by their type and cache control, and the 404s for a wrong
/// extension, a missing file and a path separator. The real files under serve/web/ are read.
#[tokio::test]
async fn the_console_and_its_assets_are_served() {
    let state = state_with(vec![]);

    // The console shell: index.html, as HTML.
    for path in ["/", "/api-monitor"] {
        let (status, _, headers) = routed_with(state.clone(), "GET", path, &[]).await;
        assert_eq!(status, 200, "{path} should serve the console shell");
        assert_eq!(
            headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
            Some("text/html; charset=utf-8")
        );
        let text = routed_text(state.clone(), "GET", path).await;
        assert!(text.contains("<html"), "{path} does not serve an HTML page");
    }

    // A font and a web asset, served by their type with their cache control.
    let (status, _, headers) =
        routed_with(state.clone(), "GET", "/fonts/geist-latin-wght.woff2", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("font/woff2")
    );
    assert_eq!(
        headers.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("max-age=86400")
    );

    let (status, _, headers) = routed_with(state.clone(), "GET", "/web/app.css", &[]).await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("text/css; charset=utf-8")
    );
    assert_eq!(
        headers.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );

    // The 404s: a wrong extension, a missing file, and a path separator.
    for path in ["/web/notes.txt", "/web/nonexistent.css", "/fonts/OFL.txt", "/web/sub/app.css"] {
        let (status, body, _) = routed(state.clone(), "GET", path).await;
        assert_eq!(status, 404, "{path} should be a 404");
        assert_eq!(body, json!({"error": {"message": "not found"}}));
    }
}

/// test_salty_api.py::Routes.test_search_and_read: the docs search answers the
/// `{"results": [...]}` envelope whose hits carry exactly path/heading/snippet, and the docs
/// read answers one section of a page; the empty query, the paths escaping docs/ and the
/// unknown section are refused with the statuses `_salty` gives them. The real docs/ tree is
/// searched, as the Python test's server does.
#[tokio::test]
async fn the_docs_search_and_read_are_served() {
    let state = state_with(vec![]);

    // A search: 200 with at most TOP results, each a path/heading/snippet.
    let (status, body, headers) = routed(state.clone(), "GET", "/api/docs/search?q=gpu-mode%20peer").await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    let results = body["results"].as_array().expect("results is a list");
    assert!(results.len() <= crate::docs_api::TOP);
    assert!(!results.is_empty(), "gpu-mode peer matches the real docs tree");
    let hit = results[0].as_object().expect("a hit is an object");
    assert_eq!(hit.len(), 3, "a hit carries exactly path, heading and snippet");
    for key in ["path", "heading", "snippet"] {
        assert!(results[0][key].is_string(), "a hit carries {key}");
    }

    // A read of one section: 200, the section's content, the read's own shape.
    let (status, body, _) = routed(
        state.clone(),
        "GET",
        "/api/docs/read?path=configuration/gpus.md&section=Peer%20mode",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(body["path"], "configuration/gpus.md");
    assert_eq!(body["section"], "Peer mode");
    assert_eq!(body["truncated"], false);
    assert!(body["content"].as_str().unwrap().starts_with("## Peer mode"));

    // The refusals `_salty` gives: an empty query, a path escaping docs/, an absolute path,
    // an unknown section.
    let (status, body, _) = routed(state.clone(), "GET", "/api/docs/search?q=").await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "q is empty: give words to search for");

    let (status, body, _) = routed(state.clone(), "GET", "/api/docs/read?path=..%2Fserve%2Fserver.py").await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "path must be a .md file under docs/");

    let (status, body, _) = routed(state.clone(), "GET", "/api/docs/read?path=%2Fetc%2Fpasswd").await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["message"], "path must be a .md file under docs/");

    let (status, body, _) = routed(state.clone(), "GET", "/api/docs/read?path=running.md&section=zzz").await;
    assert_eq!(status, 404);
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .starts_with("no section 'zzz' in running.md"),
        "{}",
        body["error"]["message"]
    );
}

/// test_salty_api.py::Routes.test_auth: the docs routes are authorised like the other /api/
/// routes — 401 without the key, 200 with it. The gate does the check; these paths are not
/// public.
#[tokio::test]
async fn the_docs_routes_need_the_key_once_it_is_set() {
    let state = state_with_access("secret", "https://chat.example.com");
    for uri in ["/api/docs/search?q=peer", "/api/docs/read?path=running.md"] {
        let (status, _, _) = routed_with(state.clone(), "GET", uri, &[]).await;
        assert_eq!(status, 401, "{uri} should need the key");
        let (status, _, _) =
            routed_with(state.clone(), "GET", uri, &[("Authorization", "Bearer secret")]).await;
        assert_eq!(status, 200, "{uri} should answer with the key");
    }
}

// ---- The status surface: /status, /metrics, /slots, /v1/status ----

/// The idle service the status tests below share: one real service over the scripted engine.
fn idle_service_state() -> Arc<AppState> {
    state_with_service(
        "basalt",
        Arc::new(RowEngine {
            max_context: 4096,
            alive: Some(true),
        }),
    )
}

/// test_status_endpoint.py's `test_idle_shows_no_phase`: an idle service reports no phase and
/// no generated tokens — the shown model's status body at rest.
#[tokio::test]
async fn the_status_endpoint_reports_an_idle_service() {
    let (status, body, _) = routed(idle_service_state(), "GET", "/status").await;
    assert_eq!(status, 200);
    assert_eq!(body["busy"], json!(false));
    assert!(body["phase"].is_null(), "an idle service has no phase");
    assert_eq!(body["generated"], json!(0));
}

/// The starting guard on the status routes: with no model registered, handler.py's `shown`
/// raises `ServerStarting` and `_starting` answers a 503 with `Retry-After` — on `/status`,
/// `/slots` and the JSON `/metrics`. `/v1/status` is the exception: Python's conditional
/// answers the `{"service": "basalt"}` placeholder with a 200.
#[tokio::test]
async fn the_status_routes_are_a_503_while_the_server_starts() {
    let state = state_with(vec![]);
    for path in ["/status", "/slots", "/metrics", "/props"] {
        let (status, body, headers) = routed(state.clone(), "GET", path).await;
        assert_eq!(status, 503, "{path} should be a 503 while starting");
        assert_eq!(body["error"]["type"], json!("server_error"), "{path}");
        assert_eq!(
            headers.get(header::RETRY_AFTER).and_then(|v| v.to_str().ok()),
            Some("5"),
            "{path} should carry the Retry-After"
        );
    }
    let (status, body, _) = routed(state, "GET", "/v1/status").await;
    assert_eq!(status, 200, "/v1/status answers the placeholder, not the guard");
    assert_eq!(body["service"], json!("basalt"));
    assert_eq!(body["models"], json!([]));
    assert!(body["engine"].is_null());
    assert!(body["swap"].is_null());
}

/// test_metrics.py's `test_the_contract` (its stable figures): the JSON report of the shown
/// model states the engine and an idle live block.
#[tokio::test]
async fn the_metrics_endpoint_reports_the_shown_model() {
    let (status, body, headers) = routed(idle_service_state(), "GET", "/metrics").await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    assert_eq!(body["engine"]["model"], json!("basalt"));
    assert_eq!(body["engine"]["max_context"], json!(4096));
    assert_eq!(body["live"]["queued"], json!(0));
}

/// An unknown `?model=` is a 404 on both paths — handler.py's "model not found"; a known one
/// answers its own report.
#[tokio::test]
async fn an_unknown_model_on_metrics_is_a_404() {
    let state = idle_service_state();
    for path in ["/metrics?model=nope", "/metrics?model=nope&format=prometheus"] {
        let (status, body, _) = routed(state.clone(), "GET", path).await;
        assert_eq!(status, 404, "{path}");
        assert_eq!(body["error"]["message"], json!("model not found"), "{path}");
    }
    let (status, body, _) = routed(state.clone(), "GET", "/metrics?model=basalt").await;
    assert_eq!(status, 200);
    assert_eq!(body["engine"]["model"], json!("basalt"));
    let (status, _, headers) =
        routed(state, "GET", "/metrics?model=basalt&format=prometheus").await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some(prometheus::CONTENT_TYPE)
    );
}

/// test_prometheus.py's scrape path at the endpoint: `?format=prometheus` answers the text
/// exposition with its content type and no-cache, and test_kv_metrics.py's
/// `test_both_refusal_reasons_read_zero_before_any`: both KV refusal reasons render zero
/// before any request.
#[tokio::test]
async fn the_metrics_endpoint_renders_prometheus_text() {
    let state = idle_service_state();
    let (status, _, headers) = routed(state.clone(), "GET", "/metrics?format=prometheus").await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some(prometheus::CONTENT_TYPE)
    );
    assert_eq!(
        headers.get(header::CACHE_CONTROL).and_then(|v| v.to_str().ok()),
        Some("no-cache")
    );
    let text = routed_text(state, "GET", "/metrics?format=prometheus").await;
    assert!(text.ends_with('\n'), "the exposition ends with a newline");
    assert!(text.contains("# TYPE basalt_requests_running gauge"));
    assert!(text
        .contains("basalt_kv_refused_total{model_name=\"basalt\",reason=\"admit\"} 0"));
    assert!(text
        .contains("basalt_kv_refused_total{model_name=\"basalt\",reason=\"grow\"} 0"));
}

/// test_prometheus.py's `test_accept_header_negotiation` at the endpoint: a scraper's Accept
/// header reads the text exposition; a JSON client keeps JSON.
#[tokio::test]
async fn the_metrics_endpoint_negotiates_on_the_accept_header() {
    let state = idle_service_state();
    let (status, _, headers) = routed_with(
        state.clone(),
        "GET",
        "/metrics",
        &[("Accept", "text/plain;version=0.0.4")],
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some(prometheus::CONTENT_TYPE)
    );
    let (status, body, headers) =
        routed_with(state, "GET", "/metrics", &[("Accept", "application/json")]).await;
    assert_eq!(status, 200);
    assert_eq!(
        headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()),
        Some("application/json")
    );
    assert_eq!(body["engine"]["model"], json!("basalt"));
}

/// The slot rows: handler.py's `/slots` answers the shown model's rows as a JSON array.
#[tokio::test]
async fn the_slots_endpoint_answers_the_slot_rows() {
    let (status, body, _) = routed(idle_service_state(), "GET", "/slots").await;
    assert_eq!(status, 200);
    assert!(body.is_array(), "the slot rows are a JSON array");
}

/// The `/v1/status` fold: the shown model's `v1_status` under the engine version, the model
/// list, the swap and the router's extra fields — with no registry, no startup block rides.
#[tokio::test]
async fn the_v1_status_endpoint_folds_the_router_state() {
    let (status, body, _) = routed(idle_service_state(), "GET", "/v1/status").await;
    assert_eq!(status, 200);
    assert_eq!(body["service"], json!("basalt"));
    assert_eq!(body["models"][0]["id"], json!("basalt"));
    assert!(body["swap"].is_null(), "no swap has run");
    assert!(body["engine"].is_null(), "the test engine states no build");
    assert!(body.get("startup").is_none(), "no registry is attached");
}

/// The API key gates the status routes like every non-public GET — handler.py's
/// `_authorized` on `do_GET`.
#[tokio::test]
async fn the_status_routes_carry_the_api_key() {
    let state = state_with_access("secret", "https://chat.example.com");
    for path in ["/status", "/metrics", "/slots", "/props", "/v1/status"] {
        let (status, _, _) = routed_with(state.clone(), "GET", path, &[]).await;
        assert_eq!(status, 401, "{path} should need the key");
        let (status, _, _) = routed_with(
            state.clone(),
            "GET",
            path,
            &[("Authorization", "Bearer secret")],
        )
        .await;
        assert_ne!(status, 401, "{path} should answer with the key");
    }
}

#[test]
fn non_pool_gpu_args_rewrites_plan_cards_mode_and_share() {
    let raw = vec![
        "--model".into(),
        "m.basalt".into(),
        "--gpu".into(),
        "1,2".into(),
        "--gpu-mode".into(),
        "old".into(),
        "--gpu-share".into(),
        "0.2,0.8".into(),
        "--grammar".into(),
        "on".into(),
    ];
    let plan = json!({
        "devices": "1,2",
        "cards": [{"smi": 1}, {"smi": 2}],
    });
    let out = non_pool_gpu_args(&raw, &plan, &json!("split"), &json!("0.6,0.4"));
    assert_eq!(
        out,
        vec![
            "--model",
            "m.basalt",
            "--grammar",
            "on",
            "--gpu",
            "0,1",
            "--gpu-mode",
            "split",
            "--gpu-share",
            "0.6,0.4",
        ]
    );
    // Single-card non-pool plan maps raw GPU index 1 to logical 0 (CUDA_VISIBLE_DEVICES=1).
    let single = json!({ "devices": "1", "cards": [{"smi": 1}] });
    let out_single = non_pool_gpu_args(&["--gpu".into(), "1".into()], &single, &Value::Null, &Value::Null);
    assert_eq!(out_single, vec!["--gpu", "0"]);
}

#[test]
fn announcer_runs_slot_table_and_video_once_and_weights_every_load() {
    struct AnnEngine;
    impl service_core::EngineFacts for AnnEngine {
        fn max_context(&self) -> u64 {
            32768
        }
        fn batch(&self) -> u64 {
            4
        }
    }
    struct AnnVision;
    impl vision::VisionEngine for AnnVision {
        fn encode_images(
            &mut self,
            _jobs: &[(PathBuf, PathBuf)],
            _register: bool,
        ) -> Result<Vec<String>, String> {
            Ok(vec![])
        }
        fn encode_video(&mut self, _v: &Path, _o: &Path, _w: &str) -> Result<String, String> {
            Ok("OK 0 0 0 0".into())
        }
        fn video_state(&self) -> Option<String> {
            Some("on FFmpeg ok".into())
        }
    }
    let mut v = vision::Vision::new(false);
    v.in_engine = true;
    v.engine = Some(Box::new(AnnVision));
    let announcer = make_announcer(
        "qwen4".into(),
        false,
        true,
        "elastic".into(),
        Some(8),
        true,
        Arc::new(AnnEngine),
        Some(Arc::new(std::sync::Mutex::new(v))),
    );
    // Smoke-verify both first load and reload execute cleanly without panicking.
    announcer();
    announcer();
    warn_tight_ram_with_total(Some(12000), Some(16000));
    warn_tight_ram_with_total(Some(4000), Some(32000));
}

#[cfg(unix)]
fn write_fake_delay_engine(dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake_delay_engine.sh");
    std::fs::write(
        &script,
        "#!/bin/sh\n\
         echo 'READY 4096 stop'\n\
         while IFS= read -r line; do\n\
           case \"$line\" in\n\
             TRIM) sleep 1.2; echo 'TRIM before_mib=100 after_mib=200' ;;\n\
             QUIT) sleep 1.2; exit 0 ;;\n\
           esac\n\
         done\n",
    )
    .unwrap();
    let mut perms = std::fs::metadata(&script).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&script, perms).unwrap();
    script
}

#[cfg(unix)]
#[test]
fn trim_and_unload_plus_concurrent_models_do_not_deadlock_on_two_workers() {
    use std::time::Duration;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let dir = std::env::temp_dir().join(format!("basalt_deadlock_repro_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = write_fake_delay_engine(&dir);

        let logs = Arc::new(logbuf::LogBuffer::new());
        let eng = engine::start(&script, &[], None, None, Arc::clone(&logs), None)
            .await
            .expect("fake engine started");
        let eng_arc: Arc<dyn crate::service_core::EngineFacts> = Arc::new(eng);
        let core = crate::service_core::ServiceCore::new(
            Arc::clone(&eng_arc),
            crate::text::ByteTokenizer,
            Box::new(qwen::Qwen::new()),
            "m",
            None,
        );
        let unit: Arc<dyn router::RouterUnit> = Arc::new(service_unit::ServiceUnit::new(core, None));
        let router = router::Router::new(vec![unit], router::RouterConfig::default()).unwrap();
        let state = Arc::new(AppState {
            logs,
            ui_state: std::sync::OnceLock::new(),
            models: vec![ModelInfo { name: "m".into() }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: Vec::new(),
            router,
            grammar: GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        });

        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        async fn http_req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> String {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = if body.is_empty() {
                format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", addr.port())
            } else {
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nSec-Fetch-Site: same-origin\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    addr.port(),
                    body.len()
                )
            };
            stream.write_all(req.as_bytes()).await.unwrap();
            let mut out = Vec::new();
            stream.read_to_end(&mut out).await.unwrap();
            String::from_utf8_lossy(&out).into_owned()
        }

        // Phase 1: POST /v1/trim (1.2s delay in fake engine) + 2x GET /v1/models + GET /health.
        let trim_task = tokio::spawn(async move {
            http_req(addr, "POST", "/v1/trim", "{}").await
        });
        tokio::time::sleep(Duration::from_millis(120)).await;
        let t0 = std::time::Instant::now();
        let (m1, m2, h) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(
                http_req(addr, "GET", "/v1/models", ""),
                http_req(addr, "GET", "/v1/models", ""),
                http_req(addr, "GET", "/health", ""),
            )
        })
        .await
        .expect("DEADLOCK: /v1/models or /health timed out during /v1/trim");
        assert!(t0.elapsed() < Duration::from_millis(900), "/v1/models or /health stalled behind /v1/trim: {:?}", t0.elapsed());
        assert!(m1.starts_with("HTTP/1.1 200") && m2.starts_with("HTTP/1.1 200"), "models: {m1} / {m2}");
        assert!(h.starts_with("HTTP/1.1 200"), "health: {h}");
        let trim_resp = tokio::time::timeout(Duration::from_secs(5), trim_task)
            .await
            .expect("DEADLOCK: /v1/trim never returned")
            .unwrap();
        assert!(trim_resp.starts_with("HTTP/1.1 200"), "trim: {trim_resp}");
        assert!(trim_resp.contains("after_mib"), "trim body: {trim_resp}");

        // Phase 2: POST /unload (1.2s delay before exit on QUIT) + 2x GET /v1/models + GET /health.
        let unload_task = tokio::spawn(async move {
            http_req(addr, "POST", "/unload", "{}").await
        });
        tokio::time::sleep(Duration::from_millis(120)).await;
        let t1 = std::time::Instant::now();
        let (m1, m2, h) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(
                http_req(addr, "GET", "/v1/models", ""),
                http_req(addr, "GET", "/v1/models", ""),
                http_req(addr, "GET", "/health", ""),
            )
        })
        .await
        .expect("DEADLOCK: /v1/models or /health timed out during /unload");
        assert!(t1.elapsed() < Duration::from_millis(900), "/v1/models or /health stalled behind /unload: {:?}", t1.elapsed());
        assert!(m1.starts_with("HTTP/1.1 200") && m2.starts_with("HTTP/1.1 200"), "models: {m1} / {m2}");
        assert!(h.starts_with("HTTP/1.1 200"), "health: {h}");
        let unload_resp = tokio::time::timeout(Duration::from_secs(5), unload_task)
            .await
            .expect("DEADLOCK: /unload never returned")
            .unwrap();
        assert!(unload_resp.starts_with("HTTP/1.1 200"), "unload: {unload_resp}");

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    });
}

#[test]
fn sleep_wake_unload_do_not_deadlock_on_two_workers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    struct SlowControlEngine {
        asleep: AtomicBool,
    }
    impl crate::service_core::EngineFacts for SlowControlEngine {
        fn max_context(&self) -> u64 {
            4096
        }
        fn alive(&self) -> Option<bool> {
            Some(true)
        }
        fn asleep(&self) -> bool {
            self.asleep.load(Ordering::SeqCst)
        }
        fn can_sleep(&self) -> bool {
            true
        }
        fn supports_unload(&self) -> bool {
            true
        }
        fn sleep(
            &self,
            _ram_check: &dyn Fn() -> Result<(), crate::errors::ControlFailure>,
        ) -> Result<(), crate::errors::ControlFailure> {
            std::thread::sleep(Duration::from_millis(800));
            self.asleep.store(true, Ordering::SeqCst);
            Ok(())
        }
        fn wake(
            &self,
            _vram_check: &dyn Fn(Option<&std::collections::HashMap<u32, u64>>) -> Option<String>,
        ) -> Result<(), crate::errors::ServerFailure> {
            std::thread::sleep(Duration::from_millis(800));
            self.asleep.store(false, Ordering::SeqCst);
            Ok(())
        }
        fn unload(&self) -> Result<(), crate::errors::ServerFailure> {
            std::thread::sleep(Duration::from_millis(800));
            Ok(())
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let eng = Arc::new(SlowControlEngine {
            asleep: AtomicBool::new(false),
        });
        let core = crate::service_core::ServiceCore::new(
            eng as Arc<dyn crate::service_core::EngineFacts>,
            crate::text::ByteTokenizer,
            Box::new(qwen::Qwen::new()),
            "m",
            None,
        );
        let unit: Arc<dyn router::RouterUnit> = Arc::new(service_unit::ServiceUnit::new(core, None));
        let router = router::Router::new(vec![unit], router::RouterConfig::default()).unwrap();
        let state = Arc::new(AppState {
            logs: Arc::new(logbuf::LogBuffer::new()),
            ui_state: std::sync::OnceLock::new(),
            models: vec![ModelInfo { name: "m".into() }],
            engines: Arc::new(std::sync::Mutex::new(Vec::new())),
            tokenizers: Vec::new(),
            router,
            grammar: GrammarOptions::default(),
            api_key: String::new(),
            cors_origins: Vec::new(),
            host_names: Vec::new(),
            session_headers: Vec::new(),
            config_text: None,
            settings_view: None,
            health_loading_503: false,
        });
        let app = build_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(
                listener,
                app.into_make_service_with_connect_info::<std::net::SocketAddr>(),
            )
            .await;
        });

        async fn req(addr: std::net::SocketAddr, method: &str, path: &str, body: &str) -> String {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let raw = if body.is_empty() {
                format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", addr.port())
            } else {
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nSec-Fetch-Site: same-origin\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    addr.port(),
                    body.len()
                )
            };
            stream.write_all(raw.as_bytes()).await.unwrap();
            let mut out = Vec::new();
            stream.read_to_end(&mut out).await.unwrap();
            String::from_utf8_lossy(&out).into_owned()
        }

        for path in ["/sleep", "/wake", "/v1/unload"] {
            let ctl = tokio::spawn(async move { req(addr, "POST", path, "{}").await });
            tokio::time::sleep(Duration::from_millis(100)).await;
            let t0 = std::time::Instant::now();
            let (m1, m2, h) = tokio::time::timeout(Duration::from_secs(2), async {
                tokio::join!(
                    req(addr, "GET", "/v1/models", ""),
                    req(addr, "GET", "/v1/models", ""),
                    req(addr, "GET", "/health", ""),
                )
            })
            .await
            .unwrap_or_else(|_| panic!("DEADLOCK during {path}"));
            assert!(
                t0.elapsed() < Duration::from_millis(500),
                "{path} blocked /v1/models or /health for {:?}",
                t0.elapsed()
            );
            assert!(m1.starts_with("HTTP/1.1 200") && m2.starts_with("HTTP/1.1 200"));
            assert!(h.starts_with("HTTP/1.1 200"));
            let resp = tokio::time::timeout(Duration::from_secs(4), ctl)
                .await
                .unwrap_or_else(|_| panic!("{path} timed out"))
                .unwrap();
            assert!(resp.starts_with("HTTP/1.1 200"), "{path}: {resp}");
        }
        server.abort();
    });
}

#[cfg(unix)]
#[test]
fn startup_error_after_install_srv_tee_is_never_lost() {
    const CHILD_ENV: &str = "BASALT_TEE_EXIT_CHILD";
    const MSG: &str = "[server] error: synthetic startup failure after tee install";
    if std::env::var_os(CHILD_ENV).is_some() {
        let logs = Arc::new(logbuf::LogBuffer::new());
        logbuf::install_srv_tee(logs);
        eprintln!("{MSG}");
        exit_with(2);
    }
    let exe = std::env::current_exe().unwrap();
    for i in 0..20 {
        let out = std::process::Command::new(&exe)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "tests::startup_error_after_install_srv_tee_is_never_lost",
                "--nocapture",
            ])
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "run {i}: unexpected status {:?}", out.status);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(MSG),
            "run {i}/20 lost startup error on stderr! got: {stderr:?}"
        );
    }
}
