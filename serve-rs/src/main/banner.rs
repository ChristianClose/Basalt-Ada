#[allow(unused_imports)]
use super::*;

/// **a.sampling_launch}` — the model file's `sampling` block with the launch flags that name these
/// keys set over it, which the service then applies to the fields a request leaves out
/// (`ServiceCore::with_defaults`, service.py:73). A bad model-file value refuses the start, as
/// Python's `SystemExit` does. `launch` is that model's `a.sampling_launch`: the sampling keys the
/// command line and the config file set for it, which `parse_settings` collects (config.py:408)
/// into the namespace; the start reads it back per model (server.py:766's `m = checked[i][0]`).
pub(crate) fn sampling_defaults_for(model: &config::ConfiguredModel, launch: &Map<String, Value>) -> Map<String, Value> {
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
pub(crate) fn more_samplers_refusal(defaults: &Map<String, Value>) -> Option<String> {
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
pub(crate) fn more_samplers_unsupported(known: &Option<std::collections::HashSet<String>>) -> bool {
    match known {
        None => true,
        Some(flags) => !flags.contains("--more-samplers"),
    }
}

/// The per-model service flags Python's `build_model` sets on the service (server.py:470-486),
/// read off the model's own namespace — server.py:766's `m = checked[i][0]`, not settings[0]'s,
/// because they are per-model. Pure data: the namespace's values in, the service's fields out.
#[derive(Clone)]
pub(crate) struct ModelServiceFlags {
    /// server.py:472 `fit_max_tokens=a.fit_max_tokens`: clamp max_tokens to the remaining
    /// context instead of refusing with a 400.
    pub(crate) fit_max_tokens: bool,
    /// server.py:472 `grammar=a.grammar`.
    pub(crate) grammar: bool,
    /// server.py:473 `grammar_engine=bool(a.mock_engine or has_grammar)`.
    pub(crate) grammar_engine: bool,
    /// server.py:475 `gbnf_grammar=gbnf_grammar` — server.py:400's `a.gbnf_grammar == "on"`.
    pub(crate) gbnf_grammar: bool,
    /// server.py:474's first link: the launch's `--video-max-tokens`, `None` when it sets none.
    /// The fallback chain resolves where the boot task has the dialect loaded.
    pub(crate) video_max_tokens: Option<i64>,
    /// server.py:477 `svc.idle_unload_s = a.idle_unload or 0`.
    pub(crate) idle_unload_s: f64,
    /// server.py:478 `svc.idle_sleep_s = a.idle_sleep or 0`.
    pub(crate) idle_sleep_s: f64,
    /// server.py:479 `svc.min_free_vram_mib = a.min_free_vram_mib or 0`.
    pub(crate) min_free_vram_mib: i64,
    /// server.py:480 `svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0`.
    pub(crate) reasoning_budget_tokens: i64,
    /// server.py:481 `svc.reasoning_wrap_up_mode = a.reasoning_wrap_up` (default "model").
    pub(crate) reasoning_wrap_up_mode: String,
    /// server.py:482 `svc.answer_room = a.answer_room` — the namespace holds the answer-room
    /// converter's output: the string "auto" or an integer (config.rs's `ConverterKind::AnswerRoom`).
    pub(crate) answer_room: service_core::AnswerRoom,
    /// server.py:483 `svc.reasoning_effort = a.reasoning_effort` (the lower converter; unset: None).
    pub(crate) reasoning_effort: Option<String>,
    /// server.py:484 `svc.thinking_loop_tokens = a.thinking_loop_tokens` (default 256).
    pub(crate) thinking_loop_tokens: i64,
    /// server.py:485 `svc.thinking_max_codeblocks = a.thinking_max_codeblocks` (default 0).
    pub(crate) thinking_max_codeblocks: i64,
    /// server.py:486 `svc.force_call_on_reopen = a.force_call_on_reopen`.
    pub(crate) force_call_on_reopen: bool,
    /// server.py:715-716: announcer slot-table inputs.
    pub(crate) kv_pool: String,
    pub(crate) max_running: Option<i64>,
    pub(crate) max_running_cards: bool,
}

/// `model_service_flags` over one model's namespace. `has_grammar` is the engine-flag probe's
/// answer — server.py:425's `known is not None and "--grammar" in known` — which server.py:473's
/// `grammar_engine=bool(a.mock_engine or has_grammar)` reads with the model's own `--mock-engine`.
pub(crate) fn model_service_flags(args: &config::Namespace, has_grammar: bool) -> ModelServiceFlags {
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
        kv_pool: args
            .get("kv_pool")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("elastic")
            .to_string(),
        max_running: args
            .get("max_running")
            .and_then(Value::as_i64)
            .filter(|n| *n > 0),
        max_running_cards: args
            .get("max_running_cards")
            .and_then(Value::as_array)
            .is_some_and(|a| !a.is_empty()),
    }
}

/// server.py:482's `svc.answer_room = a.answer_room`: the namespace holds the answer-room
/// converter's output — the string "auto" or an integer (config.rs's `ConverterKind::AnswerRoom`,
/// which stores `Value::String("auto")` or `Value::Number`). Python's `config.answer_room` reads
/// the same two forms; anything else, the unset Null included, is `Auto`, the table's default.
pub(crate) fn answer_room_of(value: Option<&Value>) -> service_core::AnswerRoom {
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
pub(crate) fn video_max_tokens_of(launch: Option<i64>, dialect_value: i64) -> i64 {
    launch
        .filter(|value| *value != 0)
        .or_else(|| (dialect_value != 0).then_some(dialect_value))
        .unwrap_or(vision::VIDEO_MAX_TOKENS as i64)
}

/// Python's server.py:405-406 with `drop_sidecar_vision` (:326-332): `--lazy` on a
/// single-model start drops a sidecar image encoder — only a sidecar holds VRAM
/// before the first request; a dynamic (in-engine) encoder stays, and with several models sharing a config the
/// sidecars stay too.
pub(crate) fn lazy_drops_sidecar(lazy: bool, multi: bool, plan: &config::VisionPlan) -> bool {
    lazy && !multi && matches!(plan, config::VisionPlan::Sidecar(_))
}

/// server.py:96-100 `grammar_entry`: (on, origin) for the startup line when the command line or
/// the config file set grammar; None for the default, which the line then does not show. The words
/// are matched exactly, as Python's `w in names` does — `--grammar=on` is not `--grammar`.
pub(crate) fn grammar_entry_of(on: bool, cli: &[String], used: &[String]) -> Option<(bool, String)> {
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
pub(crate) fn banner_shown(items: &[String], shared: &[String]) -> Vec<String> {
    items
        .iter()
        .filter(|item| !shared.contains(item))
        .cloned()
        .collect()
}

/// server.py:755-756: the items every model carries, and only with several models — one model's
/// items are all its own (`if len(ok) > 1 else []`).
pub(crate) fn shared_items_of(items: &[Vec<String>]) -> Vec<String> {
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
pub(crate) fn banner_width_of(names: &[String]) -> usize {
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
pub(crate) fn banner_start_lines(skipped: &[String]) -> Vec<String> {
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
pub(crate) fn banner_vision_of(model: &config::ConfiguredModel) -> Option<Value> {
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
pub(crate) fn kv_hint(words: &[String]) -> String {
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
pub(crate) fn vision_gpu_cfg(plan_devices: Option<&Value>, model_gpu: &Value) -> Value {
    json!({ "gpu": plan_devices.filter(|v| !v.is_null()).unwrap_or(model_gpu) })
}

/// Python's check_model (server.py:285): `cfg["gpu_smi"] = [c.get("smi", -1) for c in
/// plan.get("cards") or []]` — the plan's cards' nvidia-smi numbers, -1 where the engine
/// named none. None when the plan carries no cards at all.
pub(crate) fn plan_smi_of(plan: &Value) -> Option<Vec<i64>> {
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
pub(crate) fn plan_note_lines(plan: &Value) -> Vec<String> {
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
pub(crate) fn max_payload_bytes(mib: i64) -> Result<usize, String> {
    if mib < 1 {
        return Err(format!("--max-payload-mib {mib} must be at least 1"));
    }
    Ok((mib as usize) << 20)
}

/// server.py:470-486: the per-model service flags onto the service. `video_max_tokens` is the
/// resolved fallback chain (server.py:474), not the raw launch value.
pub(crate) fn apply_model_service_flags<T>(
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
pub(crate) fn pricing_cli_of(cli: &[String]) -> std::collections::HashSet<String> {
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
pub(crate) struct LaunchPricing {
    pub(crate) cost_in: f64,
    pub(crate) cost_out: f64,
    pub(crate) cost_cache_write: Option<f64>,
    pub(crate) cost_cache_hit: Option<f64>,
}

pub(crate) fn launch_pricing_of(a: &config::Namespace) -> LaunchPricing {
    LaunchPricing {
        cost_in: a.get("cost_in").and_then(Value::as_f64).unwrap_or(0.0),
        cost_out: a.get("cost_out").and_then(Value::as_f64).unwrap_or(0.0),
        cost_cache_write: a.get("cost_cache_write").and_then(Value::as_f64),
        cost_cache_hit: a.get("cost_cache_hit").and_then(Value::as_f64),
    }
}

/// server.py:786-789's four assignments onto the service, set before the saved counters load so a
/// price the command line names is not restored over the file's.
pub(crate) fn apply_launch_pricing<T>(core: &mut service_core::ServiceCore<T>, pricing: &LaunchPricing)
where
    T: service_core::CoreTokenizer + text::ControlSource + text::DetokSource,
{
    core.cost_input_per_million = pricing.cost_in;
    core.cost_output_per_million = pricing.cost_out;
    core.cost_cache_write_per_million = pricing.cost_cache_write;
    core.cost_cache_hit_per_million = pricing.cost_cache_hit;
}

/// server.py:82-93: warn when less than 6 GiB of host RAM remains beside the expert arena.
pub(crate) fn warn_tight_ram_with_total(arena_mib: Option<i64>, total_mib: Option<i64>) {
    let (Some(arena), Some(total)) = (arena_mib, total_mib) else {
        return;
    };
    if arena <= 0 || total <= 0 {
        return;
    }
    let total_gib = total as f64 / 1024.0;
    let left_gib = total_gib - arena as f64 / 1024.0;
    if left_gib < 6.0 {
        println!(
            "{}",
            console::tagged(
                "warning",
                &format!("low RAM: {left_gib:.1} of {total_gib:.0} GB left after experts")
            )
        );
    }
}

/// server.py:286-290: rewrite non-pool engine args to match the engine's `--gpu-plan` answer:
/// strip raw `--gpu`/`--gpu-mode`/`--gpu-share`, append `--gpu 0,1,...` (`0..cards.len()`), and
/// append `--gpu-mode`/`--gpu-share` when set.
pub(crate) fn non_pool_gpu_args(
    args: &[String],
    plan: &Value,
    gpu_mode: &Value,
    gpu_share: &Value,
) -> Vec<String> {
    let mut out = gpu_pool::strip_gpu_flags(args);
    let n_cards = plan
        .get("cards")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if n_cards > 0 {
        let mapped: Vec<String> = (0..n_cards).map(|i| i.to_string()).collect();
        out.push("--gpu".to_string());
        out.push(mapped.join(","));
    }
    for (flag, val) in [
        ("--gpu-mode", vision::gpu_text(gpu_mode)),
        ("--gpu-share", vision::gpu_text(gpu_share)),
    ] {
        if !val.is_empty() {
            out.push(flag.to_string());
            out.push(val);
        }
    }
    out
}

/// server.py:704-727: post-weights-load announcer printing the RAM warning (once), slot table
/// (once, when batched), weights line (every load), and encoder video capability (once).
#[allow(clippy::too_many_arguments)]
pub(crate) fn make_announcer(
    model_name: String,
    multi: bool,
    mock_engine: bool,
    kv_pool: String,
    requested: Option<i64>,
    has_video_pad: bool,
    engine: Arc<dyn service_core::EngineFacts>,
    vision: Option<Arc<std::sync::Mutex<vision::Vision>>>,
) -> Arc<dyn Fn() + Send + Sync> {
    let first_load = std::sync::atomic::AtomicBool::new(true);
    let said_video = std::sync::atomic::AtomicBool::new(false);
    Arc::new(move || {
        if first_load.swap(false, std::sync::atomic::Ordering::SeqCst) {
            if !mock_engine {
                let arena = engine
                    .info()
                    .and_then(|info| info.get("arena_mib").cloned())
                    .and_then(|v| {
                        v.as_i64()
                            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                    });
                warn_tight_ram_with_total(
                    arena,
                    service_sleep::meminfo_mib("MemTotal").map(|m| m as i64),
                );
            }
            let batch = engine.batch() as i64;
            if batch > 0 {
                let line = config::slots_text(batch, engine.max_context() as i64, &kv_pool, requested);
                println!("{}", console::tagged("slots", &format!("{line}, others queue")));
            }
        }
        let who = if multi {
            format!(" {model_name}")
        } else {
            String::new()
        };
        let images = if vision.is_some() { "on" } else { "off" };
        println!(
            "{}",
            console::tagged(
                "weights",
                &format!("loaded{who}, ctx={} images={images}", engine.max_context())
            )
        );
        if let Some(v) = &vision {
            if !said_video.load(std::sync::atomic::Ordering::Relaxed) {
                let video = v.lock().unwrap_or_else(|e| e.into_inner()).video_state();
                if let Some(video) = video.filter(|s| !s.is_empty()) {
                    if !said_video.swap(true, std::sync::atomic::Ordering::SeqCst) {
                        let (state, why) = video.split_once(' ').unwrap_or((&video, ""));
                        let msg = if has_video_pad {
                            format!("{state}, {why}")
                        } else {
                            "off, this model reads no video".to_string()
                        };
                        println!("{}", console::tagged("video", &msg));
                    }
                }
            }
        }
    })
}

/// server.py:644: `shared.session_headers = tuple(h.strip().lower() for h in
/// (a.session_headers or "").split(",") if h.strip())` — the comma-separated header names the
/// launch prepends to the session-id lookup order, stripped and lowercased; an absent or blank
/// value reads as none, as `(a.session_headers or "")` does.
pub(crate) fn session_headers_of(value: Option<&Value>) -> Vec<String> {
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
pub(crate) fn string_list_of(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).map(str::to_string).collect())
        .unwrap_or_default()
}

/// server.py:609-610: `--image-url-host`/`--image-dir` name image sources requests from other
/// machines may use; with every model's vision off (and no mock engine to stand one in) they
/// would be refused — image input is off.
pub(crate) fn image_sources_refusal(
    url_hosts: &[String],
    dirs: &[String],
    mock_engine: bool,
    all_vision_off: bool,
) -> bool {
    (!url_hosts.is_empty() || !dirs.is_empty()) && !mock_engine && all_vision_off
}
