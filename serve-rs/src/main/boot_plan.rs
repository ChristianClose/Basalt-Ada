#[allow(unused_imports)]
use super::*;

pub(crate) struct BootShared {
    pub(crate) logs: Arc<logbuf::LogBuffer>,
    pub(crate) engines: Arc<std::sync::Mutex<Vec<engine::Engine>>>,
    pub(crate) router: Arc<router::Router>,
    pub(crate) engine_bin: PathBuf,
    pub(crate) config_dir: PathBuf,
    pub(crate) known: Option<std::collections::HashSet<String>>,
    pub(crate) sampling_launches: Vec<Map<String, Value>>,
    pub(crate) more_samplers_flags: Vec<bool>,
    pub(crate) service_flags: Vec<ModelServiceFlags>,
    pub(crate) pool_modes: Vec<bool>,
    pub(crate) gpu_values: Vec<Value>,
    pub(crate) gpu_mode_values: Vec<Value>,
    pub(crate) gpu_share_values: Vec<Value>,
    pub(crate) plan_words: Vec<Vec<String>>,
    pub(crate) max_running_lists: Vec<Value>,
    pub(crate) lazy: bool,
    pub(crate) multi: bool,
    pub(crate) mock_engine: bool,
    pub(crate) open: bool,
    pub(crate) host_for_boot: String,
    pub(crate) port_for_boot: u16,
    pub(crate) banner_items: Vec<Vec<String>>,
    pub(crate) banner_width: usize,
    pub(crate) banner_shared: Vec<String>,
    pub(crate) banner_shared_line: (String, bool),
    pub(crate) banner_skipped: Vec<Vec<String>>,
    pub(crate) media_cache_flags: Vec<bool>,
    pub(crate) vision_cache_mibs: Vec<i64>,
    pub(crate) image_sources: image_source::ImageSources,
    pub(crate) pricing: LaunchPricing,
    pub(crate) pricing_cli: std::collections::HashSet<String>,
    pub(crate) totals_base: Option<String>,
    pub(crate) totals_reset: bool,
    pub(crate) tokenizers: Vec<Arc<tokenizer::Tokenizer>>,
}

pub(crate) type JobSpec = (
    Vec<String>,
    Option<PathBuf>,
    Option<std::collections::BTreeMap<String, String>>,
    Option<(Value, Vec<i64>)>,
);

pub(crate) struct PlannedModelBoot {
    pub(crate) index: usize,
    pub(crate) model: config::ConfiguredModel,
    pub(crate) vision_plan: config::VisionPlan,
    pub(crate) sampling_defaults: Map<String, Value>,
    pub(crate) more_samplers: bool,
    pub(crate) flags: Option<ModelServiceFlags>,
    pub(crate) plan_devices: Option<Value>,
    pub(crate) plan_smi: Option<Vec<i64>>,
    pub(crate) jobs: Vec<JobSpec>,
    pub(crate) tokenizer: tokenizer::Tokenizer,
    pub(crate) vision_card: Option<i64>,
}

pub(crate) fn plan_model_boot(
    ctx: &BootShared,
    index: usize,
    model: config::ConfiguredModel,
    args: Vec<String>,
    vision_plan: config::VisionPlan,
) -> PlannedModelBoot {
    let BootShared {
        engine_bin, known, sampling_launches, more_samplers_flags, service_flags,
        pool_modes, gpu_values, gpu_mode_values, gpu_share_values, plan_words,
        max_running_lists, lazy, multi, mock_engine,
        banner_items, banner_width, banner_shared, banner_skipped, ..
    } = ctx;
    let lazy = *lazy;
    let multi = *multi;
    let mock_engine = *mock_engine;
    let banner_width = *banner_width;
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
        let mut non_pool_plan: Option<(Value, Value, Value)> = None;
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
                            non_pool_plan = Some((plan, mode, share));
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
        let args = args; // moved into the engine jobs below; the pool's replicas carry their own words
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
            let mut job_args = match non_pool_plan {
                Some((plan, mode, share)) => non_pool_gpu_args(&args, &plan, &mode, &share),
                None => args,
            };
            if more_samplers {
                // server.py:436-437: the engine's own switch, appended to its words.
                job_args.push("--more-samplers".to_string());
                job_args.push("on".to_string());
            }
            let job_env = plan_devices.as_ref().map(|devices| {
                vision::child_env(
                    &json!({ "gpu": devices }),
                    &std::collections::BTreeMap::new(),
                )
            });
            jobs.push((job_args, None, job_env, None));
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
        // Reuse the tokenizer loaded at startup (O(1) Arc clone sharing the warm piece_cache).
        let tokenizer = (*ctx.tokenizers[index]).clone();
        // server.py:489 — a numbered sidecar's card, which the pool's placement reads; every
        // replica of one model carries the same one.
        let vision_card = config::vision_card_of(&model).map(|card| card as i64);
    PlannedModelBoot {
        index,
        model,
        vision_plan,
        sampling_defaults,
        more_samplers,
        flags,
        plan_devices,
        plan_smi,
        jobs,
        tokenizer,
        vision_card,
    }
}
