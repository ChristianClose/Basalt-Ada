#[allow(unused_imports)]
use super::*;

pub(crate) async fn start_and_register_model(
    ctx: &BootShared,
    planned_job: PlannedModelBoot,
    totals_owner: &mut std::collections::HashMap<String, String>,
) {
    let BootShared {
        logs, engines, router, engine_bin, config_dir, multi, lazy, mock_engine, open,
        host_for_boot, port_for_boot, media_cache_flags, vision_cache_mibs,
        image_sources: image_sources_for_boot, pricing, pricing_cli,
        totals_base, totals_reset, banner_shared_line, ..
    } = ctx;
    let multi = *multi;
    let lazy = *lazy;
    let mock_engine = *mock_engine;
    let open = *open;
    let port_for_boot = *port_for_boot;
    let totals_reset = *totals_reset;
    let PlannedModelBoot {
        index, model, vision_plan, sampling_defaults, more_samplers, flags,
        plan_devices, plan_smi, jobs, tokenizer, vision_card,
    } = planned_job;
        let mut started: Vec<(engine::Engine, service_core::ServiceCore<tokenizer::Tokenizer>)> =
            Vec::new();
        tracing::info!("starting engine for {} …", model.model_name);
        for (job_index, (job_args, job_log, job_env, job_gpu)) in jobs.into_iter().enumerate() {
        let start_res = if lazy && !mock_engine {
            tracing::info!("{} registered unloaded (--lazy); first request loads it", model.model_name);
            Ok(engine::unloaded(
                &engine_bin,
                &job_args,
                Some(&config_dir),
                job_log.as_deref(),
                logs.clone(),
                job_env.as_ref(),
            ))
        } else {
            engine::start(
                &engine_bin,
                &job_args,
                Some(&config_dir),
                job_log.as_deref(),
                logs.clone(),
                job_env.as_ref(),
            )
            .await
        };
        match start_res {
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
                // server.py:704-727, :800: attach post-weights-load announcer (slot table once,
                // RAM warning once, weights line every load, video state once).
                let has_video_pad = !core.dialect.video_pad().is_empty();
                let (kv_pool, requested) = match &flags {
                    Some(f) => (
                        f.kv_pool.clone(),
                        if f.max_running_cards { None } else { f.max_running },
                    ),
                    None => ("elastic".to_string(), None),
                };
                let announcer = make_announcer(
                    model.model_name.clone(),
                    multi,
                    mock_engine,
                    kv_pool,
                    requested,
                    has_video_pad,
                    Arc::clone(&core.engine),
                    core.vision.clone(),
                );
                core.on_loaded = Some(Arc::clone(&announcer));
                if !lazy {
                    announcer();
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
        let mut shared_monitor: Option<Arc<monitor::Monitor>> = None;
        for (eng, core) in started {
            let unit = Arc::new(service_unit::ServiceUnit::new_with_monitor(
                core,
                vision_card,
                shared_monitor.clone(),
            ));
            if shared_monitor.is_none() {
                shared_monitor = Some(unit.monitor_arc());
            }
            unit.start_idle_unload(router);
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
