#[allow(unused_imports)]
use super::*;

pub(crate) fn run_chat_unit<
    T: ControlSource + DetokSource + CoreTokenizer + crate::prompt::PromptTokenizer + 'static,
>(
    core: &Arc<Mutex<ServiceCore<T>>>,
    args: ChatRunArgs,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
) -> Result<(), SoloFailure> {
    let ChatRunArgs {
        prompt,
        thinking,
        tools,
        max_new,
        sampling,
        cancel,
        force,
        session,
        live,
        stream_tools,
        pin_session,
        embeddings,
    } = args;
    let mut text_prompt = None;
    let mut ids_prompt = Vec::new();
    match prompt {
        ChatPrompt::Text {
            text,
            plain,
            cuts,
            tail,
            clip,
            asked,
        } => {
            let tok = core.lock().unwrap().tok.clone();
            let mut prompt_text = PromptText::new(Box::new(tok), text, plain, tail, clip, cuts);
            if asked {
                prompt_text.asked_max_new = Some(max_new);
            }
            text_prompt = Some(prompt_text);
        }
        ChatPrompt::Ids(ids) => ids_prompt = ids,
    }
    let req = RunRequest {
        ids: match text_prompt.as_mut() {
            Some(text) => PassPrompt::Text(text),
            None => PassPrompt::Ids(&ids_prompt),
        },
        thinking,
        tools: tools.as_deref(),
        max_new,
        sampling: sampling.as_ref(),
        cancel: &cancel,
        force,
        session: session.as_deref(),
        live,
        stream_tools,
        pin_session,
    };
    run_chat_impl(CoreAccess::Shared(core), req, embeddings, emit)
}

impl<T: ControlSource + DetokSource + crate::service_core::CoreTokenizer> ServiceCore<T> {
    /// Run one request: drive the engine pass-by-pass, emit events/pings/logprobs through `emit`,
    /// and finish with a `Done`. A faithful callback-driven mirror of `serve/service.py`'s
    /// `Service.run` (lines 50–666); see the module docs for the deviations.
    pub fn run(
        &mut self,
        req: RunRequest,
        emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        run_chat_impl(CoreAccess::Direct(self), req, None, emit)
    }
}

fn run_chat_impl<T: ControlSource + DetokSource + CoreTokenizer>(
    mut access: CoreAccess<'_, T>,
    req: RunRequest,
    emb_guard: Option<Arc<EmbeddingsGuard>>,
    emit: &mut dyn FnMut(ServiceItem) -> ServiceFlow,
) -> Result<(), SoloFailure> {
    if let Some(live) = &req.live {
        live.set_thinking(req.thinking);
    }

    let mut ids: ReqPrompt = match req.ids {
        PassPrompt::Text(pt) => ReqPrompt::Text(pt),
        PassPrompt::Ids(slice) => ReqPrompt::Ids(slice.to_vec()),
    };
    let tools: Option<Vec<Value>> = req.tools.map(<[_]>::to_vec);
    let tools_ref: Option<&[Value]> = tools.as_deref();
    let mut max_new: i64 = req.max_new;
    let thinking = req.thinking;
    let stream_tools = req.stream_tools;
    let pin_session = req.pin_session;
    let session: Option<String> = req.session.map(str::to_string);
    let cancel: Arc<WakeEvent> = Arc::clone(req.cancel);
    let live: Option<Arc<LiveRequest>> = req.live.clone();
    let mut force: Option<String> = req.force.clone();

    let mut sampling: Value = req
        .sampling
        .map(|m| Value::Object(m.clone()))
        .unwrap_or(Value::Null);
    let spec: Option<Value> = sampling.get(GRAMMAR_KEY).cloned();

    let wait_key = WaitKey::new();
    let wait_key_len = ids.len();

    // Phase 1: prepare request state and register queue entry under a brief core lock.
    let (
        dialect,
        tok,
        stop_ids,
        status_lock,
        thinking_max_codeblocks,
        thinking_loop_tokens,
        wrap_up_cost,
        answer_room,
        stopping,
        fifo,
        vram_cv,
        engine,
        st,
        rate,
        par,
        path,
        arrived,
        emb,
        mut sampling,
        budget,
        mut parser,
        marks,
        reopen_force,
    ) = access.with(|core| {
        let spec_is_dict = spec.as_ref().is_some_and(Value::is_object);
        if !thinking
            && core.grammar_engine
            && (core.dialect.thinks_in_blocks()
                || ((core.dialect.grammar_bans_thinking()
                    || (force_set(&force) && core.dialect.closes_message_for_call()))
                    && spec_is_dict))
        {
            let base = spec
                .clone()
                .filter(Value::is_object)
                .unwrap_or_else(|| {
                    json!({ "kind": "text", "calls": tools_ref.is_some_and(|t| !t.is_empty()) })
                });
            let mut merged = base.as_object().cloned().unwrap_or_default();
            merged.insert("think".to_string(), json!(false));
            let mut map = sampling.as_object().cloned().unwrap_or_default();
            map.insert(GRAMMAR_KEY.to_string(), Value::Object(merged));
            sampling = Value::Object(map);
        }

        let budget: Option<i64> = if thinking {
            core.reasoning_budget(&sampling, true).map_err(setup_failure)?
        } else {
            None
        };
        let sampling_opt = if sampling.is_null() { None } else { Some(&sampling) };
        sampling = core.with_defaults(sampling_opt);

        if thinking && !sampling.is_null() && sampling.get("thinking_temperature").is_some() {
            let mut map = sampling.as_object().cloned().unwrap_or_default();
            if map.get("think_close").is_none() {
                let close = core.think_close_id().map_err(setup_failure)?;
                map.insert("think_close".to_string(), json!(close));
            }
            if map.get("think_close_seq").is_none() {
                let seq = core.think_close_seq();
                if seq.len() > 1 && seq.len() <= 4 {
                    let joined: Vec<String> = seq.iter().map(u32::to_string).collect();
                    map.insert("think_close_seq".to_string(), json!(joined.join(",")));
                }
            }
            sampling = Value::Object(map);
        }

        let parser: Box<dyn Parser> = match &mut ids {
            ReqPrompt::Text(pt) => core
                .dialect
                .parser_for_prompt(pt, thinking, tools_ref, stream_tools, spec.as_ref()),
            ReqPrompt::Ids(_) => core.dialect.parser(thinking, tools_ref, stream_tools),
        };

        let mut reopen_force: Option<String> = None;
        if core.force_call_on_reopen
            && thinking
            && tools_ref.is_some()
            && force.is_none()
            && core.dialect.thinks_in_blocks()
        {
            let opening = |name: &str| core.dialect.forced_opening(Some(name));
            reopen_force = forced_call(&json!("required"), tools.as_ref(), Some(&opening))
                .map(|(_, o)| o)
                .unwrap_or(None);
        }

        let marks = core.marks().map_err(setup_failure)?;
        let stop_ids = core.stop_ids();
        let emb_guard = emb_guard.or_else(|| core.emb_guard.take());
        let emb: Option<String> = emb_guard
            .as_ref()
            .map(|g| g.0.clone())
            .or_else(|| core.embeddings.borrow_mut().take());
        let engine: Arc<dyn EngineFacts> = Arc::clone(&core.engine);
        let path: Option<String> = core.request_ctx.path.clone();
        let path_ref: &str = path.as_deref().unwrap_or("");
        let par = engine.batch() != 0;
        let st: Arc<Mutex<RequestStatus>> = if par {
            Arc::new(Mutex::new(RequestStatusAlias::default()))
        } else {
            Arc::clone(&core.status)
        };
        let rate: Arc<Mutex<VecDeque<(f64, i64)>>> = if par {
            Arc::new(Mutex::new(VecDeque::new()))
        } else {
            Arc::clone(&core.rate)
        };
        let arrived: f64 = core.request_ctx.arrived.unwrap_or_else(crate::service_core::now);

        {
            let mut status = core.status.lock().unwrap();
            status.queued += 1;
        }
        core.waiting.insert(
            wait_key.id(),
            WaitingRowAlias {
                api: if path_ref == "/v1/messages" {
                    "anthropic".to_string()
                } else {
                    "openai".to_string()
                },
                model: core
                    .request_ctx
                    .model
                    .clone()
                    .unwrap_or_else(|| core.model.clone()),
                prompt_tokens: wait_key_len,
                started: crate::service_core::now(),
                live: live.clone(),
            },
        );

        Ok::<_, SoloFailure>((
            Arc::clone(&core.dialect),
            core.tok.clone(),
            stop_ids,
            Arc::clone(&core.status_lock),
            core.thinking_max_codeblocks as usize,
            core.thinking_loop_tokens,
            core.wrap_up_cost(),
            core.answer_room.clone(),
            Arc::clone(&core.stopping),
            Arc::clone(&core.fifo),
            Arc::clone(&core.vram_cv),
            engine,
            st,
            rate,
            par,
            path,
            arrived,
            emb,
            sampling,
            budget,
            parser,
            marks,
            reopen_force,
        ))
    })?;

    let path_ref: &str = path.as_deref().unwrap_or("");
    let _budget_asked = budget;
    let _budget_req: Value = sampling.clone();
    let budget_ready = false;

    let declared: Vec<String> = tools_ref
        .unwrap_or(&[])
        .iter()
        .filter_map(|t| t.get("name").and_then(Value::as_str))
        .map(str::to_string)
        .collect();

    let hold = ToolMarkupHold::new(
        !declared.is_empty() && parser_is_output(&*parser) && !force_set(&force),
    );
    let markup_retried: Option<Value> = None;
    let parser_done = false;
    let deferred_evs: Vec<Event> = Vec::new();

    let detok = Detokenizer::new(tok.clone(), marks);
    let n: i64 = 0;
    let finish = "length".to_string();

    let lp_channels: Option<Channels> = if sampling.get(LOGPROBS_KEY).is_some() {
        Some(Channels::new(thinking))
    } else {
        None
    };
    let thinking_n: i64 = 0;
    let wrap_up: Option<String> = None;
    let answered = false;

    let stop_list = stop_strings(if sampling.is_null() { None } else { Some(&sampling) })
        .map_err(setup_failure)?;
    let stops: Option<StopMatcher> = if stop_list.is_empty() {
        None
    } else {
        Some(StopMatcher::new(&stop_list))
    };

    let has_grammar = sampling.get(GRAMMAR_KEY).is_some_and(Value::is_object);
    let one_call = dialect.forced_call_ends_reply()
        && force_set(&force)
        && force.as_deref().unwrap_or("").trim_end().ends_with('>');

    let mut opening: Vec<Event> = Vec::new();
    let forced_now = force_set(&force) && !thinking;
    let opening_text = if forced_now {
        format!("{}{}", dialect.nothink_lead(), force.clone().unwrap_or_default())
    } else {
        String::new()
    };
    if forced_now {
        let written = access.with(|core| core.as_written(&opening_text)).map_err(setup_failure)?;
        opening = parser.feed(&written);
        force = None;
    }

    let left_thinking = false;
    let was_thinking = false;
    let tail = String::new();
    let reused0: Option<i64> = None;
    let prompt_ms0: Option<f64> = None;
    let _timings: Option<crate::service_core::Timings> = None;
    let raw_ids: Vec<u32> = Vec::new();
    let _emb_ref: Option<&str> = emb.as_deref();
    let engine_last0: Option<RunState> = engine.last();
    let mut stamps: HashMap<String, f64> = HashMap::new();
    let kv_refused: Option<&'static str> = None;

    // Phase 2: turn wait WITHOUT holding core's mutex.
    let cancel_check = {
        let cancel = Arc::clone(&cancel);
        move || cancel.is_set()
    };
    let mut keepalive = || true;
    let turn = match wait_turn_on(
        &vram_cv,
        &fifo,
        &*engine,
        wait_key.key(),
        &cancel_check,
        &mut keepalive,
        Duration::from_secs_f64(QUEUE_BEAT_S),
        &mut |key| access.with(|core| core.unqueue(key)),
    ) {
        TurnWaitAlias::Acquired(guard) => Some(guard),
        TurnWaitAlias::Cancelled => {
            let _ = emit(ServiceItem::Done(Box::new(DoneFacts {
                finish: "cancel".to_string(),
                completion_tokens: 0,
                reasoning_tokens: 0,
                reused: Some(0),
                prompt_tokens: 0,
                timings: None,
                stop_sequence: None,
                reasoning_wrap_up: None,
                tool_markup_retry: None,
                unread_tool_markup: None,
            })));
            access.with(|core| {
                core.waiting.remove(&wait_key.id());
            });
            return Ok(());
        }
        TurnWaitAlias::Closed => {
            access.with(|core| {
                core.waiting.remove(&wait_key.id());
            });
            return Ok(());
        }
    };

    // Phase 3: admission under brief core lock, then lock-free ensure_loaded so a reload never
    // stalls /health, /status, /metrics, or other readers. Uses `ids.len()` without forcing
    // server-side BPE tokenization on GENT text prompts.
    let mut body_err: Option<SoloFailure> = None;
    let mut disconnected = false;
    let prompt_tokens_start = ids.len();
    let mut gprompt0: Option<i64> = None;
    access.with(|core| {
        core.start_request_n(
            &st,
            &rate,
            par,
            wait_key.key(),
            path_ref,
            prompt_tokens_start,
            max_new,
            live.as_ref().map(|l| Arc::clone(l)),
        );
    });
    match access.ensure_loaded() {
        Ok(()) => {
            if forced_now && has_grammar {
                gprompt0 = compute_gprompt0(
                    &mut ids,
                    &mut max_new,
                    &opening_text,
                    &tok,
                    engine.max_context() as i64,
                );
            }
        }
        Err(e) => {
            st.lock().unwrap().busy = false;
            body_err = Some(server_to_solo(e));
        }
    }
    if let Some(g) = gprompt0 {
        if g > 0 && (g as i64) < ids.len() {
            let mut map = sampling.as_object().cloned().unwrap_or_default();
            map.insert(GPROMPT_KEY.to_string(), json!(g));
            sampling = Value::Object(map);
        } else {
            gprompt0 = None;
        }
    }

    let (
        before, last_print, cont_prompt, thought, soft_stops, closed_early, thinking_closed,
        reopen_closes, quoted, quoted_n, marker, pt_settled, watch, reply_at, pass_hit_cap,
        room_exhausted,
    ) = if body_err.is_none() {
        let started = crate::service_core::now();
        {
            let mut s = st.lock().unwrap();
            s.prompt_tokens = ids.len() as i64;
            s.max_tokens = max_new;
            s.started = started;
        }
        if stamps.is_empty() {
            stamps.insert("admitted".to_string(), started);
        }
        let before: Option<RunState> = engine.last();
        let last_print = crate::service_core::now();
        if let Some(l) = &live {
            l.set_state(LiveState::Prompt);
        }

        let cont_prompt: Option<Vec<u32>> = None;
        let thought: i64 = 0;

        let soft_stops = true;
        let closed_early = false;
        let thinking_closed = false;
        let reopen_closes = 0u32;
        let quoted = false;
        let quoted_n = 0u32;
        let marker = String::new();
        let pt_settled = false;
        let watch = crate::service_think::ThinkWatch::new();
        let reply_at: Option<i64> = None;
        let pass_hit_cap = false;
        let room_exhausted = false;

        for ev in opening {
            if emit(ServiceItem::Event(ev)) == ServiceFlow::Stop {
                disconnected = true;
                break;
            }
        }

        (
            before, last_print, cont_prompt, thought, soft_stops, closed_early, thinking_closed,
            reopen_closes, quoted, quoted_n, marker, pt_settled, watch, reply_at, pass_hit_cap,
            room_exhausted,
        )
    } else {
        let state = ChatState {
            ids, tools_ref, declared, max_new, thinking, stream_tools, pin_session,
            session, cancel, live, force, sampling, dialect, tok, stop_ids, status_lock,
            thinking_max_codeblocks, thinking_loop_tokens, wrap_up_cost, answer_room, stopping,
            engine, st, rate, par, path, arrived, emb, engine_last0, before: None, stamps,
            kv_refused, parser, hold, markup_retried, parser_done, deferred_evs, detok, n,
            finish, lp_channels, thinking_n, wrap_up, answered, stops, has_grammar, one_call,
            left_thinking, was_thinking, tail, reused0, prompt_ms0, raw_ids, body_err,
            disconnected, last_print: 0.0, cont_prompt: None, thought: 0, budget, budget_ready,
            reopen_force, closed_early: false, thinking_closed: false, reopen_closes: 0,
            quoted: false, quoted_n: 0, marker: String::new(), pt_settled: false,
            watch: crate::service_think::ThinkWatch::new(), reply_at: None,
            pass_hit_cap: false, room_exhausted: false, gprompt0, soft_stops: true,
        };
        return settle_and_emit_tail(&mut access, state, wait_key, turn, emit);
    };

    let mut state = ChatState {
        ids, tools_ref, declared, max_new, thinking, stream_tools, pin_session,
        session, cancel, live, force, sampling, dialect, tok, stop_ids, status_lock,
        thinking_max_codeblocks, thinking_loop_tokens, wrap_up_cost, answer_room, stopping,
        engine, st, rate, par, path, arrived, emb, engine_last0, before, stamps,
        kv_refused, parser, hold, markup_retried, parser_done, deferred_evs, detok, n,
        finish, lp_channels, thinking_n, wrap_up, answered, stops, has_grammar, one_call,
        left_thinking, was_thinking, tail, reused0, prompt_ms0, raw_ids, body_err,
        disconnected, last_print, cont_prompt, thought, budget, budget_ready,
        reopen_force, closed_early, thinking_closed, reopen_closes, quoted, quoted_n,
        marker, pt_settled, watch, reply_at, pass_hit_cap, room_exhausted, gprompt0, soft_stops,
    };

    while !state.disconnected && state.body_err.is_none() {
        let (next_state, pass_res) = run_one_pass(&mut access, state, emit);
        state = next_state;
        let Some(res) = pass_res else { break };
        let (next_state, cont) = retry_or_continue(&mut access, state, res, emit);
        state = next_state;
        if !cont {
            break;
        }
    }

    settle_and_emit_tail(&mut access, state, wait_key, turn, emit)
}
