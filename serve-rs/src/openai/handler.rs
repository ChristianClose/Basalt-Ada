#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The handler
// ---------------------------------------------------------------------------

/// `POST /v1/chat/completions`.
pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // The request as the client sent it — the converter and the sampling checks read it the way
    // Python's `req` does — and as the typed request the checks name their fields from.
    let request_value: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let request: ChatRequest = match serde::Deserialize::deserialize(&request_value) {
        Ok(request) => request,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };

    let raw_field = |key: &str| request_value.get(key);
    let raw_non_null = |key: &str| request_value.get(key).filter(|v| !v.is_null());

    // The model resolves through the router exactly as the raw routes do (handler_raw.rs's
    // `completions`): the index for the state's facts, then the unit the router serves it under.
    let model_value = request
        .model
        .as_deref()
        .map(|name| Value::String(name.to_string()));
    let index = match resolve_model(&state, "/v1/chat/completions", model_value.as_ref()) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match blocking(|| state.router.service_for(Some(state.models[index].name.as_str()))) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/chat/completions", model_value.as_ref()),
    };

    // Python's `_openai` (handler_chat.py:33-77), in its order. The conversion is the port of
    // `openai_to_messages`: the tool results restored to their assistant's call order, the tools in
    // their stable order, the thinking controls resolved into the template kwargs.
    let (messages, tools, kwargs) = match blocking(|| {
        let late_system = unit.late_system();
        crate::frontend::openai_to_messages(&request_value, late_system)
    }) {
        Ok(converted) => converted,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `tools, force = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)`:
    // a bad choice is a 400 before streaming.
    let tool_list: Option<Vec<Value>> = tools.as_ref().and_then(Value::as_array).cloned();
    let (forced_tools, force) = match blocking(|| {
        forced_call(
            raw_field("tool_choice").unwrap_or(&Value::Null),
            tool_list.as_ref(),
            Some(&|name: &str| unit.forced_opening(if name.is_empty() { None } else { Some(name) })),
        )
    }) {
        Ok(result) => result,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `check_format(req.get("response_format"))` and `require_grammar(...)`: the format's shape and
    // the server's willingness to enforce it.
    let req_response_format = raw_non_null("response_format");
    if let Err(message) = structured::check_format(req_response_format) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    if grammar::unenforced(state.grammar.enabled, req_response_format) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "response_format json_schema and json_object (structured output) need grammar enabled \
             on this server; start it without --no-grammar, or send strict: true",
        );
    }
    // `kw.update(self.svc.dialect.format_kwargs(req.get("response_format")))`: the format kwargs the
    // model's dialect adds to the request's template kwargs.
    let mut kw: Map<String, Value> = kwargs.as_object().cloned().unwrap_or_default();
    kw.extend(blocking(|| unit.format_kwargs(req_response_format)));

    // The sampling map: the request's sampler keys, checked (`checked_sampling`) and refused for a
    // sampler `--more-samplers` did not turn on — the raw routes' `sampling_from_raw`
    // (handler_raw.rs:180), reading the serving model's own flag.
    // Python's chat route reads `checked_sampling(req)` + `svc.require_more_samplers(req)`
    // (handler_chat.py:39/44); `require_more_samplers` reads `self.more_samplers` off the
    // service the request takes (service_load.py:334-338).
    let mut sampling = match crate::handler_raw::sampling_from_raw(&request_value, false, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `checked_n(req)`: one choice per request.
    if let Err(message) = checked_n(request.n) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    // `include_usage = checked_stream_options(req)`: the stream's usage shape.
    let include_usage =
        match checked_stream_options(raw_non_null("stream_options"), request.stream) {
            Ok(include_usage) => include_usage,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };
    // `checked_return_progress(req)`: llama.cpp's `return_progress` — a 400 on a non-boolean, and
    // when true (with a stream) the prompt read is reported as `prompt_progress` chunks
    // (serve/api/openai.py:80). The stream reads them off the unit's engine below.
    let return_progress =
        match checked_return_progress(raw_field("return_progress"), request.stream) {
            Ok(value) => value,
            Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
        };
    // `max_new = _checked_max_tokens(req, "max_completion_tokens", "max_tokens")`: 0 or -1 is the
    // rest of the context, which the service's prepare settles (its `_fit`).
    let requested = match checked_max_tokens(request.max_completion_tokens, request.max_tokens) {
        Ok(value) => value,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // The grammar: the request's own when it has one, else the grammar its tools and response
    // format ask for (Python's `req[GRAMMAR_KEY] = self._explicit_grammar(req, self.svc.grammar_for(
    // ...), tools)`, handler_chat.py:47-49).
    let parallel = raw_non_null("parallel_tool_calls")
        .map_or(true, |value| value != &Value::Bool(false));
    let own = match grammar::grammar_spec(
        state.grammar.enabled,
        forced_tools.as_deref(),
        raw_non_null("tool_choice"),
        raw_non_null("tools"),
        req_response_format,
        parallel,
    ) {
        Ok(spec) => spec,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let explicit = match grammar::request_grammar(
        raw_non_null("grammar"),
        raw_non_null("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(explicit) => explicit,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(grammar) => grammar,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // An engine that does not understand the grammar key gets the request without one — Python's
    // `grammar_engine` false path serves the request as free text rather than refusing it.
    let grammar = if state.grammar.engine { grammar } else { None };
    // `stop_strings(req)`: a bad stop is a 400 before the run starts; the valid ones ride the
    // sampling, and the run's StopMatcher cuts the answer at them (serve/service.py:98).
    if let Err(message) = crate::text::stop_strings(Some(&request_value)) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }
    if let Some(stop) = request.stop.as_ref().filter(|value| !value.is_null()) {
        sampling.insert("stop".to_string(), stop.clone());
    } else if let Some(seq) = request.stop_sequences.as_ref().filter(|value| !value.is_null()) {
        sampling.insert("stop_sequences".to_string(), seq.clone());
    }
    // The budget keys the service's run reads off its sampling map (service_run.rs:1015): Python's
    // `req` carries them natively; the sampling map is this port's `req`.
    for key in ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"] {
        if let Some(value) = request_value.get(key).filter(|value| !value.is_null()) {
            sampling.insert(key.to_string(), value.clone());
        }
    }
    // `req[LOGPROBS_KEY] = checked_logprobs(req)`: the alternatives count the engine sends a `P`
    // line for, or none.
    let logprobs = match logprobs::checked(raw_non_null("logprobs"), raw_non_null("top_logprobs")) {
        Ok(count) => count,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    if let Some(count) = logprobs {
        sampling.insert(logprobs::REQUEST_KEY.to_string(), json!(count));
    }

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = completion_id();
    let session = session_id_from(&headers, &request_value, &state.session_headers);
    let (live, turn) = blocking(|| {
        let live = state.router.live_open(
            &id,
            session.as_deref(),
            client_request_id_from(&headers).as_deref(),
        );
        let turn = state.router.join(
            &unit,
            &JoinOpts {
                // Python's `generation=live is not None`; the live entry is always open here.
                generation: true,
                session: live.session(),
                prefix: &chat_pool_prefix(&state.router, &unit, &live, &messages),
                forced: force.is_some(),
                request_id: Some(live.id()),
            },
        );
        (live, turn)
    });
    let guard = TurnGuard {
        router: Arc::clone(&state.router),
        turn: Some(Arc::clone(&turn)),
        live: Arc::clone(&live),
    };
    // The queue wait, the load, the prepare and the non-streaming run are synchronous and can
    // block for a long time: `blocking` keeps them from pinning a tokio worker.
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    // `req[BIAS_KEY] = checked_bias(req, self.svc.engine)`: after the load, as Python's order has
    // it. The facts come off the **granted replica** (`unit`, re-read above from `turn.replica()`),
    // which is what Python's `self.svc.engine` is — not off the server's engine for the configured
    // entry, which on a pool is a different card with its own vocab and batch.
    let info = unit.engine_info();
    let bias = match logit_bias::checked(raw_non_null("logit_bias"), info.as_ref(), unit.batch()) {
        Ok(bias) => bias,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    sampling.insert(logit_bias::REQUEST_KEY.to_string(), json!(bias));
    if let Some(spec) = grammar {
        sampling.insert(grammar::REQUEST_KEY.to_string(), spec);
    }

    // `ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force, ...)`:
    // render and settle the prompt on the granted replica — the service renders the model's own
    // chat template (the old handler's hardcoded `qwen4::render_spans` is gone). Python's
    // `EngineStarting` is a 503 the client can retry; the request's own refusals are the 400s, and
    // the engine's own failure the 500, as [`RequestError`] classifies them. Python's
    // ContextOverflow (serve/prompt.py:17) is a ValueError — a client error, a 400.
    let prepare_tools = forced_tools
        .as_ref()
        .map(|tools| Value::Array(tools.clone()));
    let prepare_result = blocking(|| {
        unit.prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: prepare_tools.as_ref(),
            kwargs: &kw,
            max_new: requested,
            force: force.as_deref(),
        })
    });
    let prepared = match prepare_result {
        Ok(prepared) => prepared,
        Err(PrepareFailure::Starting(message)) => {
            return error_response(StatusCode::SERVICE_UNAVAILABLE, &message)
        }
        Err(PrepareFailure::Request(request_error)) => {
            let status = if request_error.is_engine() {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::BAD_REQUEST
            };
            return error_response(status, request_error.message());
        }
    };

    // Python's `svc.prompt_progress(len(ids))` (serve/api/openai.py:95): the token count stands in
    // for the total when the engine has stated only the cached prefix. A text prompt is tokenised
    // by the service during the run, so its count is not known here and the engine's total is used.
    let n_prompt = match &prepared.prompt {
        ChatPrompt::Ids(ids) => Some(ids.len() as i64),
        ChatPrompt::Text { .. } => None,
    };

    // `cancel = self._client_cancel()`: the run's wake event. The client-disconnect wiring is
    // deferred with the raw path's (handler_raw.rs's `wait_for_turn` note).
    let cancel = Arc::new(WakeEvent::new());
    let args = ChatRunArgs {
        prompt: prepared.prompt,
        thinking: prepared.thinking,
        // Python passes the forced tools to the run; the parser reads them off it.
        tools: forced_tools,
        max_new: prepared.max_new,
        sampling: Some(sampling),
        cancel: Arc::clone(&cancel),
        force,
        session,
        live: Some(Arc::clone(&live)),
        // Python's `stream_tools=bool(req.get("stream"))` (serve/api/openai.py:106).
        stream_tools: request.stream.unwrap_or(false),
        pin_session: pin_session_from(&headers),
        embeddings: prepared.embeddings,
    };

    if request.stream.unwrap_or(false) {
        stream_chat(
            unit,
            guard,
            args,
            id,
            state.models[index].name.clone(),
            include_usage,
            logprobs.is_some(),
            return_progress,
            n_prompt,
        )
    } else {
        // Python's `openai_collect(chunks)`: the same chunks, collected into one completion.
        let mut emitter = Emitter::new(
            &id,
            &state.models[index].name,
            include_usage,
            logprobs.is_some(),
        );
        let mut wires = vec![emitter.start()];
        // The run goes to the blocking pool and owns everything it touches, the turn guard
        // included: a client that leaves drops this future, which sets `cancel` and ends the run,
        // and the turn is held until the run has really ended.
        let ran = run_unless_dropped(&cancel, move || {
            let _guard = guard;
            let result = unit.run(args, &mut |item| {
                wires.extend(emitter.feed(&item));
                ServiceFlow::Continue
            });
            (result, wires)
        })
        .await;
        let (result, wires) = match ran {
            Ok(outcome) => outcome,
            Err(failure) => return server_failure_response(&failure, state.router.stopping()),
        };
        if let Err(failure) = result {
            return render_raw_failure(&failure);
        }
        Json(collect_completion(&wires)).into_response()
    }
}

/// The streaming answer: the run goes to a worker thread — the unit is `Send + Sync` — forwarding
/// the emitter's wires as they are made, Python's `openai_chunks` generator feeding the SSE loop
/// (handler_chat.py:66-77). The turn guard rides the thread: the turn is left and the live entry
/// closed when the run ends, as Python's `_end_request` runs when the SSE loop completes. A client
/// that leaves winds the run down (`ServiceFlow::Stop`, Python's `GeneratorExit`); an engine that
/// dies or an `ERR` that lands after the stream started rides an error chunk, and the `[DONE]`
/// follows from the stream's tail either way.
pub(super) fn stream_chat(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: ChatRunArgs,
    id: String,
    model: String,
    include_usage: bool,
    want_logprobs: bool,
    return_progress: bool,
    n_prompt: Option<i64>,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(256);
    let tx = sender.clone();
    // The client-disconnect wire (handoff 5.3): the SSE body below carries this run's cancel, so a
    // client that leaves — even while the request is still queued at the service level — sets it,
    // and the turn wait gives the place up instead of holding it until the first token.
    let cancel = Arc::clone(&args.cancel);
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let mut emitter = Emitter::new(&id, &model, include_usage, want_logprobs);
        if return_progress {
            let progress_unit = Arc::clone(&unit);
            emitter.enable_progress(Box::new(move || progress_unit.prompt_progress(n_prompt)));
        }
        if tx.blocking_send(Ok(wire_event(emitter.start()))).is_err() {
            return;
        }
        let result = unit.run(args, &mut |item| {
            for wire in emitter.feed(&item) {
                if tx.blocking_send(Ok(wire_event(wire))).is_err() {
                    return ServiceFlow::Stop;
                }
            }
            ServiceFlow::Continue
        });
        if let Err(failure) = result {
            let _ = tx.blocking_send(Ok(Event::default().data(
                json!({ "error": { "message": failure.message(), "type": "server_error" } })
                    .to_string(),
            )));
        }
        // Python's `openai_chunks` ends the stream with the `[DONE]` line (handler_chat.py:77).
        let _ = tx.blocking_send(Ok(Event::default().data(STREAM_DONE)));
    });
    Sse::new(crate::handler_raw::CancelOnStream::new(
        ReceiverStream::new(receiver),
        &cancel,
    ))
    .into_response()
}

/// One wire as the SSE event that carries it: a data chunk, or the keep-alive comment. Python's
/// handler writes `b": keep-alive\n\n"` when the chunk generator yields `None`
/// (handler_chat.py:70); axum's `comment` writes the same bytes.
pub(super) fn wire_event(wire: Wire) -> Event {
    match wire {
        Wire::Data(value) => Event::default().data(value.to_string()),
        Wire::KeepAlive => Event::default().comment("keep-alive"),
    }
}

/// The prompt head a pooled model's chat turn carries (Python's `_take_turn`'s messages branch,
/// handler.py:258-267): `"chat\n"` then each message's JSON — sorted keys, as Python's
/// `json.dumps(message, sort_keys=True)` — up to `POOL_PREFIX_CHARS`, each message on its own line
/// so adding turns preserves the earlier prefix. Only for a pooled model whose request names no
/// session.
pub(super) fn chat_pool_prefix(
    router: &Router,
    unit: &Arc<dyn RouterUnit>,
    live: &LiveRequest,
    messages: &[Value],
) -> String {
    if live.session().is_some() || !router.is_pooled(unit) {
        return String::new();
    }
    let mut chunks: Vec<String> = vec!["chat\n".to_string()];
    let mut remaining =
        crate::router::POOL_PREFIX_CHARS as isize - chunks[0].chars().count() as isize;
    for message in messages {
        let text = serde_json::to_string(&sort_keys(message)).unwrap_or_default();
        let head: String = text.chars().take(remaining.max(0) as usize).collect();
        let chunk = format!("{head}\n");
        remaining -= chunk.chars().count() as isize;
        chunks.push(chunk);
        if remaining <= 0 {
            break;
        }
    }
    chunks.concat()
}

/// A value with its object keys sorted, as Python's `json.dumps(..., sort_keys=True)` does (the
/// crate's `Map` keeps insertion order).
pub(super) fn sort_keys(value: &Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), sort_keys(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(sort_keys).collect()),
        other => other.clone(),
    }
}

/// The finish chunk: the empty delta, the finish reason, and the usage totals (or `null` when the
/// counts ride a chunk of their own under `include_usage`). Mirrors the done branch's `chunk` call
/// in `openai_chunks` (serve/api/openai.py).
pub(super) fn final_chunk_value(id: &str, created: i64, model: &str, finish: &str, usage: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish,
        }],
        "usage": usage,
    })
}

/// The usage-only chunk that ends a stream when `stream_options.include_usage` asked for it: OpenAI's
/// shape puts the counts in a chunk of their own, with no choices. Mirrors the trailing yield of
/// `openai_chunks` in `serve/api/openai.py`.
pub(super) fn usage_chunk_value(id: &str, created: i64, model: &str, usage: &Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": usage,
    })
}

/// A `chatcmpl-<24 hex>` completion id, matching `serve/api/openai.py`.
pub(super) fn completion_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("chatcmpl-{}", &hex[..COMPLETION_ID_HEX_LEN])
}

/// The current Unix time in whole seconds.
pub(super) fn unix_now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// An OpenAI-shaped error body.
pub(crate) fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
            }
        })),
    )
        .into_response()
}
