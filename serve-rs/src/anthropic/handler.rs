#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The /v1/messages route — the port of `ChatRoutes._anthropic` in `serve/handler_chat.py`
// (lines 264-315).
//
// The prepare phase resolves and validates the request — every 400 it can raise becomes the
// Anthropic error body the handler answers /v1/messages failures with — and the generation
// driver feeds the engine's tokens through the reply parser into the [`Emitter`], exactly as
// `anthropic_events` folds the service's items.
//
// Service-layer machinery the Python route rides on is staged, as it is for the other chat
// routes: the turn gate and the load (`_take_turn`/`svc.load`), the live request (`_open_live`,
// whose `msg_` id the emitter would pin), telemetry capture and primed replay, the SSE
// keep-alive beat, and the server's `--anthropic-think-unasked`, `--reasoning-budget`,
// `--more-samplers` and `--fit-max-tokens` settings. The prompt's token count reads as none
// until the engine's progress tracking lands, so `message_start` carries `input_tokens: 0`.
// ---------------------------------------------------------------------------

/// Anthropic's error body: `{"error": {"type", "message"}}` — the shape the handler answers
/// /v1/messages failures with (handler.py:851-875).
pub(super) fn anthropic_error(status: u16, kind: &str, message: &str) -> Response {
    let body = json!({ "error": { "type": kind, "message": message } });
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST);
    (status, Json(body)).into_response()
}

/// A prepare failure as the handler maps a ValueError on /v1/messages (handler.py:857-863): a
/// 400 with the plain message.
pub(super) fn client_error(message: &str) -> Response {
    anthropic_error(400, "invalid_request_error", message)
}

/// A body failure as the handler maps it (handler.py:851-856): the body's own status, and the
/// connection closes after it.
pub(super) fn bad_body_error(error: &BadBody) -> Response {
    anthropic_error(error.status, "invalid_request_error", &error.message)
}

/// A request error as the failure it classifies into (handler.py:857-875): a coded context
/// refusal becomes a 400 worded the way the Messages API words one (`ContextOverflow`'s
/// `anthropic_text`), the KV-pool refusal and a plain refusal 400s with the server's wording,
/// and the engine's own failure a 500.
pub(super) fn request_error_failure(error: &RequestError) -> (u16, &'static str, String) {
    match error {
        RequestError::Overflow(overflow) => (400, "invalid_request_error", overflow.anthropic_text()),
        RequestError::KvRoom(text) | RequestError::Client(text) => {
            (400, "invalid_request_error", text.clone())
        }
        RequestError::Engine(text) => (500, "server_error", text.clone()),
    }
}

/// The engine's death text with the restart hint, unless the server is stopping (Python's
/// `_died`, handler.py:270-271): a death while stopping carries no hint.
pub(super) fn died_text(message: &str, stopping: bool) -> String {
    if stopping {
        message.to_string()
    } else {
        format!("{message}; the next request restarts it")
    }
}

/// A run's failure as the Messages API's answer (handler.py:846-875): the request's own fault a
/// 400 — a context refusal in the Messages API's wording — the engine's own failure a 500, and an
/// engine that died or went silent a 503 the client can retry against.
pub(super) fn run_failure_response(failure: &SoloFailure, stopping: bool) -> Response {
    match failure {
        SoloFailure::Request(request) => {
            let (status, kind, message) = request_error_failure(request);
            anthropic_error(status, kind, &message)
        }
        SoloFailure::Died(message) | SoloFailure::Silent(message) => {
            anthropic_error(503, "server_error", &died_text(message, stopping))
        }
    }
}

/// A run's failure as the mid-stream `error` event's message (handler_chat.py:308-314): the
/// engine's death with the restart hint, or the request's refusal worded as the route words one.
pub(super) fn run_failure_message(failure: &SoloFailure, stopping: bool) -> String {
    match failure {
        SoloFailure::Died(message) | SoloFailure::Silent(message) => died_text(message, stopping),
        SoloFailure::Request(request) => request_error_failure(request).2,
    }
}

/// A router turn's or load's failure as the Messages API's answer (handler.py:846-875): the queue
/// refusals in the Messages API's error-event shape with their Retry-After, a busy model a 409,
/// and the rest a 503 — an engine death carrying the restart hint unless the server is stopping.
pub(super) fn anthropic_server_failure(failure: &ServerFailure, stopping: bool) -> Response {
    let message = failure.message();
    match failure {
        ServerFailure::ModelBusy(_) => anthropic_error(409, "model_busy", message),
        ServerFailure::QueueFull(_) => retry_after_response(
            429,
            json!({ "type": "error", "error": { "type": "rate_limit_error", "message": message } }),
        ),
        ServerFailure::QueueTimeout(_) => retry_after_response(
            503,
            json!({ "type": "error", "error": { "type": "overloaded_error", "message": message } }),
        ),
        ServerFailure::ServerStarting(_) | ServerFailure::ServerPaused(_) => retry_after_response(
            503,
            json!({ "error": { "type": "server_error", "message": message } }),
        ),
        other if other.is_engine_death() => {
            anthropic_error(503, "server_error", &died_text(message, stopping))
        }
        // `GpuBusy`, `EngineStarting`, `ModelUnavailable`, `EngineStuck` and `WakeBlocked` read as
        // a plain 503 server_error, as Python's matching except clauses do.
        _ => anthropic_error(503, "server_error", message),
    }
}

/// A 4xx/5xx with its JSON body and the Retry-After the starting and queue refusals carry
/// (Python's `_starting` / `_queue_refused`).
pub(super) fn retry_after_response(status: u16, body: Value) -> Response {
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::SERVICE_UNAVAILABLE);
    let mut response = (status, Json(body)).into_response();
    response.headers_mut().insert(
        header::RETRY_AFTER,
        HeaderValue::from_str(&crate::startup::RETRY_AFTER_S.to_string())
            .expect("a Retry-After number"),
    );
    response
}

/// One SSE event of the Messages API: `event: <name>` plus the JSON object — Python's `send` in
/// `_anthropic` (handler_chat.py:301-302).
pub(super) fn sse_event(event: &AnthropicEvent) -> SseEvent {
    SseEvent::default().event(&event.name).data(event.value.to_string())
}

/// The mid-stream error event: `{"type": "error", "error": {"type": "api_error", ...}}`
/// (handler_chat.py:308-314).
pub(super) fn error_event(message: &str) -> AnthropicEvent {
    AnthropicEvent::new(
        "error",
        json!({ "type": "error", "error": { "type": "api_error", "message": message } }),
    )
}

/// Everything the prepare phase validates and resolves, for the handler to take the model's turn,
/// prepare and run. The rendering and the thinking settle ride the service's `prepare`.
pub(super) struct AnthropicPrep {
    /// The converted template messages.
    pub(super) messages: Vec<Value>,
    /// The forced call's tools, for the run's parser to read their markup as calls.
    pub(super) forced_tools: Option<Vec<Value>>,
    /// The forced call's opening, for the run to read as if the model had written it.
    pub(super) force: Option<String>,
    /// The template kwargs the converter resolved, with the model's dialect's format kwargs.
    pub(super) kw: Map<String, Value>,
    /// The asked answer cap; `<= 0` is unset, the rest of the context.
    pub(super) requested: i64,
    /// The grammar the request's tools and response format ask for, or the request's own.
    pub(super) grammar: Option<Value>,
    /// The sampling map: the request's sampler keys, checked, with the logprobs and the stops.
    pub(super) sampling: Map<String, Value>,
    /// Whether the request asked for logprobs.
    pub(super) want_logprobs: bool,
    /// Whether the client streams.
    pub(super) stream: bool,
}

/// `POST /v1/messages` — mirrors `ChatRoutes._anthropic` in `serve/handler_chat.py`.
pub async fn messages(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => return client_error(&format!("invalid request body: {error}")),
    };

    // The model resolves through the router exactly as the OpenAI route does: the index for the
    // state's facts, then the unit the router serves it under. An unknown name is a 404 in the
    // Anthropic shape, and with one model loaded an unknown non-blank name is still served by the
    // only one (#456) — `resolve_model` carries that.
    let index = match resolve_model(&state, "/v1/messages", req.get("model")) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/messages", req.get("model")),
    };

    // The prepare phase — the port of `_anthropic`'s validation half, resolved on the model's unit.
    let prep = match prepare_anthropic(&state, &unit, &req) {
        Ok(prep) => prep,
        Err(response) => return response,
    };
    let AnthropicPrep {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar,
        mut sampling,
        want_logprobs,
        stream,
    } = prep;

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = format!("msg_{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
    let session = session_id_from(&headers, &req, &state.session_headers);
    let live = state.router.live_open(
        &id,
        session.as_deref(),
        client_request_id_from(&headers).as_deref(),
    );
    let mut guard = TurnGuard {
        router: Arc::clone(&state.router),
        turn: None,
        live: Arc::clone(&live),
    };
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
    guard.turn = Some(Arc::clone(&turn));
    // The queue wait, the load, the prepare and the non-streaming run are synchronous and can
    // block for a long time: `blocking` keeps them from pinning a tokio worker.
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return anthropic_server_failure(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return anthropic_server_failure(&failure, state.router.stopping());
    }
    // The grammar rides the sampling map, where the run reads it (Python's `req[GRAMMAR_KEY]`).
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
            return anthropic_error(503, "server_error", &message)
        }
        Err(PrepareFailure::Request(request_error)) => {
            let (status, kind, message) = request_error_failure(&request_error);
            return anthropic_error(status, kind, &message);
        }
    };

    // Python's `_debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))`
    // (handler_chat.py:286). The text prompt's count is the engine's to report — it reads as the
    // display estimate Python's uncounted `PromptText` gives until the engine counts it.
    let prompt_tokens = match &prepared.prompt {
        ChatPrompt::Ids(ids) => ids.len() as i64,
        ChatPrompt::Text { text, .. } => (text.chars().count() / 4).max(1) as i64,
    };
    debug_req(
        "anthropic",
        &req,
        &messages,
        forced_tools.as_deref(),
        prepared.max_new,
        prepared.thinking,
        prompt_tokens,
    );

    // The prompt's token count for the emitter: the ids path knows it; the text path defers the
    // `message_start` to the engine's count, which the run reports with its DONE facts.
    let (input_tokens, tokens_known) = match &prepared.prompt {
        ChatPrompt::Ids(ids) => (ids.len(), true),
        ChatPrompt::Text { .. } => (0, false),
    };

    // `cancel = self._client_cancel()`: the run's wake event. The client-disconnect wiring is
    // deferred with the raw path's.
    let cancel = Arc::new(WakeEvent::new());
    let args = ChatRunArgs {
        prompt: prepared.prompt,
        thinking: prepared.thinking,
        // Python passes the forced tools to the run; the parser reads them off it.
        tools: forced_tools,
        max_new: prepared.max_new,
        sampling: Some(sampling),
        cancel,
        force,
        session,
        live: Some(Arc::clone(&live)),
        // Python's `stream_tools=bool(req.get("stream"))`.
        stream_tools: stream,
        pin_session: pin_session_from(&headers),
        embeddings: prepared.embeddings,
    };

    if stream {
        messages_stream(
            unit,
            guard,
            args,
            id,
            state.models[index].name.clone(),
            input_tokens,
            tokens_known,
            want_logprobs,
            state.router.stopping(),
        )
    } else {
        // The blocking path (handler_chat.py lines 292-293): the whole generation through the
        // emitter, collected into the single message a non-streaming client gets.
        let mut emitter = Emitter::new(
            &state.models[index].name,
            input_tokens,
            tokens_known,
            want_logprobs,
            false,
            Some(&id),
        );
        let mut collected: Vec<AnthropicEvent> = Vec::new();
        // The run owns everything it touches (`'static`): the turn guard rides into it so the
        // turn is held until the run has really ended, even when a client disconnect drops this
        // future. `run_unless_dropped` sets `cancel` on that drop, which winds the run down.
        let cancel = Arc::clone(&args.cancel);
        let (result, collected) = match run_unless_dropped(&cancel, move || {
            let _guard = guard;
            let result = unit.run(args, &mut |item| {
                collected.extend(emitter.feed(&item));
                ServiceFlow::Continue
            });
            (result, collected)
        })
        .await
        {
            Ok(done) => done,
            Err(failure) => return anthropic_server_failure(&failure, state.router.stopping()),
        };
        if let Err(failure) = result {
            return run_failure_response(&failure, state.router.stopping());
        }
        (StatusCode::OK, Json(collect(&collected))).into_response()
    }
}

/// The streaming path (handler_chat.py lines 294-315): the run goes to a worker thread — the unit
/// is `Send + Sync` — forwarding the emitter's events as SSE `event:` frames as they are made,
/// Python's `anthropic_events` generator feeding the SSE loop. A ping that opens no event is the
/// keep-alive comment (Python's `yield None`, which the handler writes as `b": keep-alive\n\n"`);
/// a mid-stream failure becomes an `error` event. The turn guard rides the thread: the turn is left
/// and the live entry closed when the run ends, as Python's `_end_request` runs when the SSE loop
/// completes. A client that leaves winds the run down (`ServiceFlow::Stop`, Python's
/// `GeneratorExit`).
pub(super) fn messages_stream(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: ChatRunArgs,
    id: String,
    model: String,
    input_tokens: usize,
    tokens_known: bool,
    want_logprobs: bool,
    stopping: bool,
) -> Response {
    let (sender, receiver) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
    let tx = sender.clone();
    // The client-disconnect wire (handoff 5.3): the SSE body below carries this run's cancel, so a
    // client that leaves — even while the request is still queued at the service level — sets it,
    // and the turn wait gives the place up instead of holding it until the first token.
    let cancel = Arc::clone(&args.cancel);
    std::thread::spawn(move || {
        let _guard = guard;
        let mut emitter =
            Emitter::new(&model, input_tokens, tokens_known, want_logprobs, true, Some(&id));
        let result = unit.run(args, &mut |item| {
            let events = emitter.feed(&item);
            if events.is_empty() && matches!(item, ServiceItem::Ping) {
                // A heartbeat that opens no event is the keep-alive (Python's `yield None`).
                let _ = tx.send(Ok(SseEvent::default().comment("keep-alive")));
            }
            for event in events {
                if tx.send(Ok(sse_event(&event))).is_err() {
                    return ServiceFlow::Stop;
                }
            }
            ServiceFlow::Continue
        });
        if let Err(failure) = result {
            // A mid-stream failure: an `error` event, worded as the route words one
            // (handler_chat.py:308-314 — a context refusal carries `anthropic_text`).
            let message = run_failure_message(&failure, stopping);
            let _ = tx.send(Ok(sse_event(&error_event(&message))));
        }
    });

    Sse::new(crate::handler_raw::CancelOnStream::new(
        UnboundedReceiverStream::new(receiver),
        &cancel,
    ))
    .into_response()
}
