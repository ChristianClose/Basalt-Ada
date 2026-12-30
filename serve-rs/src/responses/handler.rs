#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The /v1/responses route — the port of `ChatRoutes._responses` / `_responses_prepare`
// in `serve/handler_chat.py`.
//
// The prepare phase resolves and validates the request — every 400 it can raise becomes a
// Responses `error` body, with the same param and code the Python route names — and the
// generation driver feeds the engine's tokens through the reply parser into the [`Assembler`],
// exactly as `_responses_prepare` hands `svc.run` to `asm.feed`.
//
// Service-layer machinery the Python route rides on is staged, as it is for
// `openai::chat_completions`: the turn gate and the load (`_take_turn`/`svc.load`), the live
// request (`_open_live`, whose id pins the assembler's), telemetry capture and primed replay
// (`monitor.capture`/`primed`), the ping timeline (the SSE keep-alive and the 15 s
// `in_progress` beat), and the server's `--more-samplers` and `--reasoning-budget` settings.
// The handler drives the engine directly; those land with the service wiring (p4-handler).
// ---------------------------------------------------------------------------

/// The cap tracked unknown hosted-tool names per service, as `HOSTED_TOOLS_NOTED_MAX` in
/// `serve/handler_chat.py`.
pub const HOSTED_TOOLS_NOTED_MAX: usize = 64;

/// The hosted-tool names already warned about, bounded per service — mirrors
/// `hosted_tools_noted` in `_responses_prepare`.
#[derive(Default)]
pub struct HostedNoted {
    pub(super) noted: HashSet<String>,
}

impl HostedNoted {
    /// The skipped names to warn about now: those not noted yet, sorted and deduped, each noted
    /// and cleaned for the log. Hosted types log as they are; anything else logs cleaned, and
    /// once [`HOSTED_TOOLS_NOTED_MAX`] names are tracked the rest log nothing (mirrors the
    /// `elif len(noted) < HOSTED_TOOLS_NOTED_MAX` branch).
    pub fn note(&mut self, skipped: &[String]) -> Vec<String> {
        let mut fresh: Vec<String> = skipped
            .iter()
            .filter(|name| !self.noted.contains(*name))
            .cloned()
            .collect();
        fresh.sort();
        fresh.dedup();
        let mut to_log = Vec::new();
        for name in fresh {
            if HOSTED_TOOLS.contains(&name.as_str()) {
                self.noted.insert(name.clone());
                to_log.push(name);
            } else if self.noted.len() < HOSTED_TOOLS_NOTED_MAX {
                self.noted.insert(name.clone());
                to_log.push(crate::handler_body::clean_log_token(&name, crate::handler_body::LOG_TOKEN_LIMIT));
            }
        }
        to_log
    }
}

/// Whether the request's `input` carries a compaction item the server cannot decode — the
/// warning `_responses_prepare` prints once per service. Mirrors the `foreign_compaction_noted`
/// block. A part that is not an object reads as carrying nothing, where Python's `item.get`
/// would raise.
pub fn carries_compaction(items: Option<&Value>) -> bool {
    match items.and_then(Value::as_array) {
        None => false,
        Some(items) => items.iter().any(|item| {
            item.get("type")
                .and_then(Value::as_str)
                .map_or(false, |kind| COMPACTION_ITEMS.contains(&kind))
        }),
    }
}

/// The per-service "skipped compaction history" warning, once — mirrors
/// `foreign_compaction_noted` on the service. The Rust server runs one service per process,
/// so a process-wide flag is the mirror.
pub(super) static COMPACTION_NOTED: AtomicBool = AtomicBool::new(false);

/// The hosted-tools warning tracker, once per service — mirrors `hosted_tools_noted`.
pub(super) static HOSTED_NOTED: std::sync::LazyLock<Mutex<HostedNoted>> =
    std::sync::LazyLock::new(|| Mutex::new(HostedNoted { noted: HashSet::new() }));

/// The prepare phase's resolved request: the validation half of `_responses_prepare`
/// (handler_chat.py:190-262). The rendering and the thinking settle ride the service's `prepare`,
/// which the handler calls on the granted replica; this resolves the request's messages, tools,
/// kwargs, cap, grammar, sampling, logprobs and stops on the model's unit.
pub(super) struct Prepared {
    /// The chat template's messages (Python's `messages`).
    pub(super) messages: Vec<Value>,
    /// The forced tools (Python's `tools`); `None` sends none.
    pub(super) forced_tools: Option<Vec<Value>>,
    /// The forced call's opening (Python's `force`); `None` forces nothing.
    pub(super) force: Option<String>,
    /// The template kwargs, before the service's `thinking_kwargs` pass (Python's `kw`).
    pub(super) kw: Map<String, Value>,
    /// The asked answer cap; `<= 0` is unset, the rest of the context (Python's `max_new`).
    pub(super) requested: i64,
    /// The settled grammar spec, which rides the sampling map (Python's `req[GRAMMAR_KEY]`).
    pub(super) grammar: Option<Value>,
    /// The sampling overrides, `stop` and the logprobs count included (Python's `sampling`).
    pub(super) sampling: Map<String, Value>,
    /// The logprobs ask's count, `None` when the request asked for none.
    pub(super) want_logprobs: Option<i64>,
    /// Whether the client streams.
    pub(super) stream: bool,
    /// `{template name: (namespace, name, kind)}` — what a flat name resolves to, for the assembler.
    pub(super) names: HashMap<String, ToolDecl>,
    /// Whether the request asked for `reasoning.encrypted_content`, for the assembler.
    pub(super) encrypted: bool,
}

/// A server-error response in the Responses API's shape — `responses_error_body` in Python.
pub(super) fn server_error(status: u16, message: &str, code: &str) -> Response {
    let error = ResponseError {
        message: message.to_string(),
        param: None,
        code: Some(code.to_string()),
        status,
        kind: "server_error".to_string(),
    };
    let status = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    (status, Json(error.body())).into_response()
}

/// A `ResponseError` as the HTTP response its `status` names — `self._json(e.status, e.body())`.
pub(super) fn response_error_http(error: &ResponseError) -> Response {
    let status = StatusCode::from_u16(error.status).unwrap_or(StatusCode::BAD_REQUEST);
    (status, Json(error.body())).into_response()
}

/// A prepare-phase failure, as `_responses_prepare`'s `except ValueError` maps it (handler_chat.py
/// lines 255-257): the `input` param, and `context_length_exceeded` when the message says context.
pub(super) fn prepare_error(message: String) -> Response {
    let code = if message.contains("context") {
        Some("context_length_exceeded")
    } else {
        None
    };
    response_error_http(&ResponseError::new(message, Some("input"), code))
}

/// The service's DONE figures as the done dict `Assembler::finish` reads: the finish reason, the
/// token totals, the cached prompt tokens (`reused`), the thinking tokens, and the server's
/// thinking close (`reasoning_wrap_up`) when there is one.
pub(super) fn done_value(info: &DoneFacts) -> Value {
    json!({
        "finish": info.finish,
        "completion_tokens": info.completion_tokens,
        "prompt_tokens": info.prompt_tokens,
        "reused": info.reused.unwrap_or(0),
        "reasoning_tokens": info.reasoning_tokens,
        "reasoning_wrap_up": info.reasoning_wrap_up.clone().unwrap_or(Value::Null),
    })
}

/// One SSE event: `event: <type>` plus the JSON object — Python's `send(e)` in `_responses`.
pub(super) fn sse_event(event: &Value) -> SseEvent {
    let name = event.get("type").and_then(Value::as_str).unwrap_or("message");
    SseEvent::default().event(name).data(event.to_string())
}

/// `POST /v1/responses` — mirrors `ChatRoutes._responses` in `serve/handler_chat.py`.
pub async fn responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(error) => {
            return error_response(StatusCode::BAD_REQUEST, &format!("invalid request body: {error}"))
        }
    };

    // The model resolves through the router exactly as the OpenAI route does: the index for the
    // state's facts, then the unit the router serves it under. An unknown name is a 404 in the
    // responses shape, and with one model loaded an unknown non-blank name is still served by the
    // only one (#456) — `resolve_model` carries that.
    let index = match resolve_model(&state, "/v1/responses", req.get("model")) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/responses", req.get("model")),
    };

    // The prepare phase — the port of `_responses_prepare`'s validation half, resolved on the
    // model's unit.
    let prep = match prepare_responses(&state, &unit, &req) {
        Ok(prep) => prep,
        Err(response) => return response,
    };
    let Prepared {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar,
        mut sampling,
        want_logprobs,
        stream,
        names,
        encrypted,
    } = prep;

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = new_id("resp");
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
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return responses_server_failure(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return responses_server_failure(&failure, state.router.stopping());
    }
    // The grammar rides the sampling map, where the run reads it (Python's `req[GRAMMAR_KEY]`).
    if let Some(spec) = grammar {
        sampling.insert(grammar::REQUEST_KEY.to_string(), spec);
    }

    // `ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force)`:
    // render and settle the prompt on the granted replica — the service renders the model's own
    // chat template (the old handler's hardcoded `qwen4::render_spans` is gone). Python's
    // ContextOverflow (serve/prompt.py:17) is a ValueError — a client error, a 400.
    let prepare_tools = forced_tools
        .as_ref()
        .map(|tools| Value::Array(tools.clone()));
    let prepared = match blocking(|| {
        unit.prepare(&ChatPrepareArgs {
            messages: &messages,
            tools: prepare_tools.as_ref(),
            kwargs: &kw,
            max_new: requested,
            force: force.as_deref(),
        })
    }) {
        Ok(prepared) => prepared,
        Err(PrepareFailure::Starting(message)) => {
            return server_error(503, &message, "server_error")
        }
        Err(PrepareFailure::Request(request_error)) => {
            return responses_request_failure(&request_error)
        }
    };

    // Python's `_debug_req("responses", req, messages, tools, max_new, thinking, len(ids))`
    // (handler_chat.py:258). The text prompt's count is the engine's to report — it reads as the
    // display estimate Python's uncounted `PromptText` gives until the engine counts it.
    let prompt_tokens = match &prepared.prompt {
        ChatPrompt::Ids(ids) => ids.len() as i64,
        ChatPrompt::Text { text, .. } => (text.chars().count() / 4).max(1) as i64,
    };
    debug_req(
        "responses",
        &req,
        &messages,
        forced_tools.as_deref(),
        prepared.max_new,
        prepared.thinking,
        prompt_tokens,
    );

    // The assembler (Python's `Assembler(req, self.svc.model, len(ids), names, encrypted, rid)`):
    // the logprobs ask rides the request under the service's key, where the assembler reads it, and
    // the live request's id pins the response id (`rid=self.live.id`).
    let mut asm_req = req.clone();
    asm_req[LOGPROBS_KEY] = want_logprobs.map_or(Value::Null, Value::from);
    let mut asm = Assembler::new(
        &asm_req,
        &state.models[index].name,
        prompt_tokens,
        names,
        encrypted,
        Some(&id),
    );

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
        responses_stream(unit, guard, args, asm, state.router.stopping())
    } else {
        // The blocking path (handler_chat.py lines 125-148): the whole generation through the
        // assembler, collected into the single response object a non-streaming client gets.
        let mut collected: Vec<Value> = asm.start();
        // The run owns everything it touches, so a dropped handler future (the client left) can
        // set the cancel event and end it early; the turn guard rides the closure so the turn is
        // held until the run has really ended.
        let cancel = Arc::clone(&args.cancel);
        let (result, collected) = match run_unless_dropped(&cancel, move || {
            let _guard = guard;
            let mut asm = asm;
            let result = unit.run(args, &mut |item| {
                collected.extend(feed_item(&mut asm, &item));
                ServiceFlow::Continue
            });
            (result, collected)
        })
        .await
        {
            Ok(done) => done,
            Err(failure) => return responses_server_failure(&failure, state.router.stopping()),
        };
        if let Err(failure) = result {
            return run_failure_response(&failure, state.router.stopping());
        }
        // Python's `collect` answers `None` when no event ever came, and the route writes no
        // response at all; an empty 200 is the closest this stack has.
        match collect(&collected) {
            Some(result) => (StatusCode::OK, Json(result)).into_response(),
            None => (StatusCode::OK, String::new()).into_response(),
        }
    }
}

/// The streaming path (handler_chat.py lines 99-180): the assembler's events go out as SSE
/// `event:` frames as the service produces them. A ping that opens no event is the keep-alive
/// comment, or the 15 s `response.in_progress` beat once that long has passed since the last event
/// (Python's `yield None` and the send loop's timer); a mid-stream failure becomes a
/// `response.failed`. The turn guard rides the thread: the turn is left and the live entry closed
/// when the run ends, as Python's `_end_request` runs when the SSE loop completes. A client that
/// leaves winds the run down (`ServiceFlow::Stop`, Python's `GeneratorExit`).
pub(super) fn responses_stream(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: ChatRunArgs,
    mut asm: Assembler,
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
        // The response.created family opens the stream (handler_chat.py line 100).
        for event in asm.start() {
            if tx.send(Ok(sse_event(&event))).is_err() {
                return;
            }
        }
        let mut last = std::time::Instant::now();
        let result = unit.run(args, &mut |item| {
            if matches!(item, ServiceItem::Ping) {
                // Python's `yield None`: the send loop writes an `in_progress` beat every 15 s and
                // a keep-alive comment otherwise (handler_chat.py lines 157-164).
                if last.elapsed().as_secs() >= 15 {
                    let _ = tx.send(Ok(sse_event(&asm.in_progress())));
                    last = std::time::Instant::now();
                } else {
                    let _ = tx.send(Ok(SseEvent::default().comment("keep-alive")));
                }
            } else {
                for event in feed_item(&mut asm, &item) {
                    if tx.send(Ok(sse_event(&event))).is_err() {
                        return ServiceFlow::Stop;
                    }
                }
                last = std::time::Instant::now();
            }
            ServiceFlow::Continue
        });
        if let Err(failure) = result {
            // A mid-stream failure: response.failed (handler_chat.py lines 171-174).
            let message = run_failure_message(&failure, stopping);
            let _ = tx.send(Ok(sse_event(&asm.failed(&message, "server_error"))));
        }
    });

    Sse::new(crate::handler_raw::CancelOnStream::new(
        UnboundedReceiverStream::new(receiver),
        &cancel,
    ))
    .into_response()
}

/// Fold one service item into the assembler, returning the Responses events it opens. A ping and a
/// logprob entry open none: the stream writes the ping as its keep-alive beat, and the logprobs
/// ride the assembler until the next delta or the finish. A cancelled run's DONE opens none — the
/// response stays in progress (handler_chat.py line 114).
pub(super) fn feed_item(asm: &mut Assembler, item: &ServiceItem) -> Vec<Value> {
    match item {
        ServiceItem::Event(ev) => asm.feed(ev),
        ServiceItem::Logprobs(channel, entry, call) => {
            let channel = match channel {
                logprobs::Channel::Reasoning => "reasoning",
                logprobs::Channel::Content => "content",
                logprobs::Channel::Tool => "tool",
            };
            asm.logprob(channel, entry.to_json(), *call);
            Vec::new()
        }
        ServiceItem::Done(facts) if facts.finish != "cancel" => asm.finish(&done_value(facts)),
        ServiceItem::Done(_) | ServiceItem::Ping => Vec::new(),
    }
}
