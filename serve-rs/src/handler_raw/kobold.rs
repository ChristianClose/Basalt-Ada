#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The KoboldCpp/Horde generate routes: `/api/v1/generate` (sync) and
// `/api/extra/generate/stream` (SSE) — the horde worker's text API.
// ---------------------------------------------------------------------------

/// Python's `_kobold_generate` prompt validation: `prompt` must be a string. An absent, null or
/// non-string prompt is the plain "a string" 400. Split from the handler so it is testable without an
/// HTTP stack.
pub(super) fn kobold_prompt(request: &Value) -> Result<String, String> {
    match request.get("prompt") {
        Some(Value::String(text)) => Ok(text.clone()),
        _ => Err("prompt: a string".to_string()),
    }
}

/// Python's `_kobold_generate` `stop_sequence` validation: a list of strings. An absent or null value
/// is no stops at all, and an empty list is none either (Python's `if stop:` is false for it), so both
/// read as `None`. A non-string entry is the "a list of strings" 400. Split from the handler so it is
/// testable without an HTTP stack.
pub(super) fn kobold_stop_sequence(request: &Value) -> Result<Option<Value>, String> {
    let stop = match request.get("stop_sequence") {
        Some(value) if !value.is_null() => value,
        _ => return Ok(None),
    };
    let items = match stop.as_array() {
        Some(items) if items.iter().all(|item| item.is_string()) => items,
        _ => return Err("stop_sequence: a list of strings".to_string()),
    };
    // Python's `if stop:` — an empty list is falsy and carries no stops.
    if items.is_empty() {
        return Ok(None);
    }
    Ok(Some(stop.clone()))
}

/// Python's `_kobold_generate` `trim_stop` validation and the `kept_stop` decision: `trim_stop` must
/// be a bool or absent, and the reply keeps the stop string that ended the generation only when
/// `trim_stop` is the boolean false (koboldcpp's default, true, trims it). Returns whether to keep it.
/// Split from the handler so it is testable without an HTTP stack.
pub(super) fn kobold_keep_stop(request: &Value) -> Result<bool, String> {
    let trim_stop = request.get("trim_stop").filter(|value| !value.is_null());
    if let Some(value) = trim_stop {
        if !value.is_boolean() {
            return Err("trim_stop: true or false".to_string());
        }
    }
    Ok(trim_stop.is_some_and(|value| value.as_bool() == Some(false)))
}

/// KoboldCpp's POST /api/v1/generate and /api/extra/generate/stream, the horde worker's text API: the
/// prompt continues raw and the reply is the horde's `{"results": [{"text": ...}]}` (sync) or a
/// `{"token": ...}` / `{"text", "events", "finish_reason"}` SSE stream. Python's
/// `RawRoutes._kobold_generate`. The answer cap and the clip flag belong to the service, as they do
/// for `/v1/completions`, so this handler validates the request, builds the sampling map (the horde
/// sampler set, grammar and `stop_sequence`), and hands the run to the model's service over the
/// `RouterUnit::run_raw` seam.
pub async fn kobold_generate(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    kobold_generate_core(&state, &headers, &body, "/api/v1/generate", false).await
}

/// The streaming sibling of [`kobold_generate`]: `/api/extra/generate/stream` answers SSE.
pub async fn kobold_generate_stream(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    kobold_generate_core(&state, &headers, &body, "/api/extra/generate/stream", true).await
}

pub(super) async fn kobold_generate_core(
    state: &AppState,
    headers: &HeaderMap,
    body: &[u8],
    path: &str,
    stream: bool,
) -> Response {
    let request: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(state, path, requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match blocking(|| state.router.service_for(Some(state.models[index].name.as_str()))) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response(path, requested),
    };

    // Python's `_kobold_generate` validation, in its order.
    let prompt = match kobold_prompt(&request) {
        Ok(prompt) => prompt,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `max_length` is the answer cap as asked; `<= 0` is unset and the service fills the rest of the
    // context, exactly as it does for `/v1/completions`' `max_tokens`.
    let max_tokens = match crate::handler_body::checked_max_tokens(&request, &["max_length"]) {
        Ok(max_tokens) => max_tokens,
        Err(failure) => return error_response(StatusCode::BAD_REQUEST, &failure.message),
    };
    // The horde sampler set: `rep_pen`, `sampler_seed`, … are the koboldcpp/horde field names mapped
    // onto the engine's, and the horde-only samplers wait on `--more-samplers` — the serving
    // model's own flag (Python's `self.svc.require_more_samplers`, handler_raw.py:90).
    let mut sampling = match sampling_from_raw(&request, true, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    match crate::grammar::request_grammar(
        request.get("grammar"),
        request.get("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(Some(mut spec)) => {
            if let Some(object) = spec.as_object_mut() {
                object.insert("think".to_string(), json!(false));
            }
            if state.grammar.engine {
                sampling.insert(crate::grammar::REQUEST_KEY.to_string(), spec);
            }
        }
        Ok(None) => {}
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    }
    // The `stop_sequence` strings end the generation; a bad list is a 400 before the run starts. The
    // valid ones ride the sampling as `stop`, and `stop_strings` has the final say on their shape (the
    // count cap), exactly as Python's `stop_strings(sampling)` does after the assignment.
    let stop_sequence = match kobold_stop_sequence(&request) {
        Ok(stop) => stop,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    if let Some(stop) = stop_sequence {
        sampling.insert("stop".to_string(), stop.clone());
        let probe = json!({ "stop": stop });
        if let Err(message) = crate::text::stop_strings(Some(&probe)) {
            return error_response(StatusCode::BAD_REQUEST, &message);
        }
    }
    let keep_stop = match kobold_keep_stop(&request) {
        Ok(keep) => keep,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };

    // Register the request under its `kcpp-` id (Python's `_open_live`), take the model's turn and
    // load it (Python's `_take_turn` + `self.svc.load()`); the turn guard leaves it and closes the
    // live entry when the handler returns (Python's `_end_request`).
    let session = session_id_from(headers, &request, &state.session_headers);
    let (live, turn) = blocking(|| {
        let live = state.router.live_open(
            &kobold_request_id(),
            session.as_deref(),
            client_request_id_from(headers).as_deref(),
        );
        let turn = state.router.join(
            &unit,
            &JoinOpts {
                // Python's `generation=live is not None`; the live entry is always open here.
                generation: true,
                session: live.session(),
                prefix: &pool_prefix(&state.router, &unit, &live, &prompt),
                forced: false,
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
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`).
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    let args = RawRunArgs {
        prompt: prompt.clone(),
        suffix: String::new(),
        max_tokens,
        sampling: Value::Object(sampling),
        session,
        pin_session: pin_session_from(headers),
        cancel: Arc::new(WakeEvent::new()),
        live: Some(Arc::clone(&live)),
    };
    if stream {
        return kobold_stream_response(unit, guard, args, keep_stop);
    }

    // The run goes to the blocking pool and owns everything it touches, the turn guard included: a
    // client that leaves drops this future, which sets `cancel` and ends the run, and the turn is
    // held until the run has really ended. This is the wire `/v1/completions` and the chat routes
    // already use (handoff 5.4): a horde worker that disconnects stops the generation at its next
    // cancel check instead of holding the model's turn until the whole reply is written.
    let cancel = Arc::clone(&args.cancel);
    let ran = run_unless_dropped(&cancel, move || {
        let _guard = guard;
        let mut items: Vec<RawItem> = Vec::new();
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            items.push(item);
            ServiceFlow::Continue
        });
        (result, items)
    })
    .await;
    let (result, items) = match ran {
        Ok(outcome) => outcome,
        Err(failure) => return server_failure_response(&failure, state.router.stopping()),
    };
    if let Err(failure) = result {
        return render_raw_failure(&failure);
    }
    // The stop string the text keeps: koboldcpp leaves it in only with `trim_stop` false.
    let kept = match items.iter().find_map(|item| match item {
        RawItem::Done(done) => Some(done),
        _ => None,
    }) {
        Some(done) if keep_stop => done.stop_sequence.clone().unwrap_or_default(),
        Some(_) => String::new(),
        None => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "the run ended without a report",
            )
        }
    };

    let text: String = items
        .iter()
        .filter_map(|item| match item {
            RawItem::Piece(piece) => Some(piece.as_str()),
            _ => None,
        })
        .collect();
    Json(json!({ "results": [{ "text": format!("{text}{kept}") }] }))
        .into_response()
}

/// True incremental SSE stream for `/api/extra/generate/stream`: emits each `{"token": ...}`
/// event and `: keep-alive` comment as `RawItem`s arrive, with `CancelOnStream` disconnect wiring.
pub(super) fn kobold_stream_response(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: RawRunArgs,
    keep_stop: bool,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(256);
    let cancel = Arc::clone(&args.cancel);
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let mut pieces: Vec<String> = Vec::new();
        let mut sent_done = false;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    let event = Event::default().data(json!({ "token": piece.as_str() }).to_string());
                    pieces.push(piece);
                    if sender.blocking_send(Ok(event)).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Ping => {
                    if sender.blocking_send(Ok(Event::default().comment("keep-alive"))).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
                RawItem::Done(done) => {
                    sent_done = true;
                    let kept = if keep_stop {
                        done.stop_sequence.unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let text = format!("{}{kept}", pieces.concat());
                    let event = Event::default().data(
                        json!({
                            "text": text,
                            "events": Value::Null,
                            "finish_reason": done.finish.as_str(),
                        })
                        .to_string(),
                    );
                    if sender.blocking_send(Ok(event)).is_err() {
                        return ServiceFlow::Stop;
                    }
                    ServiceFlow::Continue
                }
            }
        });
        if let Err(failure) = result {
            let _ = sender.blocking_send(Ok(Event::default().data(
                json!({ "error": { "message": failure.message(), "type": "server_error" } })
                    .to_string(),
            )));
        } else if !sent_done {
            let _ = sender.blocking_send(Ok(Event::default().data(
                json!({ "error": { "message": "the run ended without a report", "type": "server_error" } })
                    .to_string(),
            )));
        }
    });
    Sse::new(CancelOnStream::new(ReceiverStream::new(receiver), &cancel)).into_response()
}
