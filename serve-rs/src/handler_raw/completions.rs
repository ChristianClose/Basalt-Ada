#[allow(unused_imports)]
use super::*;

/// POST /v1/completions. Python's `RawRoutes._completions` behind the handler's model selection: the
/// raw prompt continues as the model writes it — no chat template, no thinking, no tools. The answer
/// cap and the clip flag belong to the service (it reads its own engine's context facts and
/// `fit_max_tokens`, exactly as the Python handler reads `svc.engine.max_context` /
/// `svc.fit_max_tokens`), so this handler validates the request, builds the sampling map, and hands
/// the run to the model's service over the `RouterUnit::run_raw` seam.
pub async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let request: Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {error}"),
            )
        }
    };
    let requested = request.get("model");
    let index = match resolve_model(&state, "/v1/completions", requested) {
        Ok(index) => index,
        Err(response) => return response,
    };
    let unit = match state.router.service_for(Some(state.models[index].name.as_str())) {
        Ok(Some(unit)) => unit,
        Ok(None) | Err(_) => return unknown_model_response("/v1/completions", requested),
    };

    // Python's `_completions` validation, in its order.
    let prompt = match completions_prompt(&request) {
        Ok(prompt) => prompt,
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    };
    // `n`: only one choice per request. Python refuses a bool, a non-number, or any number but the
    // integer 1; `as_i64` reads none of those as 1, so anything but the integer 1 is refused here.
    if let Some(value) = request.get("n").filter(|value| !value.is_null()) {
        if value.as_i64() != Some(1) {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("n: only 1 choice per request, not {value}"),
            );
        }
    }
    // `suffix`: a string or absent. An absent or null suffix reads as empty (no infill).
    let suffix = match request.get("suffix") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => return error_response(StatusCode::BAD_REQUEST, "suffix: a string"),
    };
    // `echo`: Python's `bool(req.get("echo"))` — truthy means the reply also carries the prompt.
    let echo = request
        .get("echo")
        .map(crate::deepseek41_encoding::py_truthy)
        .unwrap_or(false);
    // The answer cap as asked; `<= 0` is unset and the service fills the rest of the context.
    let max_tokens = match crate::handler_body::checked_max_tokens(
        &request,
        &["max_tokens", "max_completion_tokens"],
    ) {
        Ok(max_tokens) => max_tokens,
        Err(failure) => return error_response(StatusCode::BAD_REQUEST, &failure.message),
    };
    // `stop` strings: a bad stop is a 400 before the run starts; the valid ones ride the sampling.
    let stop = request.get("stop").filter(|value| !value.is_null());
    if let Err(message) = crate::text::stop_strings(Some(&request)) {
        return error_response(StatusCode::BAD_REQUEST, &message);
    }

    // The sampling map: the chat/horde samplers, the request's grammar, and the checked logit bias.
    // Python's raw route reads `self.svc.require_more_samplers(s)` (handler_raw.py:90): the
    // serving model's own `--more-samplers` flag (service_load.py:334-338).
    let mut sampling = match sampling_from_raw(&request, false, unit.more_samplers()) {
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
    if let Some(stop) = stop {
        sampling.insert("stop".to_string(), stop.clone());
    }
    // The logit bias is checked against the engine's vocabulary facts. Before the engine has started
    // there is nothing to check against, so it passes through unchecked, as Python's `checked_bias`
    // does with an unstarted engine.
    let (info, batch) = {
        let engine_slot = state.engines.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            engine_slot.get(index).map(|engine| engine.info()),
            engine_slot.get(index).map_or(0, |engine| engine.batch()),
        )
    };
    match crate::logit_bias::checked(request.get("logit_bias"), info.as_ref(), batch) {
        Ok(bias) => {
            sampling.insert(crate::logit_bias::REQUEST_KEY.to_string(), json!(bias));
        }
        Err(message) => return error_response(StatusCode::BAD_REQUEST, &message),
    }

    // Register the request under its response id (Python's `_open_live`), take the model's turn —
    // which may wait for a swap — and load it (Python's `_take_turn` + `self.svc.load()`). The turn
    // guard leaves it and closes the live entry when the handler returns (Python's `_end_request`).
    let id = completion_id();
    let session = session_id_from(&headers, &request, &state.session_headers);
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
            prefix: &pool_prefix(&state.router, &unit, &live, &prompt),
            forced: false,
            request_id: Some(live.id()),
        },
    );
    guard.turn = Some(Arc::clone(&turn));
    if let Err(failure) = wait_for_turn_async(&state.router, &turn).await {
        return server_failure_response(&failure, state.router.stopping());
    }
    // The granted replica (Python's `self.svc = self.turn.replica`): a pool selection may replace
    // the service the model resolved to.
    let unit = turn.replica();
    if let Err(failure) = blocking(|| unit.load()) {
        return server_failure_response(&failure, state.router.stopping());
    }
    let args = RawRunArgs {
        prompt: prompt.clone(),
        suffix: suffix.clone(),
        max_tokens,
        sampling: Value::Object(sampling),
        session,
        pin_session: pin_session_from(&headers),
        cancel: Arc::new(WakeEvent::new()),
        live: Some(Arc::clone(&live)),
    };
    let model = state.models[index].name.clone();
    let stream = request
        .get("stream")
        .map(crate::deepseek41_encoding::py_truthy)
        .unwrap_or(false);
    if stream {
        return completions_stream(unit, guard, args, id, model, prompt, suffix, echo);
    }

    // The run goes to the blocking pool and owns everything it touches, the turn guard included: a
    // client that leaves drops this future, which sets `cancel` and ends the run, and the turn is
    // held until the run has really ended.
    let cancel = Arc::clone(&args.cancel);
    let ran = run_unless_dropped(&cancel, move || {
        let _guard = guard;
        let mut pieces: Vec<String> = Vec::new();
        let mut done: Option<RawDone> = None;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    pieces.push(piece);
                    ServiceFlow::Continue
                }
                RawItem::Ping => ServiceFlow::Continue,
                RawItem::Done(report) => {
                    done = Some(report);
                    ServiceFlow::Continue
                }
            }
        });
        (result, pieces, done)
    })
    .await;
    let (result, pieces, done) = match ran {
        Ok(outcome) => outcome,
        Err(failure) => return server_failure_response(&failure, state.router.stopping()),
    };
    if let Err(failure) = result {
        return render_raw_failure(&failure);
    }
    let Some(done) = done else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "the run ended without a report",
        );
    };

    let full = pieces.concat();

    // Python's `body_text`: the prompt and suffix join the reply only under `echo`. An empty suffix
    // adds nothing, so `echo` alone is `prompt + full`.
    let body_text = if echo {
        format!("{prompt}{full}{suffix}")
    } else {
        full
    };
    let finish = crate::engine::finish_reason(&done.finish);
    let stop_reason = done.stop_sequence.clone();
    let usage = json!({
        "prompt_tokens": done.prompt_tokens,
        "completion_tokens": done.completion_tokens,
        "total_tokens": done.prompt_tokens + done.completion_tokens,
    });
    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": crate::service_finish::now() as i64,
        "model": model,
        "choices": [{
            "index": 0,
            "text": body_text,
            "finish_reason": finish,
            "stop_reason": stop_reason,
        }],
        "usage": usage,
    }))
    .into_response()
}

/// True incremental SSE stream for `/v1/completions`: runs generation on a dedicated worker thread
/// and emits each `text_completion.chunk` (and `: keep-alive` comment) as items arrive, wiring
/// client-disconnect cancellation through `CancelOnStream`.
#[allow(clippy::too_many_arguments)]
pub(super) fn completions_stream(
    unit: Arc<dyn RouterUnit>,
    guard: TurnGuard,
    args: RawRunArgs,
    id: String,
    model: String,
    prompt: String,
    suffix: String,
    echo: bool,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(256);
    let cancel = Arc::clone(&args.cancel);
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let created = crate::service_finish::now() as i64;
        let mut head = if echo { prompt } else { String::new() };
        let tail = if echo { suffix } else { String::new() };
        let mut sent_done = false;
        let result = unit.run_raw(args, &mut |item: RawItem| -> ServiceFlow {
            match item {
                RawItem::Piece(piece) => {
                    let chunk = json!({
                        "id": id,
                        "object": "text_completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "text": format!("{head}{piece}"),
                            "finish_reason": Value::Null,
                        }],
                    });
                    head.clear();
                    if sender.blocking_send(Ok(Event::default().data(chunk.to_string()))).is_err() {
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
                    let usage = json!({
                        "prompt_tokens": done.prompt_tokens,
                        "completion_tokens": done.completion_tokens,
                        "total_tokens": done.prompt_tokens + done.completion_tokens,
                    });
                    let last = json!({
                        "id": id,
                        "object": "text_completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "text": format!("{head}{tail}"),
                            "finish_reason": crate::engine::finish_reason(&done.finish),
                            "stop_reason": done.stop_sequence,
                        }],
                        "usage": usage,
                    });
                    if sender.blocking_send(Ok(Event::default().data(last.to_string()))).is_err() {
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
        let _ = sender.blocking_send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(CancelOnStream::new(ReceiverStream::new(receiver), &cancel)).into_response()
}
