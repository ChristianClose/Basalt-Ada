#[allow(unused_imports)]
use super::*;

/// The prepare phase — the port of `_responses_prepare` (handler_chat.py lines 190-262) with the
/// service-layer steps inlined as `openai::chat_completions` inlines them. The rendering and the
/// thinking settle ride the service's `prepare`, which the handler calls on the granted replica;
/// this resolves the request's messages, tools, kwargs, cap, grammar, sampling, logprobs and stops
/// on the model's unit.
pub(super) fn prepare_responses(
    state: &AppState,
    unit: &Arc<dyn RouterUnit>,
    req: &Value,
) -> Result<Prepared, Response> {
    // The request's own checks (handler_chat.py line 191).
    if let Err(error) = check_request(req) {
        return Err(response_error_http(&error));
    }

    // `instructions` + `input` -> the chat template's messages (line 192). The Qwen4 dialect's
    // `late_system` is false, as `qwen4::LATE_SYSTEM` reads.
    let messages = match input_messages(req, LATE_SYSTEM) {
        Ok(messages) => messages,
        Err(error) => return Err(response_error_http(&error)),
    };

    // The compaction warning, once per service (lines 194-197).
    if carries_compaction(req.get("input")) && !COMPACTION_NOTED.swap(true, Ordering::Relaxed) {
        println!("[server] warning: /v1/responses skipped compaction history it cannot decode");
    }

    // The request's tools and the choice they answer to (lines 198-199).
    let ToolOutcome {
        tools: declared,
        names,
        skipped,
    } = match request_tools(req) {
        Ok(outcome) => outcome,
        Err(error) => return Err(response_error_http(&error)),
    };
    let (tools, choice) = match allowed_tool_choice(
        req.get("tool_choice").unwrap_or(&Value::Null),
        declared.as_ref(),
        &names,
    ) {
        Ok(resolved) => resolved,
        Err(error) => return Err(response_error_http(&error)),
    };

    // The forced call (lines 200-203): a bad choice is a 400 naming `tool_choice`, resolved through
    // the model's own forced opening.
    let (forced_tools, force) = match forced_call(
        &choice,
        Some(&tools),
        Some(&|name: &str| unit.forced_opening(if name.is_empty() { None } else { Some(name) })),
    ) {
        Ok(result) => result,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("tool_choice"), None)))
        }
    };

    // The template kwargs and the text format (lines 204-209).
    if let Err(error) = template_kwargs(req) {
        return Err(response_error_http(&error));
    }
    let text = match text_format(req) {
        Ok(text) => text,
        Err(error) => return Err(response_error_http(&error)),
    };
    if let Err(message) = structured::check_format(text.as_ref()) {
        return Err(response_error_http(&ResponseError::new(
            message.replace("response_format", "text.format"),
            Some("text.format"),
            None,
        )));
    }

    // The grammar (lines 210-219): `require_grammar`'s refusal and the grammar resolution's
    // failures both name `text.format` / `grammar`, as the handler's replacements do.
    if grammar::unenforced(state.grammar.enabled, text.as_ref()) {
        return Err(response_error_http(&ResponseError::new(
            "response_format json_schema and json_object (structured output) need grammar enabled on this server; start it without --no-grammar, or send strict: true"
                .replace("response_format", "text.format"),
            Some("text.format"),
            None,
        )));
    }
    let parallel = req
        .get("parallel_tool_calls")
        .map_or(true, |value| value != &Value::Bool(false));
    let own = match grammar::grammar_spec(
        state.grammar.enabled,
        forced_tools.as_deref(),
        Some(&choice),
        req.get("tools"),
        text.as_ref(),
        parallel,
    ) {
        Ok(spec) => spec,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
        }
    };
    let explicit =
        match grammar::request_grammar(req.get("grammar"), req.get("grammar_schema"), state.grammar.gbnf)
        {
            Ok(explicit) => explicit,
            Err(message) => {
                return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
            }
        };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar_spec = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(spec) => spec,
        Err(message) => {
            return Err(response_error_http(&ResponseError::new(message, Some("grammar"), None)))
        }
    };

    // The hosted-tools warning (lines 220-232), once per name and bounded.
    let to_log = {
        let mut noted = HOSTED_NOTED.lock().unwrap_or_else(|error| error.into_inner());
        noted.note(&skipped)
    };
    if !to_log.is_empty() {
        println!(
            "[server] warning: /v1/responses ignores hosted tools {}",
            to_log.join(", ")
        );
    }

    // The reasoning budget and the sampling checks (lines 233-241). The server's own
    // `--reasoning-budget` default and `--more-samplers` flag have no AppState counterpart yet, so
    // the budget defaults to none and the samplers check reads as off, as the raw routes'
    // `sampling_from_raw` does.
    if let Err(message) = service_core::reasoning_budget(req, 0, true) {
        return Err(response_error_http(&ResponseError::new(
            message,
            Some("reasoning_budget_tokens"),
            None,
        )));
    }
    let mut sampling = match sampling_from_raw(req, false, false) {
        Ok(sampling) => sampling,
        Err(message) => {
            // Python: `ResponsesError(str(e), str(e).split(":")[0])` — the param is the field's name.
            let param = message.split(':').next().unwrap_or("").to_string();
            return Err(response_error_http(&ResponseError::new(message, Some(&param), None)));
        }
    };

    // The logprobs ask (line 242): the Responses API's own key, read by the assembler. The count
    // rides the sampling, where the run's logprob seam reads it.
    let want_lp = match requested_logprobs(req) {
        Ok(value) => value,
        Err(error) => return Err(response_error_http(&error)),
    };
    if let Some(count) = want_lp {
        sampling.insert(LOGPROBS_KEY.to_string(), json!(count));
    }

    // The stop strings (lines 243-246). The valid stops ride the sampling, where the run's
    // StopMatcher cuts the answer at them (serve/service.py:98).
    if let Err(message) = stop_strings(Some(req)) {
        return Err(response_error_http(&ResponseError::new(message, Some("stop"), None)));
    }
    if let Some(stop) = req.get("stop").filter(|value| !value.is_null()) {
        sampling.insert("stop".to_string(), stop.clone());
    } else if let Some(seq) = req.get("stop_sequences").filter(|value| !value.is_null()) {
        sampling.insert("stop_sequences".to_string(), seq.clone());
    }

    // The thinking controls, as `openai::chat_completions` resolves them: the service's `prepare`
    // does the same through the dialect (lines 250-257). The kwargs the render path resolves ride
    // the prepare, where the service's `prepare` reads them.
    let thinking = qwen4::ThinkingRequest {
        reasoning_budget: req
            .get("reasoning_budget_tokens")
            .or_else(|| req.get("thinking_budget_tokens"))
            .or_else(|| req.get("reasoning_budget")),
        reasoning_effort: req.get("reasoning_effort"),
        reasoning: req.get("reasoning"),
        enable_thinking: req.get("enable_thinking"),
        chat_template_kwargs: req.get("chat_template_kwargs"),
    };
    let kwargs = match qwen4::thinking_kwargs(&thinking) {
        Ok(kwargs) => kwargs,
        Err(message) => return Err(prepare_error(message)),
    };

    // The template kwargs the service's `prepare` renders with: the thinking controls, then the
    // format kwargs the model's dialect adds (Python's `kw.update(format_kwargs(...))`).
    let mut kw: Map<String, Value> = Map::new();
    if kwargs.enable_thinking == Some(false) {
        kw.insert("enable_thinking".to_string(), Value::Bool(false));
    }
    if let Some(level) = &kwargs.reasoning_effort {
        kw.insert("reasoning_effort".to_string(), level.clone());
    }
    if let Some(keep) = kwargs.preserve_reasoning {
        kw.insert("preserve_reasoning".to_string(), Value::Bool(keep));
    }
    kw.extend(unit.format_kwargs(text.as_ref()));

    // The token cap (line 251): `req.get("max_output_tokens") or 0`; 0 leaves it to the server,
    // which answers with the rest of the context. A non-integer reads as none, where Python's `or`
    // would pass the value to `prepare`.
    let requested = req.get("max_output_tokens").and_then(Value::as_i64).unwrap_or(0);

    // The assembler's inputs (lines 259-261): the hosted-tools names and the encrypted-content ask.
    let include: Vec<&str> = req
        .get("include")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |items| items.iter().filter_map(Value::as_str).collect());
    let encrypted = include.contains(&"reasoning.encrypted_content");

    let stream = req.get("stream").map_or(false, |value| is_truthy(value));

    Ok(Prepared {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar: grammar_spec,
        sampling,
        want_logprobs: want_lp,
        stream,
        names,
        encrypted,
    })
}

/// A request error as the Responses API's answer (handler_chat.py:122-135): a context refusal is a
/// 400 coded `context_length_exceeded`, the KV-pool and plain refusals 400s, and the engine's own
/// failure a 500.
pub(super) fn responses_request_failure(error: &RequestError) -> Response {
    match error {
        RequestError::Overflow(overflow) => prepare_error(overflow.message.clone()),
        RequestError::Client(text) | RequestError::KvRoom(text) => prepare_error(text.clone()),
        RequestError::Engine(text) => server_error(500, text, "server_error"),
    }
}

/// A run's failure as the answer before the stream starts (handler_chat.py:128-135): the request's
/// refusal a 400, an engine death a 503 carrying the restart hint, the engine's own failure a 500.
pub(super) fn run_failure_response(failure: &SoloFailure, stopping: bool) -> Response {
    match failure {
        SoloFailure::Request(request) => responses_request_failure(request),
        SoloFailure::Died(message) | SoloFailure::Silent(message) => {
            server_error(503, &died_text(message, stopping), "server_error")
        }
    }
}

/// A run's failure as the mid-stream `response.failed`'s message (handler_chat.py:171-174): the
/// engine's death with the restart hint, or the request's refusal worded as the route words one.
pub(super) fn run_failure_message(failure: &SoloFailure, stopping: bool) -> String {
    match failure {
        SoloFailure::Died(message) | SoloFailure::Silent(message) => died_text(message, stopping),
        SoloFailure::Request(request) => request.message().to_string(),
    }
}

/// The engine's death text with the restart hint, unless the server is stopping (Python's `_died`,
/// handler.py:270-271): a death while stopping carries no hint.
pub(super) fn died_text(message: &str, stopping: bool) -> String {
    if stopping {
        message.to_string()
    } else {
        format!("{message}; the next request restarts it")
    }
}

/// A router turn's or load's failure as the Responses API's answer (handler_chat.py:93-96): a busy
/// model a 409, and the queue, starting and engine refusals a 503 — an engine death carrying the
/// restart hint unless the server is stopping.
pub(super) fn responses_server_failure(failure: &ServerFailure, stopping: bool) -> Response {
    let message = failure.message();
    match failure {
        ServerFailure::ModelBusy(_) => server_error(409, message, "model_busy"),
        other if other.is_engine_death() => {
            server_error(503, &died_text(message, stopping), "server_error")
        }
        // `GpuBusy`, `EngineStarting`, `EngineStuck`, the queue and starting refusals read as a
        // plain 503 server_error, as Python's matching except clauses do.
        _ => server_error(503, message, "server_error"),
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
