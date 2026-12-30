#[allow(unused_imports)]
use super::*;

/// The prepare phase — the port of `_anthropic`'s validation half (handler_chat.py lines
/// 265-286). The rendering and the thinking settle ride the service's `prepare`, which the handler
/// calls on the granted replica; this resolves the request's messages, tools, kwargs, cap, grammar,
/// sampling, logprobs and stops on the model's unit.
pub(super) fn prepare_anthropic(
    state: &AppState,
    unit: &Arc<dyn RouterUnit>,
    req: &Value,
) -> Result<AnthropicPrep, Response> {
    // The request's messages, tools and template kwargs (line 265). The service's
    // `anthropic_think_unasked` setting (service_core.py:396, default True: a request that asks
    // nothing about thinking gets the template default) has no AppState counterpart yet, so it
    // reads as its default, true. The Qwen4 dialect's `late_system` is false, as
    // `qwen4::LATE_SYSTEM` reads.
    let (messages, tools, kw) = match anthropic_to_messages(req, true, LATE_SYSTEM) {
        Ok(result) => result,
        Err(message) => return Err(client_error(&message)),
    };
    let tool_list: Option<Vec<Value>> = tools.list.as_ref().and_then(|list| list.as_array().cloned());

    // The forced call (line 266): a bad choice is a 400 with the plain message, resolved through
    // the model's own forced opening.
    let (forced_tools, force) = match forced_call(
        req.get("tool_choice").unwrap_or(&Value::Null),
        tool_list.as_ref(),
        Some(&|name: &str| unit.forced_opening(if name.is_empty() { None } else { Some(name) })),
    ) {
        Ok(result) => result,
        Err(message) => return Err(client_error(&message)),
    };

    // The token cap (line 267): 0 or -1 leaves it to the server, which answers with the rest of
    // the context.
    let requested = match checked_max_tokens(req, &["max_tokens"]) {
        Ok(asked) => asked,
        Err(error) => return Err(bad_body_error(&error)),
    };

    // The structured output (lines 268-269).
    let response_format = match structured::anthropic_format(req) {
        Ok(format) => format,
        Err(message) => return Err(client_error(&message)),
    };

    // `kw.update(self.svc.dialect.format_kwargs(response_format))` (line 269): the format kwargs
    // the model's dialect adds to the request's template kwargs.
    let mut kw: Map<String, Value> = kw.as_object().cloned().unwrap_or_default();
    kw.extend(unit.format_kwargs(response_format.as_ref()));

    // `require_grammar` (lines 270-273): the refusal worded for the Messages API.
    if grammar::unenforced(state.grammar.enabled, response_format.as_ref()) {
        return Err(client_error(
            &"response_format json_schema and json_object (structured output) need grammar enabled \
              on this server; start it without --no-grammar, or send strict: true"
                .replace("response_format json_schema and json_object", "output_config.format json_schema"),
        ));
    }

    // The grammar (lines 274-275): `grammar_for` is gated on the server's `--grammar-engine`
    // setting, then the request's own grammar replaces the asks when it has one.
    let own = if state.grammar.engine {
        match grammar::grammar_spec(
            state.grammar.enabled,
            forced_tools.as_deref(),
            req.get("tool_choice"),
            req.get("tools"),
            response_format.as_ref(),
            true,
        ) {
            Ok(spec) => spec,
            Err(message) => return Err(client_error(&message)),
        }
    } else {
        None
    };
    let explicit = match grammar::request_grammar(
        req.get("grammar"),
        req.get("grammar_schema"),
        state.grammar.gbnf,
    ) {
        Ok(explicit) => explicit,
        Err(message) => return Err(client_error(&message)),
    };
    let has_tools = forced_tools.as_ref().map_or(false, |tools| !tools.is_empty());
    let grammar_spec = match grammar::explicit_grammar(explicit, own.as_ref(), has_tools) {
        Ok(spec) => spec,
        Err(message) => return Err(client_error(&message)),
    };

    // The budget and the sampling checks (lines 276-278). The server's own `--reasoning-budget`
    // default has no AppState counterpart yet, so the budget defaults to none. The samplers
    // check reads the serving model's flag: Python's `self.svc.require_more_samplers(req)`
    // (handler_chat.py:278) reads `self.more_samplers` (service_load.py:334-338).
    if let Err(message) = service_core::reasoning_budget(req, 0, true) {
        return Err(client_error(&message));
    }
    let mut sampling = match crate::handler_raw::sampling_from_raw(req, false, unit.more_samplers()) {
        Ok(sampling) => sampling,
        Err(message) => return Err(client_error(&message)),
    };

    // The logprobs ask (line 279) and the stop strings (line 280).
    let want_lp = match logprobs::checked(req.get("logprobs"), req.get("top_logprobs")) {
        Ok(value) => value,
        Err(message) => return Err(client_error(&message)),
    };
    if let Some(count) = want_lp {
        sampling.insert(logprobs::REQUEST_KEY.to_string(), json!(count));
    }
    if let Err(message) = stop_strings(Some(req)) {
        return Err(client_error(&message));
    }
    // The valid stops ride the sampling, where the run's StopMatcher cuts the answer at them
    // (serve/service.py:98).
    if let Some(stop) = req.get("stop").filter(|value| !value.is_null()) {
        sampling.insert("stop".to_string(), stop.clone());
    } else if let Some(seq) = req.get("stop_sequences").filter(|value| !value.is_null()) {
        sampling.insert("stop_sequences".to_string(), seq.clone());
    }

    let stream = req.get("stream").map_or(false, |value| is_truthy(value));

    Ok(AnthropicPrep {
        messages,
        forced_tools,
        force,
        kw,
        requested,
        grammar: grammar_spec,
        sampling,
        want_logprobs: want_lp.is_some(),
        stream,
    })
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

// ---------------------------------------------------------------------------
// The /v1/messages route's prepare phase — the port of `ChatRoutes._anthropic`'s
// validation half (serve/handler_chat.py:264-286). The Python tests that drive
// /v1/messages over HTTP (serve/tests/test_collectors_parity.py pins the emitter,
// which already has its own parity tests above) are matched here at the prepare
// phase, the same way responses.rs's route_tests pin its own.
// ---------------------------------------------------------------------------
