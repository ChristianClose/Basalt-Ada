#[allow(unused_imports)]
use super::*;

/// How many hex characters of a UUIDv4 form the raw completion id (`cmpl-<24 hex>`), matching
/// `serve/handler_raw.py`'s `"cmpl-" + uuid.uuid4().hex[:24]`.
pub(super) const COMPLETION_ID_HEX: usize = 24;

/// Python's `_completions` prompt validation: a string, or a list of exactly one string (a list of
/// one is taken as that one prompt; `n` is not supported). An absent, null or non-string prompt is
/// the plain "a string or a list of strings" 400. Split from the handler so it is testable without
/// an HTTP stack.
pub(super) fn completions_prompt(request: &Value) -> Result<String, String> {
    let prompt = request
        .get("prompt")
        .filter(|value| !value.is_null())
        .ok_or_else(|| "prompt: a string or a list of strings".to_string())?;
    match prompt {
        Value::Array(items) => {
            if !items.iter().all(|item| item.is_string()) {
                return Err(
                    "prompt: a string or a list of strings (one completion; a list of one is taken)"
                        .to_string(),
                );
            }
            if items.len() != 1 {
                return Err("prompt: a list names exactly one prompt (n is not supported)".to_string());
            }
            Ok(items[0].as_str().expect("every list item is a string").to_string())
        }
        Value::String(text) => Ok(text.clone()),
        _ => Err("prompt: a string or a list of strings".to_string()),
    }
}

/// A `cmpl-<24 hex>` completion id, matching `serve/handler_raw.py`'s `"cmpl-" + uuid.uuid4().hex[:24]`.
pub(super) fn completion_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("cmpl-{}", &hex[..COMPLETION_ID_HEX])
}

/// A `kcpp-<24 hex>` live-request id for the KoboldAI paths, matching `serve/handler_raw.py`'s
/// `"kcpp-" + uuid.uuid4().hex[:24]`.
pub(super) fn kobold_request_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("kcpp-{}", &hex[..COMPLETION_ID_HEX])
}

/// The session headers a load balancer names its flows by, in tinyllb's order (Python's
/// `SESSION_HEADERS`). Deliberately not here: `x-client-request-id`, which identifies one request
/// and would give every turn a session of its own. The configured extras (`shared.session_headers`,
/// server.py:644's `--session-headers`) come first — [`session_id_from`] takes them.
pub(super) const SESSION_HEADERS: [&str; 8] = [
    "x-opencode-session-id",
    "x-opencode-session",
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
];

/// The conversation this request belongs to, or None when it names no session (Python's
/// `_session_id`, handler.py:180-189): the first session header carrying a non-blank value —
/// stripped, as Python's is — else the request body's own `session_id` when it is a non-blank
/// string, verbatim. The launch's configured extras (`extras`, server.py:644) are read first, and
/// a built-in an extra repeats drops out (handler.py:183). Shared with the `/v1/answer_now`
/// control route, which feeds it to the live registry (handler.py:752).
pub(crate) fn session_id_from(headers: &HeaderMap, request: &Value, extras: &[String]) -> Option<String> {
    let order: Vec<&str> = if extras.is_empty() {
        SESSION_HEADERS.to_vec()
    } else {
        extras
            .iter()
            .map(|name| name.as_str())
            .chain(
                SESSION_HEADERS
                    .iter()
                    .copied()
                    .filter(|name| !extras.iter().any(|extra| extra == name)),
            )
            .collect()
    };
    for name in order {
        let value = headers
            .get(name)
            .and_then(|value| value.to_str().ok())
            .unwrap_or("")
            .trim();
        if !value.is_empty() {
            return Some(value.to_string());
        }
    }
    match request.get("session_id") {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        _ => None,
    }
}

/// The per-request opt-in to pin a session to one slot (Python's `_pin_session`): the
/// `x-session-conversations: 1` header, stripped.
pub(crate) fn pin_session_from(headers: &HeaderMap) -> bool {
    headers
        .get("x-session-conversations")
        .and_then(|value| value.to_str().ok())
        .map(|value| value.trim() == "1")
        .unwrap_or(false)
}

/// The client's own request id (Python's `_open_live`'s `client`): stripped, blank or absent reads
/// as none, and it is kept to 256 characters.
pub(crate) fn client_request_id_from(headers: &HeaderMap) -> Option<String> {
    let value = headers
        .get("x-client-request-id")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .trim();
    if value.is_empty() {
        None
    } else {
        Some(value.chars().take(256).collect())
    }
}

/// The prompt head a pooled model's turn carries so the pool can warm on it (Python's `_take_turn`:
/// `"text\n" + prompt[:POOL_PREFIX_CHARS]`, only for a pooled model whose request names no session).
/// The turn keeps the prefix to `POOL_PREFIX_CHARS`, as Python's turn does.
pub(super) fn pool_prefix(
    router: &Router,
    unit: &Arc<dyn RouterUnit>,
    live: &LiveRequest,
    prompt: &str,
) -> String {
    if live.session().is_some() || !router.is_pooled(unit) {
        return String::new();
    }
    let head: String = prompt.chars().take(crate::router::POOL_PREFIX_CHARS).collect();
    format!("text\n{head}")
}

/// Ends the request's router turn and closes its live entry when the handler returns (Python's
/// `_end_request`: `router.leave(self.turn)` + `router.live.close(self.live)`). The service-level
/// `drop_embeddings` / `monitor.finish` are not on this seam yet.
pub(crate) struct TurnGuard {
    pub(crate) router: Arc<Router>,
    pub(crate) turn: Option<Arc<Turn>>,
    pub(crate) live: Arc<LiveRequest>,
}

impl Drop for TurnGuard {
    fn drop(&mut self) {
        if let Some(turn) = &self.turn {
            self.router.leave(turn);
        }
        self.router.live_close(&self.live);
    }
}

/// Wait for the turn to be granted, which may take a swap (Python's `_take_turn`'s wait loop:
/// `router.wait` / `poll_s` / `check_timeout`). The client-cancel check — `cancel.is_set()` raising
/// `ClientGone` — and the stream's keep-alive beat are deferred: this path buffers the whole answer,
/// so there is no socket to watch or write to while the request queues. The control routes' loads
/// (handler.py's `/load`, `/v1/load`) take their turns through the same loop.
pub(crate) fn wait_for_turn(router: &Router, turn: &Arc<Turn>) -> Result<(), ServerFailure> {
    wait_for_turn_until(router, turn, &AtomicBool::new(false))
}

/// [`wait_for_turn`] that also gives up, with `ClientGone`, once `gone` is set: the check runs on
/// every poll beat, so an abandoned request leaves the queue within one beat instead of waiting
/// out its whole turn.
pub(super) fn wait_for_turn_until(
    router: &Router,
    turn: &Arc<Turn>,
    gone: &AtomicBool,
) -> Result<(), ServerFailure> {
    let left = || ServerFailure::ClientGone("the client left while the request waited".to_string());
    if gone.load(Ordering::SeqCst) {
        return Err(left());
    }
    if !router.wait(turn, Some(0.0))? {
        loop {
            if gone.load(Ordering::SeqCst) {
                return Err(left());
            }
            if router.wait(turn, Some(router.poll_s(turn, crate::handler_routes::TURN_POLL_S)))? {
                break;
            }
            router.check_timeout(turn)?;
        }
    }
    Ok(())
}

/// Sets its flag when dropped: the handler future being dropped (the client disconnected) is how an
/// async handler learns the client is gone. The async queue wait no longer needs it (a cancelled
/// task simply stops), so this only backs [`wait_for_turn_until`]'s tests now.
#[cfg(test)]
pub(super) struct SetOnDrop(pub(super) Arc<AtomicBool>);

#[cfg(test)]
impl Drop for SetOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// The async handlers' queue wait: [`Router::wait_async`] — an async task, not a blocking-pool
/// thread. A client that disconnects drops this future, which cancels the wait outright; the
/// handler's turn guard then leaves the queue, so the request doesn't wait for a turn, load the
/// model and generate a reply nobody will read.
pub(crate) async fn wait_for_turn_async(
    router: &Arc<Router>,
    turn: &Arc<Turn>,
) -> Result<(), ServerFailure> {
    router.wait_async(turn).await
}

/// Runs synchronous, possibly long work (a queue wait, a model load, prompt preparation, a whole
/// non-streaming generation) from an async handler without starving the runtime. Called bare, that
/// work pins a worker thread for its whole duration, so a few queued requests stall health checks,
/// auth and the console. On a multi-thread runtime this is `block_in_place`: the worker's other
/// tasks move to a fresh thread while this one blocks. A current-thread runtime (the unit tests')
/// cannot do that and panics on `block_in_place`, so the work just runs in place there.
pub(crate) fn blocking<R>(work: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(work)
        }
        _ => work(),
    }
}

/// Sets a run's `cancel` event when dropped, unless disarmed: the handler future being dropped (the
/// client disconnected mid-generation) is how a non-streaming handler learns the client is gone.
pub(super) struct CancelOnDrop {
    pub(super) cancel: Arc<crate::engine_control::WakeEvent>,
    pub(super) armed: bool,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.cancel.set();
        }
    }
}

/// A stream that sets its run's `cancel` event when the consumer drops it — the client leaving
/// mid-stream — unless the stream has already run to its end. This is the streaming half of the
/// client-disconnect wire: the chat routes answer a streaming request from a worker thread feeding
/// an SSE body, so the handler future is already gone by the time the client leaves, and dropping
/// the SSE body is the only signal that the consumer is no longer there. A request still queued at
/// the service level then sees its `cancel` at the next turn-wait beat and gives up its place
/// instead of holding it until the first token (handoff 5.3); Python's equivalent is the
/// `GeneratorExit` that reaches the queue-wait keep-alive when the SSE loop's consumer closes.
///
/// The stream ending on its own — `Poll::Ready(None)`, the worker closing the channel after the run
/// — disarms the guard, so a reply that ran to completion never cancels itself.
pub(crate) struct CancelOnStream<S> {
    pub(super) inner: S,
    pub(super) on_drop: CancelOnDrop,
}

impl<S> CancelOnStream<S> {
    /// Wraps `inner`, setting `cancel` if the wrapped stream is dropped before it has ended.
    pub(crate) fn new(inner: S, cancel: &Arc<WakeEvent>) -> Self {
        Self {
            inner,
            on_drop: CancelOnDrop {
                cancel: Arc::clone(cancel),
                armed: true,
            },
        }
    }
}

impl<S: futures_core::Stream + Unpin> futures_core::Stream for CancelOnStream<S> {
    type Item = S::Item;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let mut this = self.as_mut();
        match futures_core::Stream::poll_next(std::pin::Pin::new(&mut this.inner), cx) {
            std::task::Poll::Ready(None) => {
                // The worker closed the channel: the run finished, so the guard coming off with the
                // response body afterwards must not read that as a disconnect.
                this.on_drop.armed = false;
                std::task::Poll::Ready(None)
            }
            outcome => outcome,
        }
    }
}

/// A non-streaming handler's generation: `work` (which owns the run, and the [`TurnGuard`], so the
/// turn is held until the run has really ended) on the blocking pool, awaited. Unlike running it
/// inline, a client that disconnects drops this future, which sets `cancel`; the run winds down at
/// its next check instead of generating a whole reply nobody will read. `Err` only when the runtime
/// shut down under the job; a panic in `work` is re-raised.
pub(crate) async fn run_unless_dropped<R: Send + 'static>(
    cancel: &Arc<crate::engine_control::WakeEvent>,
    work: impl FnOnce() -> R + Send + 'static,
) -> Result<R, ServerFailure> {
    let mut on_drop = CancelOnDrop { cancel: Arc::clone(cancel), armed: true };
    let outcome = tokio::task::spawn_blocking(work).await;
    on_drop.armed = false;
    match outcome {
        Ok(done) => Ok(done),
        Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
        Err(_) => Err(ServerFailure::ClientGone("the server is shutting down".to_string())),
    }
}





/// The status, the error body's `error` and whether the answer carries Retry-After that a lifecycle
/// failure earns (Python's `do_POST`'s except clauses, handler.py:846-879, and `_queue_refused`):
/// a full queue is a 429 with a `rate_limit_error`, a queue that ran out a 503, a busy model a 409,
/// a starting or paused server a 503 — each with Retry-After — and the rest a plain 503
/// server_error. Python's queue bodies carry `param` and `code` (`responses_error_body`). An engine
/// death carries the restart hint while the server runs (Python's `_died`); `ClientGone` writes
/// nothing in Python — the request left while it queued — and cannot arise here, the client-cancel
/// watch being deferred, so the plain 503 stands for it rather than the answer vanishing.
pub(super) fn server_failure_parts(failure: &ServerFailure, stopping: bool) -> (StatusCode, Value, bool) {
    let message = failure.message();
    match failure {
        ServerFailure::QueueFull(_) => (
            StatusCode::TOO_MANY_REQUESTS,
            json!({ "message": message, "type": "rate_limit_error",
                    "param": null, "code": "rate_limit_exceeded" }),
            true,
        ),
        ServerFailure::QueueTimeout(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "message": message, "type": "server_error",
                    "param": null, "code": "queue_timeout" }),
            true,
        ),
        ServerFailure::ModelBusy(_) => (
            StatusCode::CONFLICT,
            json!({ "type": "model_busy", "message": message }),
            false,
        ),
        ServerFailure::ServerStarting(_) | ServerFailure::ServerPaused(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "type": "server_error", "message": message }),
            true,
        ),
        other if other.is_engine_death() => {
            let died = if stopping {
                message.to_string()
            } else {
                format!("{message}; the next request restarts it")
            };
            (
                StatusCode::SERVICE_UNAVAILABLE,
                json!({ "type": "server_error", "message": died }),
                false,
            )
        }
        // `GpuBusy`, `EngineStarting`, `ModelUnavailable`, `EngineStuck` and `WakeBlocked` read as
        // a plain 503 server_error, as Python's matching except clauses do.
        _ => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "type": "server_error", "message": message }),
            false,
        ),
    }
}

/// [`server_failure_parts`] as the answer: the 4xx/5xx with its OpenAI-shaped error body, plus the
/// Retry-After the starting and queue refusals carry. The control routes' handlers map their
/// engine failures through it as well (Python's `do_POST` outer except clauses).
pub(crate) fn server_failure_response(failure: &ServerFailure, stopping: bool) -> Response {
    let (status, error, retry) = server_failure_parts(failure, stopping);
    let mut response = (status, Json(json!({ "error": error }))).into_response();
    if retry {
        response.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from_str(&RETRY_AFTER_S.to_string()).expect("a Retry-After number"),
        );
    }
    response
}

/// Render a raw run's failure: the request's own fault (a client error, a KV-room refusal, a context
/// overflow) is a 400, the engine's own failure a 500, and an engine that died or went silent a 503
/// the client can retry against.
pub(crate) fn render_raw_failure(failure: &SoloFailure) -> Response {
    match failure {
        SoloFailure::Request(request) => {
            let status = if request.is_engine() {
                StatusCode::INTERNAL_SERVER_ERROR
            } else {
                StatusCode::BAD_REQUEST
            };
            error_response(status, request.message())
        }
        SoloFailure::Died(_) | SoloFailure::Silent(_) => {
            error_response(StatusCode::SERVICE_UNAVAILABLE, failure.message())
        }
    }
}
