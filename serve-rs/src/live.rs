//! serve/live.py — the requests being answered, by id and by session, so a client can steer one
//! while it runs ("answer now").
//!
//! Python -> Rust correspondences:
//!   * `collections.OrderedDict` / insertion-ordered `dict` -> `indexmap::IndexMap`, which keeps the
//!     insertion order that `reversed(self.live.values())`, `move_to_end` and `popitem(last=False)`
//!     rely on.
//!   * `threading.Lock` -> a `std::sync::Mutex` around the registry.
//!   * A request's mutable scalars (state / thinking / the answer-now flag) are atomics: Python
//!     leaned on the GIL to make those reads and writes atomic, and the answer-now endpoint touches
//!     them from another thread while the request's own service loop is mutating them.  A request is
//!     therefore shared as `Arc<LiveRequest>`.
//!   * `threading.Event` for answer-now is only ever `.set()` / `.is_set()` (never waited on or
//!     cleared), so an `AtomicBool` flag is the faithful counterpart; `Service.run` polls it in its
//!     token loop.
//!   * `AnswerNowRefused(Exception)` -> a struct that is both `std::error::Error` and carries the
//!     HTTP status, the stable code, the sentence and the request's state; `body()` reproduces the
//!     error JSON.

#![allow(dead_code)] // TODO(p4-handler + p4-router-service): the /v1/answer_now route and Service.run's token loop consume this; the request_fields status rows belong to service_status.

use std::sync::atomic::{AtomicBool, AtomicI8, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

/// Finished ids remembered, so a late call hears "finished" rather than "unknown".
pub const FINISHED_KEPT: usize = 1024;

/// The three values of a request's `thinking` field: unknown (None until the prompt is rendered),
/// or whether the reply thinks.  Python's None/True/False become -1/1/0.
const THINKING_UNKNOWN: i8 = -1;
const THINKING_FALSE: i8 = 0;
const THINKING_TRUE: i8 = 1;

/// What a request is doing.  "queued": waiting for its turn; "prompt": the engine reads the prompt;
/// "thinking" and "answering": writing its reply, in or after the thinking; "finished": ended.
/// Stored in an `AtomicU8` by discriminant (see `LiveRequest::state`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveState {
    Queued = 0,
    Prompt = 1,
    Thinking = 2,
    Answering = 3,
    Finished = 4,
}

impl LiveState {
    pub fn as_str(&self) -> &'static str {
        match self {
            LiveState::Queued => "queued",
            LiveState::Prompt => "prompt",
            LiveState::Thinking => "thinking",
            LiveState::Answering => "answering",
            LiveState::Finished => "finished",
        }
    }

    fn as_u8(self) -> u8 {
        self as u8
    }

    fn from_u8(v: u8) -> LiveState {
        match v {
            0 => LiveState::Queued,
            1 => LiveState::Prompt,
            2 => LiveState::Thinking,
            3 => LiveState::Answering,
            _ => LiveState::Finished,
        }
    }
}

/// One request's id, session and state, and its answer-now signal, which `Service.run` reads in its
/// token loop.  Shared across threads as `Arc<LiveRequest>`; the mutable scalars are atomics.
pub struct LiveRequest {
    id: String,
    session: Option<String>,
    client_id: Option<String>,
    state: AtomicU8,
    thinking: AtomicI8,
    answer_now: AtomicBool,
}

impl LiveRequest {
    fn new(rid: &str, session: Option<&str>, client_id: Option<&str>) -> Self {
        Self {
            id: rid.to_string(),
            session: session.map(str::to_string),
            client_id: client_id.map(str::to_string),
            state: AtomicU8::new(LiveState::Queued.as_u8()),
            thinking: AtomicI8::new(THINKING_UNKNOWN),
            answer_now: AtomicBool::new(false),
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn session(&self) -> Option<&str> {
        self.session.as_deref()
    }
    pub fn client_id(&self) -> Option<&str> {
        self.client_id.as_deref()
    }

    pub fn state(&self) -> LiveState {
        LiveState::from_u8(self.state.load(Ordering::SeqCst))
    }
    pub fn set_state(&self, state: LiveState) {
        self.state.store(state.as_u8(), Ordering::SeqCst);
    }

    /// Whether the reply thinks; None until the prompt is rendered (`live.thinking = bool(...)`).
    pub fn thinking(&self) -> Option<bool> {
        match self.thinking.load(Ordering::SeqCst) {
            THINKING_FALSE => Some(false),
            THINKING_TRUE => Some(true),
            _ => None,
        }
    }
    pub fn set_thinking(&self, thinking: bool) {
        self.thinking.store(
            if thinking { THINKING_TRUE } else { THINKING_FALSE },
            Ordering::SeqCst,
        );
    }

    /// The answer-now signal: Python's `req.answer_now.set()`.
    pub fn signal_answer_now(&self) {
        self.answer_now.store(true, Ordering::SeqCst);
    }
    /// Python's `req.answer_now.is_set()`, polled by `Service.run` in its token loop.
    pub fn answer_now_is_set(&self) -> bool {
        self.answer_now.load(Ordering::SeqCst)
    }
}

/// An answer-now call that cannot apply: the HTTP status, a stable code, the sentence and the
/// request's state.  `str(self)` is the sentence (Python's `super().__init__(message)`).
#[derive(Debug)]
pub struct AnswerNowRefused {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub state: Option<String>,
}

impl AnswerNowRefused {
    pub fn new(status: u16, code: &str, message: &str, state: Option<&str>) -> Self {
        Self {
            status,
            code: code.to_string(),
            message: message.to_string(),
            state: state.map(str::to_string),
        }
    }

    /// The error JSON: a 404 is a not_found_error, anything else an invalid_request_error; the state
    /// rides along only when the refusal names one.
    pub fn body(&self) -> Value {
        let err_type = if self.status == 404 {
            "not_found_error"
        } else {
            "invalid_request_error"
        };
        let mut err = Map::new();
        err.insert("type".into(), Value::String(err_type.to_string()));
        err.insert("code".into(), Value::String(self.code.clone()));
        err.insert("message".into(), Value::String(self.message.clone()));
        if let Some(state) = &self.state {
            err.insert("state".into(), Value::String(state.clone()));
        }
        let mut root = Map::new();
        root.insert("error".into(), Value::Object(err));
        Value::Object(root)
    }
}

impl std::fmt::Display for AnswerNowRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for AnswerNowRefused {}

/// Only the server-issued id and current phase belong in a public status row.
pub fn request_fields(req: Option<&LiveRequest>) -> Value {
    match req {
        Some(req) => json!({ "request_id": req.id(), "request_state": req.state().as_str() }),
        None => json!({}),
    }
}

struct Inner {
    live: IndexMap<String, Arc<LiveRequest>>,
    finished: IndexMap<String, String>, // id -> its request id
}

/// Every running request across the served models, and the ids of the last ones that finished.
pub struct LiveRequests {
    inner: Mutex<Inner>,
}

impl LiveRequests {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                live: IndexMap::new(),
                finished: IndexMap::new(),
            }),
        }
    }

    /// Register a new request; the caller keeps the handle and hands it to `Service.run`, which
    /// mutates its state and polls its answer-now signal.
    pub fn open(&self, rid: &str, session: Option<&str>, client_id: Option<&str>) -> Arc<LiveRequest> {
        let req = Arc::new(LiveRequest::new(rid, session, client_id));
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.live.insert(rid.to_string(), req.clone());
        req
    }

    /// The request is over: mark it finished, drop it from `live` if it is still the entry its id
    /// names, remember its id(s) among the finished, and trim the remembers to `FINISHED_KEPT`.
    pub fn close(&self, req: &Arc<LiveRequest>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        req.set_state(LiveState::Finished);
        let stored_is_this_one = inner
            .live
            .get(req.id())
            .is_some_and(|stored| Arc::ptr_eq(stored, req));
        if stored_is_this_one {
            inner.live.shift_remove(req.id());
        }
        for key in [Some(req.id()), req.client_id()].into_iter().flatten() {
            if key.is_empty() {
                continue;
            }
            inner.finished.insert(key.to_string(), req.id().to_string());
            if let Some((idx, _, _)) = inner.finished.get_full(key) {
                let last = inner.finished.len() - 1;
                if idx != last {
                    inner.finished.move_index(idx, last);
                }
            }
        }
        while inner.finished.len() > FINISHED_KEPT {
            inner.finished.shift_remove_index(0);
        }
    }

    /// Ask a request to end its thinking and answer; the reply names its state.  A request still
    /// queued or reading its prompt takes it too: its thinking closes at its first token.
    /// `AnswerNowRefused` when it cannot apply.
    pub fn answer_now(
        &self,
        request_id: Option<&str>,
        session: Option<&str>,
    ) -> Result<Value, AnswerNowRefused> {
        let has_target =
            request_id.is_some_and(|s| !s.is_empty()) || session.is_some_and(|s| !s.is_empty());
        if !has_target {
            return Err(AnswerNowRefused::new(
                400,
                "no_target",
                "name the request: request_id, or session_id (or a session header)",
                None,
            ));
        }
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let req = find(&inner, request_id, session)?;
        let state = req.state();
        if req.thinking() == Some(false) {
            return Err(AnswerNowRefused::new(
                409,
                "not_thinking",
                &format!("request {} runs with thinking off", req.id()),
                Some(state.as_str()),
            ));
        }
        if !matches!(state, LiveState::Queued | LiveState::Prompt | LiveState::Thinking) {
            return Err(AnswerNowRefused::new(
                409,
                "not_thinking",
                &format!("request {} is already {}", req.id(), state.as_str()),
                Some(state.as_str()),
            ));
        }
        req.signal_answer_now();
        Ok(json!({
            "object": "answer_now",
            "request_id": req.id(),
            "state": state.as_str()
        }))
    }

    /// How many requests are running (the length of the Python `live` dict).
    pub fn live_count(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).live.len()
    }
}

/// The live request named by its id (Basalt's or the client's x-client-request-id), else the
/// session's newest.  An empty-string id is treated as absent, matching Python's truthiness.
fn find(
    inner: &Inner,
    request_id: Option<&str>,
    session: Option<&str>,
) -> Result<Arc<LiveRequest>, AnswerNowRefused> {
    if let Some(rid) = request_id.filter(|s| !s.is_empty()) {
        // The id names a live request directly, else the newest live request whose client_id matches.
        let req = inner
            .live
            .get(rid)
            .cloned()
            .or_else(|| {
                inner
                    .live
                    .values()
                    .rev()
                    .find(|r| r.client_id() == Some(rid))
                    .cloned()
            });
        if let Some(req) = req {
            return Ok(req);
        }
        if let Some(original) = inner.finished.get(rid) {
            return Err(AnswerNowRefused::new(
                409,
                "not_thinking",
                &format!("request {} has finished", original),
                Some("finished"),
            ));
        }
        return Err(AnswerNowRefused::new(
            404,
            "unknown_request",
            &format!("no running or recent request {}", rid),
            None,
        ));
    }
    let req = inner
        .live
        .values()
        .rev()
        .find(|r| r.session() == session)
        .cloned();
    match req {
        Some(req) => Ok(req),
        None => Err(AnswerNowRefused::new(
            404,
            "unknown_session",
            &format!("no running request in session {}", session.unwrap_or("None")),
            None,
        )),
    }
}

#[cfg(test)]
#[path = "../test/test_live.rs"]
mod tests;
