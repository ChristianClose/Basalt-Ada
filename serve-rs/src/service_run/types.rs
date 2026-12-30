#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// Constants mirrored from the Python (semantic names, no magic numbers).
// ---------------------------------------------------------------------------


/// Python's `serve/service.py` module-level `UNOPENED`: the parser states where thinking has not
/// started and can still be opened.
pub(super) const UNOPENED: &[&str] = &["between", "header"];

// The `run` body reaches these under short alias names.
pub(super) type RequestStatusAlias = RequestStatus;
pub(super) type WaitingRowAlias = WaitingRow;
pub(super) type TurnWaitAlias = TurnWait;
pub(super) type AnswerRoomAlias = AnswerRoom;

/// The consumer's verdict on a yielded [`ServiceItem`]. `Stop` is the consumer leaving early —
/// Python's `GeneratorExit`: the run winds down and returns without emitting `Done`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ServiceFlow {
    /// The consumer took the item; keep going.
    Continue,
    /// The consumer left; wind down (finish `"disconnect"`) and stop emitting.
    Stop,
}

/// `run`'s request bundle — Python's `run` signature arguments. `ids` is a prompt that is either
/// token ids or a text prompt (modelled on [`PassPrompt`]); `cancel` is the request's wake event;
/// `live` is the optional live-request handle the run updates.
pub struct RunRequest<'a> {
    /// The prompt: token ids or text (Python's `ids`).
    pub ids: PassPrompt<'a>,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The tool schemas (Python's `tools`); `None` sends none.
    pub tools: Option<&'a [Value]>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides (Python's `sampling`); `None` sends none.
    pub sampling: Option<&'a Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<String>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Whether tool calls stream as they are written (Python's `stream_tools`).
    pub stream_tools: bool,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// The chat prompt the [`RouterUnit::run`](crate::router::RouterUnit::run) seam carries: the owned
/// form of [`PassPrompt`], so a handler holding an `Arc<dyn RouterUnit>` can hand the model's
/// service its prompt without borrowing the handler's own state across the run. Python's chat
/// handler owns its prompt the same way (`handler_chat.py` runs `svc.prepare(...)`'s result).
#[derive(Debug)]
pub enum ChatPrompt {
    /// A rendered text prompt (Python's `_prepare_text`'s `PromptText` inputs): the unit builds the
    /// [`PromptText`] from its core's tokenizer and the engine settles its count through it.
    Text {
        /// The rendered prompt with its tail (Python's `PromptText`'s `text`).
        text: String,
        /// Character spans of the body where special-token text stays text (Python's `plain`).
        plain: Vec<(i64, i64)>,
        /// Character offsets of the body where tokenizing starts afresh (Python's `cuts`).
        cuts: Vec<i64>,
        /// The forced opening, encoded on its own (Python's `tail`); empty when nothing is forced.
        tail: String,
        /// The answer cap is a cap: cut to the room the context leaves (Python's `clip`).
        clip: bool,
        /// The cap was asked and is eligible for fitting (Python's `prompt.asked_max_new = max_new`
        /// when `fit_max_tokens and not unset`): the engine logs the shortening when it cuts it.
        asked: bool,
    },
    /// Token ids (Python's `_prompt_ids`' result): the media path, encoded server-side already.
    Ids(Vec<u32>),
}

/// Per-request embeddings file guard: removes the `.sve` file when dropped unless already removed.
#[derive(Debug)]
pub struct EmbeddingsGuard(pub String);

impl Drop for EmbeddingsGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// What [`ServiceCore::prepare`](crate::service_core::ServiceCore::prepare) settled: the owned
/// form of Python's `prepare`'s `(ids, thinking, max_new)` triple, plus any per-request embeddings file.
#[derive(Debug)]
pub struct ChatPrepared {
    /// The prompt to run (Python's `ids`).
    pub prompt: ChatPrompt,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The settled answer cap (Python's `max_new`).
    pub max_new: i64,
    /// Per-request media embeddings file guard, owned by this request so concurrent prepares never clobber it.
    pub embeddings: Option<Arc<EmbeddingsGuard>>,
}

/// The borrowed inputs of a chat request's preparation (Python's `prepare`'s arguments, as
/// `handler_chat.py` passes them: the converted messages, the forced tools, the request's kwargs,
/// the asked cap and the forced opening).
pub struct ChatPrepareArgs<'a> {
    /// The template messages (Python's `messages`).
    pub messages: &'a [Value],
    /// The tool schemas as the template takes them (Python's `tools`); `None` sends none.
    pub tools: Option<&'a Value>,
    /// The request's template kwargs, before the service's `thinking_kwargs` pass (Python's `kw`).
    pub kwargs: &'a Map<String, Value>,
    /// The asked answer cap; `<= 0` is unset, the rest of the context (Python's `max_new`).
    pub max_new: i64,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<&'a str>,
}

/// Why a chat request could not be prepared: Python's `prepare` raises `EngineStarting` — a 503
/// the client can retry — or the request's own refusals, which [`RequestError`] classifies (the
/// 400s and the engine's own 500).
#[derive(Debug)]
pub enum PrepareFailure {
    /// Python's `EngineStarting`: the engine has no context size to plan with yet.
    Starting(String),
    /// The request's refusal or the engine's, classified as [`RequestError`] is.
    Request(RequestError),
}

/// The owned chat-request bundle: [`RunRequest`]'s fields owned, so a handler holding an
/// `Arc<dyn RouterUnit>` can run one chat request through the model's service. Python's chat
/// handler owns these the same way (`handler_chat.py`: `req`, `tools`, `max_new`, `cancel`, …).
pub struct ChatRunArgs {
    /// The prompt to run (Python's `ids`).
    pub prompt: ChatPrompt,
    /// Whether the reply may think (Python's `thinking`).
    pub thinking: bool,
    /// The tool schemas (Python's `tools`); `None` sends none.
    pub tools: Option<Vec<Value>>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides, `stop` included (Python's `sampling`); `None` sends none.
    pub sampling: Option<Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: Arc<WakeEvent>,
    /// The opening of the call the reply must make (Python's `force`); `None` forces nothing.
    pub force: Option<String>,
    /// The session key (Python's `session`).
    pub session: Option<String>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Whether tool calls stream as they are written (Python's `stream_tools`).
    pub stream_tools: bool,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
    /// Per-request media embeddings file guard from `ChatPrepared`.
    pub embeddings: Option<Arc<EmbeddingsGuard>>,
}

/// The original prompt (`ids`), owned so a continuation can turn it into a plain id list. The
/// text case keeps the caller's [`PromptText`] by mutable reference (the engine settles `n`
/// through it); the ids case is owned because the continuation appends to it.
pub(crate) enum ReqPrompt<'a> {
    Text(&'a mut PromptText),
    Ids(Vec<u32>),
}

impl<'a> ReqPrompt<'a> {
    /// True for a text prompt (Python's `isinstance(ids, PromptText)`).
    pub(crate) fn is_text(&self) -> bool {
        matches!(self, ReqPrompt::Text(_))
    }

    /// The prompt's token count (Python's `len(ids)`): a text prompt's engine-settled `n` once the
    /// engine has counted it, else `PromptText::len()`'s O(1) estimate — without forcing Rust-side
    /// BPE encoding on text-prompt (`GENT`) requests.
    pub(crate) fn len(&self) -> i64 {
        match self {
            ReqPrompt::Text(pt) => pt.len(),
            ReqPrompt::Ids(ids) => ids.len() as i64,
        }
    }

    /// Borrow the text prompt, if this is one.
    pub(crate) fn as_text(&mut self) -> Option<&mut PromptText> {
        match self {
            ReqPrompt::Text(pt) => Some(pt),
            ReqPrompt::Ids(_) => None,
        }
    }
}

/// Map a Python `ValueError` message raised during setup onto the failure family. These are
/// request-validation faults (a bad budget, an unencodable control token), so they surface as a
/// client error — the handler port may refine the variant.
pub(super) fn setup_failure(message: String) -> SoloFailure {
    SoloFailure::Request(RequestError::Client(message))
}

/// True when Python's truthy `force` is set (a non-empty string).
pub(super) fn force_set(force: &Option<String>) -> bool {
    force.as_deref().is_some_and(|f| !f.is_empty())
}

// ---------------------------------------------------------------------------
// The `cut` closure, as a pure function (testable without the engine/GPU).
// ---------------------------------------------------------------------------

/// Python's `cut` closure (service.py:64–81): the events with the answer text cut at a stop
/// string, and the answer's own call markup held back by the [`ToolMarkupHold`].
///
/// `stops` is `None` when the request carries no stop strings; `hold` accumulates the trailing
/// tool-call markup. Returns the events to emit (possibly trimmed) with `hold` advanced.
pub fn cut_events(
    stops: Option<&mut StopMatcher>,
    hold: &mut ToolMarkupHold,
    evs: Vec<Event>,
) -> Vec<Event> {
    let Some(stops) = stops else {
        return hold.push(evs);
    };
    let mut out: Vec<Event> = Vec::new();
    for ev in evs {
        if stops.hit().is_some() {
            break; // nothing after the stop string
        }
        if ev.kind == EventKind::Content {
            let text = stops.push(&ev.text);
            if !text.is_empty() {
                out.push(Event::content(text));
            }
            continue;
        }
        // A stop string does not span a tool call or thinking: flush the held tail as content.
        let held = stops.flush();
        if !held.is_empty() {
            out.push(Event::content(held));
        }
        out.push(ev);
    }
    hold.push(out)
}

// ---------------------------------------------------------------------------
// Small helpers the `run` body reaches by name.
// ---------------------------------------------------------------------------

/// Python's `isinstance(parser, OutputParser)` — the [`Parser`] trait's [`is_base`](Parser::is_base).
pub(super) fn parser_is_output(parser: &dyn Parser) -> bool {
    parser.is_base()
}

/// Python's `wait_key = object()`: a unique per-request key for the `self.waiting` map and the FIFO
/// turn. Python uses the object's identity (`id(wait_key)`); this is a process-wide counter, which is
/// unique for the same purpose.
#[derive(Debug)]
pub struct WaitKey(usize);

impl WaitKey {
    /// A fresh, unique key.
    pub fn new() -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        WaitKey(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
    /// The key as the `self.waiting` map's index (Python's `id(wait_key)`).
    pub fn id(&self) -> usize {
        self.0
    }
    /// The key the FIFO turn waits under (the same integer).
    pub fn key(&self) -> usize {
        self.0
    }
}

impl Default for WaitKey {
    fn default() -> Self {
        Self::new()
    }
}

/// Python's `self.answer_room` is the string `"auto"` or a token count; the Rust [`AnswerRoom`] is an
/// enum. The count when it is one.
pub(super) fn answer_room_value(room: &AnswerRoom) -> Option<i64> {
    match room {
        AnswerRoom::Auto => None,
        AnswerRoom::Tokens(n) => Some(*n),
    }
}

/// Python's `self._progress(last_print, st=st)` (service.py:289/348): the progress print that also
/// updates the rate window, on its one-second cadence. `rate` is the request's window in Python but
/// [`ServiceCore::progress`] ignores it (it trims the window inside [`ServiceCore::note`]).
pub(super) fn self_progress<T: ControlSource + DetokSource + CoreTokenizer>(
    core: &mut ServiceCore<T>,
    last_print: f64,
    st: &Arc<Mutex<RequestStatus>>,
) -> f64 {
    core.progress(last_print, 1.0, Some(st))
}

/// Python's `run_last is not last0` freshness check as a generation comparison: the engine's `last`
/// once a run rebound it this pass, else `None`. `pass_last0` is the generation snapshotted before the
/// pass; a differing generation means this pass rebound `last` (engine_stats.rs).
pub(crate) fn fresh_last_for(pass_last0: Option<&RunState>, run_last: Option<&RunState>) -> Option<RunStats> {
    let base_gen = pass_last0.map(|r| r.last_gen).unwrap_or(u64::MAX);
    run_last
        .filter(|rl| rl.last_gen != base_gen)
        .map(|rl| rl.last.clone())
}

/// The prompt the engine is reading right now: a continuation's id list once one has happened, else
/// the original prompt's ids (a text prompt's engine-settled count, else its encoding). Python reads
/// `prompt.ids()` / `len(prompt)` at the checkpoints that extend the prompt.
pub(crate) fn current_prompt_ids(ids: &mut ReqPrompt, cont: Option<&Vec<u32>>) -> Vec<u32> {
    if let Some(v) = cont {
        return v.clone();
    }
    match ids {
        ReqPrompt::Text(pt) => pt.ids(),
        ReqPrompt::Ids(v) => v.clone(),
    }
}

/// Python's `is_rest_of_ctx` (service.py:250–260): true when this pass's first token would land
/// exactly at the end of the context, so the engine's EOS is not counted against the reply. `ids_clip`
/// is the original prompt's clip flag; `prompt_n` the current prompt's length (a continuation's id
/// count, or the text prompt's engine-settled `n`, `None` when that is unset — Python returns false
/// there). The per-token call site reads these once per pass (the in-flight pass borrows the prompt),
/// mirroring the module docs' captured-`len` deviation.
pub(super) fn is_rest_of_ctx(
    ids_clip: bool,
    prompt_n: Option<i64>,
    engine: &Arc<dyn EngineFacts>,
    max_new: i64,
    n_pass0: i64,
) -> bool {
    // `self.engine.max_context or getattr(self.engine, "known_ctx", 0)` — max_context when set.
    let max_ctx = engine.max_context() as i64;
    let ctx_now = if max_ctx != 0 { max_ctx } else { engine.known_ctx() as i64 };
    if !(ids_clip && ctx_now > 0) {
        return false;
    }
    let Some(prompt_n) = prompt_n else {
        return false; // Python: `if prompt.n is None: return False`
    };
    max_new - n_pass0 == ctx_now - crate::errors::CTX_SLACK - prompt_n
}

/// The `is_rest_of_ctx` inputs read off the live prompt: the original prompt's clip flag and the
/// current prompt's length (a continuation's, else the text prompt's settled `n`).
pub(super) fn rest_of_ctx_inputs(ids: &ReqPrompt, cont: Option<&Vec<u32>>) -> (bool, Option<i64>) {
    let ids_clip = match ids {
        ReqPrompt::Text(pt) => pt.clip,
        ReqPrompt::Ids(_) => false,
    };
    let prompt_n = match cont {
        Some(v) => Some(v.len() as i64),
        None => match ids {
            ReqPrompt::Text(pt) => pt.n,
            ReqPrompt::Ids(v) => Some(v.len() as i64),
        },
    };
    (ids_clip, prompt_n)
}

/// Python's gprompt0 checkpoint (service.py:171–183): the token count the forced opening occupies, so
/// a grammar-backed forced call does not re-read the opening it already carries. A text prompt with a
/// `tail` settles its cap first (which also settles `max_new`); a plain id list measures the opening's
/// encoding. `None` for a text prompt without a tail (Python leaves `gprompt0` unset there).
pub(super) fn compute_gprompt0<T: CoreTokenizer>(
    ids: &mut ReqPrompt,
    max_new: &mut i64,
    opening_text: &str,
    tok: &T,
    max_context: i64,
) -> Option<i64> {
    match ids {
        ReqPrompt::Text(pt) if !pt.tail.is_empty() => {
            let tail_n = tok.encode(&pt.tail, true, &[], &[]).len() as i64;
            match pt.resolve(*max_new, max_context) {
                // A `ContextOverflow` here would raise out of Python's `run`; the staged port drops
                // the checkpoint instead (the gprompt marker is an optimisation, not a correctness key).
                Ok((resolved, new_max)) => {
                    *max_new = new_max;
                    Some(resolved.len() as i64 - tail_n)
                }
                Err(_) => None,
            }
        }
        ReqPrompt::Text(_) => None,
        ReqPrompt::Ids(v) => {
            let tail_n = tok.encode(opening_text, true, &[], &[]).len() as i64;
            Some(v.len() as i64 - tail_n)
        }
    }
}

/// Map an [`ServerFailure`] from `ensure_loaded` onto the `run` failure family: the engine-death
/// variants keep their names, everything else is an engine error carrying its message.
pub(super) fn server_to_solo(e: ServerFailure) -> SoloFailure {
    match e {
        ServerFailure::EngineDied(msg) => SoloFailure::Died(msg),
        ServerFailure::EngineSilent(msg) => SoloFailure::Silent(msg),
        other => SoloFailure::Request(RequestError::Engine(other.message().to_string())),
    }
}

/// The `done` line's `timings` as JSON (Python passes the engine's timings dict straight through);
/// the Rust [`Timings`] serialises under llama.cpp's own key names.
pub(crate) fn timings_value(t: &crate::service_core::Timings) -> Value {
    json!({
        "cache_n": t.cache_n,
        "prompt_n": t.prompt_n,
        "prompt_ms": t.prompt_ms,
        "prompt_per_token_ms": t.prompt_per_token_ms,
        "prompt_per_second": t.prompt_per_second,
        "predicted_n": t.predicted_n,
        "predicted_ms": t.predicted_ms,
        "predicted_per_token_ms": t.predicted_per_token_ms,
        "predicted_per_second": t.predicted_per_second,
        "read_ms": t.read_ms,
        "read_per_second": t.read_per_second,
        "decode_windows": t.decode_windows,
        "draft_n": t.draft_n,
        "draft_n_accepted": t.draft_n_accepted,
    })
}

