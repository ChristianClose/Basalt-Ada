#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The raw path's stream items (Python's `("piece", str)` / `("ping", None)` / `("done", {...})`).
// ---------------------------------------------------------------------------

/// One item the raw path yields — Python's `("piece", str)` / `("ping", None)` / `("done", {...})`.
#[derive(Debug, Clone)]
pub enum RawItem {
    /// A decoded piece of the reply (Python's `("piece", str)`).
    Piece(String),
    /// A keep-alive (Python's `("ping", None)`).
    Ping,
    /// The final report (Python's `("done", {...})`).
    Done(RawDone),
}

/// The raw path's done line — Python's `done` dict.
#[derive(Debug, Clone)]
pub struct RawDone {
    /// How the reply ended: `"length"`, `"stop"`, `"cancel"`, `"error"`, or `"disconnect"`.
    pub finish: String,
    /// The tokens generated.
    pub completion_tokens: i64,
    /// The cached prefix of the prompt the engine reused (Python's `(timings or {}).get("cache_n", 0)`).
    pub reused: i64,
    /// The request's timings as JSON, once the engine reported them.
    pub timings: Option<Value>,
    /// The prompt's token count.
    pub prompt_tokens: i64,
    /// The stop string that ended the reply, when one did.
    pub stop_sequence: Option<String>,
}

/// `run_raw`'s request bundle — Python's `run_raw` signature arguments.
pub struct RawRequest<'a> {
    /// The prompt: token ids or text (Python's `text` / `ids`).
    pub ids: ReqPrompt<'a>,
    /// The answer cap (Python's `max_new`).
    pub max_new: i64,
    /// The sampling overrides (Python's `sampling`); `None` sends none.
    pub sampling: Option<&'a Value>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The live-request handle the run updates (Python's `live`).
    pub live: Option<Arc<LiveRequest>>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// The raw generate routes' request bundle — what the HTTP handler hands the model's service to run a
/// raw completion. Python's `RawRoutes._completions` / `_kobold_generate` build their `PromptText`,
/// answer cap, `sampling`, `cancel`, `session` and `pin_session`, then call `Service.run_raw`. Here the
/// service computes the answer cap and the clip flag from its own context facts — the Python handler
/// reads the same facts off `svc.engine.max_context` / `svc.fit_max_tokens` — and builds the raw
/// prompt's `PromptText`, so the handler never touches a tokenizer.
pub struct RawRunArgs {
    /// The raw prompt the model continues (Python's `prompt`).
    pub prompt: String,
    /// The text that follows the completion (Python's `suffix`): the model reads it after the prompt,
    /// and the reply holds the completion alone. (`echo` — whether the reply also carries the prompt —
    /// is the handler's response business, not the run's.)
    pub suffix: String,
    /// The request's answer cap as asked (Python's `_checked_max_tokens` result); `<= 0` is unset and
    /// the service fills the rest of the context.
    pub max_tokens: i64,
    /// The sampling overrides the handler built, grammar and logit bias included (Python's
    /// `sampling`). The run sends none when it is null, so the handler supplies the map it built.
    pub sampling: Value,
    /// The session key (Python's `session`).
    pub session: Option<String>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: Arc<WakeEvent>,
    /// The live-request handle the handler registered (Python's `live=self.live`): the run updates
    /// its state and answer-now signal through it. A run without one still runs; it updates no live
    /// entry.
    pub live: Option<Arc<LiveRequest>>,
}

// ---------------------------------------------------------------------------
// The per-piece status note (Python's `_note_text`).
// ---------------------------------------------------------------------------

/// The raw path's per-piece status note — Python's `_note_text`: `run()` notes parsed events, there
/// are none here, so the note is the raw status bookkeeping. `rate` is the token-rate window; it
/// evicts the oldest sample where Python's `deque(maxlen=RATE_SAMPLES)` would.
pub(super) fn note_text(
    n: i64,
    piece: &str,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    par: bool,
) {
    let now = crate::service_core::now();
    {
        let mut s = st.lock().unwrap();
        s.generated = n;
        s.phase = "answering".to_string();
        // `tail = (tail + piece)[-40:]` — the last forty characters written.
        let mut combined = std::mem::take(&mut s.tail);
        combined.push_str(piece);
        let take: String = combined.chars().rev().take(40).collect();
        s.tail = take.chars().rev().collect();
        if s.first_token.is_none() {
            s.first_token = Some(now);
        }
    }
    if par {
        let mut r = rate.lock().unwrap();
        if r.len() >= RATE_SAMPLES {
            r.pop_front();
        }
        r.push_back((now, n));
    }
}

// ---------------------------------------------------------------------------
// The token step (the body of the Python `for t in gen:` loop).
// ---------------------------------------------------------------------------

/// The raw path's per-pass mutable state. Mirrors `run`'s [`PassLoop`](crate::service_run), minus
/// the parser/hold/thinking channels the raw path has none of. The owned fields are per-pass
/// snapshots or counters; the `&mut` fields borrow the request's `n`, `detok`, `stops`, `finish`.
pub(super) struct RawPassLoop<'a, T: DetokSource> {
    /// The tokens generated (Python's `n`).
    pub(super) n: &'a mut i64,
    /// The prompt's length snapshot for the in-loop reused clamp (Python's `len(ids)`).
    pub(super) len_ids: i64,
    /// When the last piece or ping went out, for the keep-alive beat (Python's `last_out`).
    pub(super) last_out: f64,
    /// The generation `engine.last` had before the request (Python's `engine_last0`).
    pub(super) engine_last0_gen: u64,
    /// The generated tokens' count (Python's `len(seg)`).
    pub(super) seg_len: i64,
    /// The pass drained without a break (Python's `drained`).
    pub(super) drained: bool,
    /// The consumer left mid-stream (Python's `GeneratorExit`).
    pub(super) disconnected: bool,
    /// The loop broke on a stop token or a stop string (Python's `break`).
    pub(super) broke: bool,
    /// The incremental decoder (Python's `detok`).
    pub(super) detok: &'a mut Detokenizer<T>,
    /// The stop-string matcher, when the request named stop strings (Python's `stops`).
    pub(super) stops: &'a mut Option<StopMatcher>,
    /// How the reply ends (Python's `finish`).
    pub(super) finish: &'a mut String,
}

/// One generated token's worth of the raw path — Python's `for t in gen:` body. Returns
/// [`SoloFlow::Stop`] to break the engine's stream (an end token, a stop string, or the consumer
/// leaving); [`SoloFlow::Continue`] otherwise.
pub(super) fn raw_token_step<T>(
    engine: &Arc<dyn EngineFacts>,
    st: &Arc<Mutex<RequestStatus>>,
    rate: &Arc<Mutex<VecDeque<(f64, i64)>>>,
    live: Option<&Arc<LiveRequest>>,
    stop_ids: &HashSet<u32>,
    par: bool,
    pl: &mut RawPassLoop<'_, T>,
    emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    pick: PickToken,
) -> SoloFlow
where
    T: DetokSource,
{
    let t = pick.id as u32;
    // The engine's end token is not part of the reply (service_raw.py:142-144).
    if stop_ids.contains(&t) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }
    *pl.n += 1;
    if let Some(l) = live {
        if *pl.n == 1 {
            l.set_state(LiveState::Answering);
        }
    }
    pl.seg_len += 1;
    let mut piece = pl.detok.push(t);
    if let Some(stops) = pl.stops.as_mut() {
        piece = stops.push(&piece);
    }
    if !piece.is_empty() {
        note_text(*pl.n, &piece, st, rate, par);
        if emit(RawItem::Piece(piece)) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
        pl.last_out = crate::engine_control::monotonic_secs();
    } else if crate::engine_control::monotonic_secs() - pl.last_out >= KEEPALIVE_S {
        pl.last_out = crate::engine_control::monotonic_secs();
        if emit(RawItem::Ping) == ServiceFlow::Stop {
            pl.disconnected = true;
            return SoloFlow::Stop;
        }
    }
    // The prefix reuse, once the engine reports it (service_raw.py:161-166).
    if st.lock().unwrap().reused.is_none() {
        if let Some(run_last) = engine.last() {
            if run_last.last_gen != pl.engine_last0_gen {
                if let Some(reused) = run_last.last.reused {
                    st.lock().unwrap().reused = Some(reused.min(pl.len_ids));
                }
            }
        }
    }
    // A stop string ended the reply; the engine is STOPped when the pass closes (service_raw.py:167-169).
    if pl.stops.as_ref().is_some_and(|s| s.hit().is_some()) {
        *pl.finish = "stop".to_string();
        pl.broke = true;
        return SoloFlow::Stop;
    }
    SoloFlow::Continue
}
