#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// run_raw
// ---------------------------------------------------------------------------

/// The owned per-request state of a raw run, split out of [`ServiceCore::run_raw`] so its caller
/// can run the two blocking phases — the turn wait and the engine generation — without holding
/// the service's core mutex (hang suspect 2). The phases that write the core's plain fields
/// ([`ServiceCore::run_raw_begin`], [`ServiceCore::run_raw_admit`], [`ServiceCore::run_raw_settle`])
/// run under the caller's lock; the phases that run on this state alone — [`RawRun::wait_turn_shared`]
/// and [`RawRun::generate`] — hold no lock, so a status reader never queues behind a running
/// generation and a second request's turn wait can poll the FIFO while a first request generates.
/// The field-for-field correspondence with the monolithic `run_raw`'s locals is kept throughout.
pub struct RawRun<'a, T: DetokSource> {
    /// The prompt: token ids or text (Python's `ids`); the engine settles a text prompt's `n`
    /// through the pass's borrow.
    pub(super) ids: ReqPrompt<'a>,
    /// The answer cap (Python's `max_new`).
    pub(super) max_new: i64,
    /// The sampling with the server's defaults filled (Python's `sampling`).
    pub(super) sampling: Value,
    /// The request's cancel event (Python's `cancel`).
    pub(super) cancel: Arc<WakeEvent>,
    /// The session key (Python's `session`).
    pub(super) session: Option<String>,
    /// The live-request handle the run updates (Python's `live`).
    pub(super) live: Option<Arc<LiveRequest>>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub(super) pin_session: bool,
    /// True for a batch engine, whose slots run requests concurrently and have no FIFO.
    pub(super) par: bool,
    /// The engine, cloned out so the generation runs without the core's lock.
    pub(super) engine: Arc<dyn EngineFacts>,
    /// This request's status: its own for a batch engine, the service's own otherwise.
    pub(super) st: Arc<Mutex<RequestStatus>>,
    /// This request's rate window, as `st`.
    pub(super) rate: Arc<Mutex<VecDeque<(f64, i64)>>>,
    /// The single turn, cloned out so the turn wait runs without the core's lock.
    pub(super) fifo: Arc<Fifo>,
    /// The VRAM gate, cloned out as `fifo`.
    pub(super) vram_cv: Arc<VramQueue>,
    /// The shutdown event, cloned out as `fifo` and `vram_cv`.
    pub(super) stopping: Arc<AtomicBool>,
    /// This request's wait key (Python's `wait_key`).
    pub(super) wait_key: WaitKey,
    /// The prompt's length snapshot taken before the pass (Python's `len(ids)`).
    pub(super) len_ids: i64,
    /// The API path serving this request (Python's `path`).
    pub(super) path: String,
    /// When the request arrived (Python's `arrived`).
    pub(super) arrived: f64,
    /// This request's embeddings file path (Python's `emb`).
    pub(super) emb: Option<String>,
    /// The engine's generation before the request (Python's `engine_last0_gen`).
    pub(super) engine_last0_gen: u64,
    /// The stop-id set, captured once (Python reads `self.stop_ids` per token).
    pub(super) stop_ids: HashSet<u32>,
    /// The request's timing stamps (Python's `stamps`); the engine sets `admitted`.
    pub(super) stamps: HashMap<String, f64>,
    /// The KV refusal the settle reports (Python's `kv_refused`).
    pub(super) kv_refused: Option<&'static str>,
    /// The settled timings (Python's `timings`).
    pub(super) timings: Option<Timings>,
    /// The prefix reuse the engine had before the request (Python's `reused0`).
    pub(super) reused0: Option<i64>,
    /// The prompt-read milliseconds the engine had before the request (Python's `prompt_ms0`).
    pub(super) prompt_ms0: Option<f64>,
    /// The body's error, when one is set (Python's `body_err`).
    pub(super) body_err: Option<SoloFailure>,
    /// The engine's last state before the request (Python's `before`).
    pub(super) before: Option<RunState>,
    /// The engine's last state at the pass's start (Python's `pass_last0`).
    pub(super) pass_last0: Option<RunState>,
    /// This pass's answer cap (Python's `cap`).
    pub(super) cap: i64,
    /// The engine's turn, once [`RawRun::wait_turn_shared`] has acquired it; dropping it gives
    /// the turn back (Python's `with turn:`).
    pub(super) turn: Option<FifoGuard>,
    /// The incremental decoder (Python's `detok`).
    pub(super) detok: Detokenizer<T>,
    /// The tokens generated (Python's `n`).
    pub(super) n: i64,
    /// How the reply ends (Python's `finish`).
    pub(super) finish: String,
    /// The stop-string matcher, when the request named stop strings (Python's `stops`).
    pub(super) stops: Option<StopMatcher>,
}

/// What [`RawRun::generate`] hands [`ServiceCore::run_raw_settle`]: the engine's result and the
/// pass loop's read-back state.
pub struct RawGenOutcome {
    /// The engine's result.
    pub result: Result<(), SoloFailure>,
    /// The pass drained without a break (Python's `drained`).
    pub drained: bool,
    /// The consumer left mid-stream (Python's `GeneratorExit`).
    pub disconnected: bool,
    /// The loop broke on a stop token or a stop string (Python's `break`).
    pub broke: bool,
    /// The generated tokens' count (Python's `len(seg)`).
    pub seg_len: i64,
}

/// What [`ServiceCore::run_raw_settle`] hands its caller for the wind-down. The turn is dropped
/// and the embeddings file unlinked there; the caller ends the request (`disconnected` → `Ok`,
/// `body_err` → `Err`) or runs [`RawRun::emit_tail`].
pub struct RawSettleOutcome {
    /// The body's error, when there is one.
    pub body_err: Option<SoloFailure>,
    /// The consumer left mid-stream (Python's `GeneratorExit`).
    pub disconnected: bool,
}

impl<T: DetokSource> RawRun<'_, T> {
    /// The turn wait — the VRAM gate then the FIFO (service_raw.py:53-91) — without the core's
    /// lock (hang suspect 2's fix). The wait polls the FIFO on this request's cloned state; the
    /// `unqueue` of the Cancelled/Closed exit paths is the caller's closure, which re-locks the
    /// core briefly for it. A running generation and a status reader both proceed while this
    /// waits, and a second request's wait can poll the FIFO while a first request generates —
    /// the two-request deadlock the naive release-around-the-generation would create.
    pub fn wait_turn_shared(&mut self, unqueue: &mut dyn FnMut(usize)) -> TurnWait {
        let cancel_check = {
            let cancel = Arc::clone(&self.cancel);
            move || cancel.is_set()
        };
        let mut keepalive = || true;
        wait_turn_on(
            &self.vram_cv,
            &self.fifo,
            &*self.engine,
            self.wait_key.key(),
            &cancel_check,
            &mut keepalive,
            Duration::from_secs_f64(QUEUE_BEAT_S),
            unqueue,
        )
    }

    /// Adopt the engine's turn once [`Self::wait_turn_shared`] has acquired it.
    pub fn adopt_turn(&mut self, guard: Option<FifoGuard>) {
        self.turn = guard;
    }

    /// The minimal cancel-done the cancelled-while-queued path emits (service_raw.py:60-66):
    /// no settle, no tokens.
    pub fn cancelled_done(&self) -> RawDone {
        RawDone {
            finish: "cancel".to_string(),
            completion_tokens: 0,
            reused: 0,
            timings: None,
            prompt_tokens: self.len_ids,
            stop_sequence: None,
        }
    }

    /// The outer `finally` (service_raw.py:251-253): unlink the embeddings file on every exit path.
    pub fn unlink_emb(&self) {
        if let Some(emb_path) = &self.emb {
            let _ = std::fs::remove_file(emb_path);
        }
    }

    /// The engine generation, without the core's lock (hang suspect 2's fix). Everything it
    /// touches is this request's own state — the cloned engine arc, the pass's borrows of this
    /// state and the caller's `emit` — so a status reader can run while a generation blocks, and
    /// a second request's turn wait can poll the FIFO meanwhile.
    pub fn generate(&mut self, emit: &mut dyn FnMut(RawItem) -> ServiceFlow) -> RawGenOutcome {
        // Sync `max_new` from the text prompt (service_raw.py:120-121); the in-loop re-sync is
        // deferred (the pass holds the PromptText).
        if let Some(pt) = self.ids.as_text() {
            if pt.max_new.unwrap_or(0) != 0 {
                self.max_new = pt.max_new.unwrap();
            }
        }
        let cap = self.max_new - self.n;
        self.cap = cap;
        // The engine's last state at the pass's start (service_raw.py:115's `before` was read at
        // the admission; nothing between the two touches the engine).
        let engine = Arc::clone(&self.engine);
        self.pass_last0 = engine.last();
        // The per-token step's shared state, cloned out so the emit closure borrows locals only.
        let st = Arc::clone(&self.st);
        let rate = Arc::clone(&self.rate);
        let stop_ids = self.stop_ids.clone();
        let live = self.live.clone();
        let par = self.par;

        // Build the pass prompt (borrowing `ids`) + the EnginePass.
        let pass_prompt: PassPrompt = match &mut self.ids {
            ReqPrompt::Text(pt) => PassPrompt::Text(pt),
            ReqPrompt::Ids(v) => PassPrompt::Ids(v),
        };
        let sampling_map = self.sampling.as_object();
        let mut pass = EnginePass {
            prompt: pass_prompt,
            cap,
            sampling: sampling_map,
            cancel: &self.cancel,
            stop_soon: None,
            embeddings: self.emb.as_deref(),
            session: self.session.as_deref(),
            stamps: Some(&mut self.stamps),
            pin_session: self.pin_session,
        };

        let mut pl = RawPassLoop {
            n: &mut self.n,
            len_ids: self.len_ids,
            last_out: crate::engine_control::monotonic_secs(),
            engine_last0_gen: self.engine_last0_gen,
            seg_len: 0,
            drained: false,
            disconnected: false,
            broke: false,
            detok: &mut self.detok,
            stops: &mut self.stops,
            finish: &mut self.finish,
        };

        let gen_result = engine.generate(&mut pass, &mut |yield_: SoloYield| -> SoloFlow {
            match yield_ {
                SoloYield::Heartbeat => {
                    // `yield "ping", None` (service_raw.py:139-141); the in-loop `ids.n` settle is
                    // deferred to after the pass.
                    pl.last_out = crate::engine_control::monotonic_secs();
                    if emit(RawItem::Ping) == ServiceFlow::Stop {
                        pl.disconnected = true;
                        return SoloFlow::Stop;
                    }
                    SoloFlow::Continue
                }
                SoloYield::Token(tok) => raw_token_step(
                    &engine,
                    &st,
                    &rate,
                    live.as_ref(),
                    &stop_ids,
                    par,
                    &mut pl,
                    emit,
                    tok,
                ),
            }
        });

        // The pass is done with the prompt; release the borrow so the post-pass logic can read `ids`.
        let _ = pass;

        // Read back the pass's state before releasing the borrows of `n`/`detok`/`stops`/`finish`.
        let outcome = RawGenOutcome {
            result: gen_result,
            drained: pl.drained,
            disconnected: pl.disconnected,
            broke: pl.broke,
            seg_len: pl.seg_len,
        };
        let _ = pl;
        outcome
    }

    /// The tail (service_raw.py:254-260): the held stop-tail flush and the done line. Lock-free —
    /// this request's own state and the caller's `emit`.
    pub fn emit_tail(&mut self, emit: &mut dyn FnMut(RawItem) -> ServiceFlow) {
        if let Some(s) = self.stops.as_ref() {
            if s.hit().is_none() && !s.held().is_empty() {
                // The held tail was not a stop string.
                let flushed = {
                    let s = self.stops.as_mut().unwrap();
                    s.flush()
                };
                if emit(RawItem::Piece(flushed)) == ServiceFlow::Stop {
                    return;
                }
            }
        }
        let reused = self.timings.as_ref().map(|t| t.cache_n).unwrap_or(0);
        let prompt_tokens = self.ids.len();
        let stop_sequence = self
            .stops
            .as_ref()
            .and_then(|s| s.hit().map(|h| h.to_string()));
        let done = RawDone {
            finish: std::mem::take(&mut self.finish),
            completion_tokens: self.n,
            reused,
            timings: self.timings.as_ref().map(timings_value),
            prompt_tokens,
            stop_sequence,
        };
        let _ = emit(RawItem::Done(done));
    }

    /// Give the engine's turn back (Python's `with turn:` closing): the FIFO is released on the
    /// guard's drop. Called at the end of the settle, after the settle has mirrored into the
    /// shared status, so the next request's registration lands after this one's.
    pub(super) fn drop_turn(&mut self) {
        self.turn = None;
    }
}
