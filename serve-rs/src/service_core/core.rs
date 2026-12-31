#[allow(unused_imports)]
use super::*;

/// Python's `ServiceCore`: the service's state. See the section note above for the seams and what is
/// deferred to the router/service port.
pub struct ServiceCore<T: CoreTokenizer + ControlSource + DetokSource> {
    // identity + construction (Python's `__init__`)
    pub model: String,
    pub tok: T,
    pub dialect: Arc<dyn Dialect + Send + Sync>,
    pub sampling_defaults: Map<String, Value>,
    pub fit_max_tokens: bool,
    pub video_max_tokens: i64,
    pub grammar: bool,
    pub grammar_engine: bool,
    pub more_samplers: bool,
    pub gbnf_grammar: bool,
    // reasoning / budget configuration
    pub reasoning_budget_tokens: i64,
    pub reasoning_wrap_up_mode: String,
    pub answer_room: AnswerRoom,
    pub reasoning_effort: Option<String>,
    pub thinking_loop_tokens: i64,
    pub thinking_max_codeblocks: i64,
    pub force_call_on_reopen: bool,
    pub anthropic_think_unasked: bool,
    // totals + pricing
    pub totals: Map<String, Value>,
    pub totals_path: Option<PathBuf>,
    pub requests_done: i64,
    pub totals_since: f64,
    pub cost_input_per_million: f64,
    pub cost_output_per_million: f64,
    pub cost_cache_write_per_million: Option<f64>,
    pub cost_cache_hit_per_million: Option<f64>,
    pub totals_broken: bool,
    pub totals_warned: bool,
    // the lazily-cached model properties (Python's `_marks`/`_stop_ids`/`_literals`)
    pub(super) marks: Option<HashMap<u32, String>>,
    pub(super) stop_ids: Option<HashSet<u32>>,
    pub(super) literals: Option<Vec<(String, String)>>,
    // the engine, read live through the seam
    pub(crate) engine: Arc<dyn EngineFacts>,
    // Python's `status_lock`: the Monitor and the totals save take it.
    pub status_lock: Arc<Mutex<()>>,
    // the model's chat template + the effort-end switch (Python's ServicePrompt `template`/`effort_end`);
    // `with_template` sets them and the render methods require a template.
    pub template: Option<ChatTemplate>,
    pub effort_end: bool,
    /// The vision engine (Python's `self.vision`): it reads and encodes a request's images and videos.
    /// `None` when the server was started without image input (`--vision off`), so a request carrying
    /// media is refused before rendering. A service touches it under one lock, one request at a time
    /// (hence [`Vision`]'s forced `Send`).
    pub vision: Option<Arc<Mutex<Vision>>>,
    /// The image sources a request may name (Python's `self.image_sources`, default `ImageSources()`):
    /// the data: URLs, local directories and remote hosts the encoder's `read`/`read_video` accept. A
    /// request's own connection policy is not on this seam yet, so the service's default answers.
    pub image_sources: crate::image_source::ImageSources,
    /// The bytes of images read and waiting for their turn to encode, across every request (Python's
    /// `images_waiting`, under `images_lock`); bounded by `IMAGE_WAITING_BYTES`, over which a request
    /// is told the model is busy rather than queueing behind an unbounded pile of decoded images.
    pub(super) images_waiting: Arc<Mutex<usize>>,
    // the cached effort probe (Python's `_effort_probe`), keyed by the server's default effort.
    pub(super) effort_probe: Option<(Option<String>, (Vec<String>, Option<String>))>,
    // ─── the runtime request state (Python's `service_core.ServiceCore.__init__` runtime half) ───
    // The service's own status and rate window, and the books the request accounting (`service_finish`)
    // writes. The Monitor, the FIFO and the VRAM queue land with the router/service port; Python's
    // `self.accounting` indirection is deferred the same way (a service accounts for itself).
    /// The service's own status; in the serial case it IS the running request's status (Python's
    /// `st = self.status`), so it is shared by reference; in the parallel case it mirrors the newest
    /// running request.
    pub status: Arc<Mutex<RequestStatus>>,
    /// The service's own rate window (Python's `self.rate`, `deque(maxlen=RATE_SAMPLES)`); each
    /// parallel request keeps its own in its [`LiveEntry`]. The window trims on push where the token
    /// stream lands.
    pub rate: Arc<Mutex<VecDeque<(f64, i64)>>>,
    /// One combined live line per [`LIVE_EVERY_S`], whichever request is first (Python's
    /// `live_lock`): guards [`Self::live_at`].
    pub live_lock: Arc<Mutex<()>>,
    /// When the combined live line was last printed (Python's `live_at`; 0.0: never).
    pub live_at: f64,
    /// The running requests (Python's `live_reqs`, insertion-ordered): each keeps its own status and
    /// rate window; the newest is the last entry.
    pub live_reqs: Vec<LiveEntry>,
    /// `id(st) -> LiveRequest` outside the serialized status (Python's `slot_requests`), keyed by the
    /// status's address; the answer-now state of the request, when it registered one.
    pub slot_requests: Vec<(usize, Option<Arc<LiveRequest>>)>,
    /// Python's `self.fifo = threading.Lock()`: the single turn of a single-stream engine; the
    /// requests wait for it in turn (see [`crate::service_turn`]).
    pub fifo: Arc<Fifo>,
    /// Python's `self.vram_cv` + `self.vram_queued`: a condition guarding a queued VRAM resize;
    /// new requests wait while one is queued.
    pub vram_cv: Arc<VramQueue>,
    /// Python's `self.stopping = threading.Event()`: set at shutdown, nothing starts the engine
    /// again; a reply the engine's QUIT ends short of its cap is an error, not a length.
    pub stopping: Arc<AtomicBool>,
    /// Condvar paired with `stopping` so idle sleep/unload threads wake immediately on `stop()`.
    pub(crate) stop_cv: Arc<(Mutex<bool>, std::sync::Condvar)>,
    /// The requests waiting for the VRAM gate or the FIFO (Python's `waiting`), keyed by the wait
    /// key's identity.
    pub waiting: HashMap<usize, WaitingRow>,
    /// Per slot: the context held and the draft counts of its last request (Python's `slot_last`).
    pub slot_last: HashMap<usize, SlotLast>,
    /// The fastest whole request of this engine (Python's `best` + `_best_gen`).
    pub best: BestBook,
    /// The finished requests, newest last (Python's `history`, `maxlen=500`).
    pub history: VecDeque<HistoryRow>,
    /// Latency histograms & finish/draft totals for /metrics (Python's `prom`).
    pub prom: PromStats,
    /// The last request's timings and when they were taken (Python's `last_timings`).
    pub last_timings: Option<(Timings, i64)>,
    /// The last request start or finish (Python's `last_request_at`).
    pub last_request_at: Option<f64>,
    /// The pool's GPU index when this service shares a pool's GPU (Python's `pool_gpu`).
    /// Optional shared model-wide accounting across GPU pool replicas (`share_model_state`).
    /// `None` for single-replica models (zero extra locking).
    pub(crate) pool_accounting: Option<Arc<Mutex<SharedAccounting>>>,
    /// Optional shared history/totals lock order: always `status_lock -> pool_accounting`.
    pub pool_gpu: Option<i64>,
    /// The API path, model and arrival of the request being served (Python's `request_ctx`, a
    /// `threading.local`; here a per-request field the handler sets).
    pub request_ctx: RequestCtx,
    /// This request's image embeddings file path (Python's `self.embeddings`, a `threading.local`
    /// whose `.path` the handler sets and [`ServiceCore::run`] reads, passing it to the engine and
    /// unlinking it after). `None`: the request names no embeddings.
    pub embeddings: RefCell<Option<String>>,
    pub(crate) emb_guard: Option<Arc<crate::service_run::EmbeddingsGuard>>,
    // ─── the model lifecycle state (Python's `service_load.ServiceLoad.__init__`) ───
    /// Python's `external_sleep`: POST /sleep parked the model by hand; POST /wake before using it
    /// (`load`/`ensure_loaded` refuse while it is set).
    pub external_sleep: bool,
    /// Python's `sleep_refused_at`: when the engine's RAM check last refused to hold a sleeping
    /// engine's GPU state. A refusal is only reported while the caller is still the same one —
    /// Python compares this against `last_request_at or started_at` (`sleep_refused_at == (...)`);
    /// a request that started since the refusal clears it. `None`: never refused.
    pub sleep_refused_at: Option<f64>,
    /// Python's `idle_unload_s` (config): the seconds an idle model is unloaded after, 0 when the
    /// operator has not set one. The sleep refusal's hint reads it to point at the flag.
    pub idle_unload_s: f64,
    /// Python's `idle_sleep_s` (server.py:478's `svc.idle_sleep_s = a.idle_sleep or 0`): the
    /// seconds an idle model sleeps after, 0 when the operator has not set one.
    #[allow(dead_code)] // staged: service_load's start_idle_sleep task reads it; the task is not ported.
    pub idle_sleep_s: f64,
    /// The failed start-up's error, kept for the requests queued behind it (Python's `boot_error`):
    /// they get its `EngineStartError` instead of a second try.
    pub boot_error: Option<ServerFailure>,
    /// What the running load is (Python's `load_kind`): weights or a wake.
    pub load_kind: LoadKind,
    /// A load or a wake is running (Python's `loading`); `load_progress` reports it.
    pub loading: bool,
    /// Lock-free mirror of `(loading, load_kind)` so `ServiceUnit::loading()` / `load_progress()`
    /// never block on `core.lock()` while a load is running.
    pub(crate) load_state: Arc<(AtomicBool, AtomicU8)>,
    /// Serialises slow-path reloads/wakes in `ensure_loaded_shared` (including batch mode where
    /// concurrent requests hold no FIFO turn) without ever holding `core.lock()`.
    pub(crate) load_lock: Arc<Mutex<()>>,
    /// The start-up load is running (Python's `booting`): a failure is kept in `boot_error`.
    pub booting: bool,
    /// Called after a successful load (Python's `on_loaded`); the router sets it.
    pub on_loaded: Option<Arc<dyn Fn() + Send + Sync>>,
    /// Free VRAM the model needs before it loads (Python's `min_free_vram_mib`; 0: no check).
    pub min_free_vram_mib: i64,
    /// A command run before the load (Python's `before_load`, the shell-command form).
    pub before_load: Option<String>,
    /// Tries for a load other than the start-up's (Python's `start_tries`; None: the engine's own).
    pub start_tries: Option<i64>,
    /// The last POST /v1/vram reserve, reapplied after every load (Python's `vram_reserve`).
    pub vram_reserve: Option<i64>,
    /// The GPU this service's VRAM checks read (Python's `gpu_index`).
    pub gpu_index: i64,
}

/// Model-wide accounting shared across replicas of a GPU pool (`Service::share_model_state`).
pub(crate) struct SharedAccounting {
    pub(crate) totals: Map<String, Value>,
    pub(crate) totals_path: Option<PathBuf>,
    pub(crate) requests_done: i64,
    pub(crate) totals_since: f64,
    pub(crate) cost_input_per_million: f64,
    pub(crate) cost_output_per_million: f64,
    pub(crate) cost_cache_write_per_million: Option<f64>,
    pub(crate) cost_cache_hit_per_million: Option<f64>,
    pub(crate) totals_broken: bool,
    pub(crate) totals_warned: bool,
    pub(crate) history: VecDeque<HistoryRow>,
    pub(crate) last_timings: Option<(Timings, i64)>,
    pub(crate) best: BestBook,
}

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// Share request bookkeeping across replicas of one model (Python's `Service.share_model_state`,
    /// serve/service.py:40-49): shares `pool_gpu`, `status_lock`, and model-wide accounting
    /// (`totals`, `totals_path`, `requests_done`, `totals_since`, `cost_*`, `history`, `best`,
    /// `last_timings`). `boot_start` additionally shares the primary's `Arc<Monitor>`.
    pub fn share_model_state(&mut self, primary: &mut ServiceCore<T>) {
        self.pool_gpu = Some(self.gpu_index);
        primary.pool_gpu = Some(primary.gpu_index);
        self.status_lock = Arc::clone(&primary.status_lock);
        let shared = match &primary.pool_accounting {
            Some(acc) => Arc::clone(acc),
            None => {
                let acc = Arc::new(Mutex::new(SharedAccounting {
                    totals: primary.totals.clone(),
                    totals_path: primary.totals_path.clone(),
                    requests_done: primary.requests_done,
                    totals_since: primary.totals_since,
                    cost_input_per_million: primary.cost_input_per_million,
                    cost_output_per_million: primary.cost_output_per_million,
                    cost_cache_write_per_million: primary.cost_cache_write_per_million,
                    cost_cache_hit_per_million: primary.cost_cache_hit_per_million,
                    totals_broken: primary.totals_broken,
                    totals_warned: primary.totals_warned,
                    history: primary.history.clone(),
                    last_timings: primary.last_timings.clone(),
                    best: primary.best.clone(),
                }));
                primary.pool_accounting = Some(Arc::clone(&acc));
                acc
            }
        };
        self.pool_accounting = Some(shared);
    }

    /// Python's `ServiceCore.__init__` with its default arguments. The `template`/`vision` arguments and
    /// the runtime state are deferred (see the section note); `grammar` takes `GRAMMAR_DEFAULT` (true) and
    /// `video_max_tokens` `VIDEO_MAX_TOKENS` (8192).
    pub fn new(
        engine: Arc<dyn EngineFacts>,
        tok: T,
        dialect: Box<dyn Dialect + Send + Sync>,
        model: &str,
        sampling_defaults: Option<Map<String, Value>>,
    ) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        // Python's `self._best_gen = getattr(self.engine, "gen", 0)`: the engine process the best
        // figures came from.
        let best_gen = engine.gen().unwrap_or(0);
        let mut totals = Map::new();
        totals.insert("prompt".into(), serde_json::json!(0));
        totals.insert("reused".into(), serde_json::json!(0));
        totals.insert("written".into(), serde_json::json!(0));
        totals.insert("prompt_ms".into(), serde_json::json!(0.0));
        totals.insert("decode_ms".into(), serde_json::json!(0.0));
        Self {
            model: model.to_string(),
            tok,
            dialect: Arc::from(dialect),
            sampling_defaults: sampling_defaults.unwrap_or_default(),
            fit_max_tokens: false,
            video_max_tokens: 8192,
            grammar: true,
            grammar_engine: true,
            more_samplers: false,
            gbnf_grammar: false,
            reasoning_budget_tokens: 0,
            reasoning_wrap_up_mode: "model".to_string(),
            answer_room: AnswerRoom::Auto,
            reasoning_effort: None,
            thinking_loop_tokens: 256,
            thinking_max_codeblocks: 0,
            force_call_on_reopen: false,
            anthropic_think_unasked: true,
            totals,
            totals_path: None,
            requests_done: 0,
            totals_since: now,
            cost_input_per_million: 0.0,
            cost_output_per_million: 0.0,
            cost_cache_write_per_million: None,
            cost_cache_hit_per_million: None,
            totals_broken: false,
            totals_warned: false,
            marks: None,
            stop_ids: None,
            literals: None,
            engine,
            status_lock: Arc::new(Mutex::new(())),
            template: None,
            effort_end: false,
            vision: None,
            image_sources: crate::image_source::ImageSources::default(),
            images_waiting: Arc::new(Mutex::new(0)),
            effort_probe: None,
            status: Arc::new(Mutex::new(RequestStatus::default())),
            rate: Arc::new(Mutex::new(VecDeque::new())),
            live_reqs: Vec::new(),
            slot_requests: Vec::new(),
            fifo: Fifo::new(),
            vram_cv: VramQueue::new(),
            stopping: Arc::new(AtomicBool::new(false)),
            stop_cv: Arc::new((Mutex::new(false), std::sync::Condvar::new())),
            waiting: HashMap::new(),
            slot_last: HashMap::new(),
            best: BestBook::new(best_gen),
            history: VecDeque::new(),
            prom: PromStats::new(),
            last_timings: None,
            last_request_at: None,
            pool_accounting: None,
            pool_gpu: None,
            request_ctx: RequestCtx::default(),
            embeddings: RefCell::new(None),
            emb_guard: None,
            external_sleep: false,
            sleep_refused_at: None,
            idle_unload_s: 0.0,
            idle_sleep_s: 0.0,
            boot_error: None,
            load_kind: LoadKind::default(),
            loading: false,
            load_state: Arc::new((AtomicBool::new(false), AtomicU8::new(0))),
            load_lock: Arc::new(Mutex::new(())),
            booting: false,
            on_loaded: None,
            min_free_vram_mib: 0,
            before_load: None,
            start_tries: None,
            vram_reserve: None,
            gpu_index: 0,
            live_lock: Arc::new(Mutex::new(())),
            live_at: 0.0,
        }
    }

    /// Python's `loaded()`: `not hasattr(engine, "alive") or engine.alive()`.
    pub fn loaded(&self) -> bool {
        self.engine.alive().unwrap_or(true)
    }

    /// Python's `served_names()`: the name `/v1/models` lists, and the engine's model file's own name.
    pub fn served_names(&self) -> Vec<String> {
        let mut names = vec![self.model.clone()];
        if let Some(path) = self.engine.model_path() {
            if !path.is_empty() {
                let normalized = path.replace('\\', "/");
                let base = normalized.rsplit('/').next().unwrap_or("");
                names.push(base.to_string());
            }
        }
        names
    }

    /// Python's `model_entry()`: this model's row in /v1/models — the OpenAI model object, plus
    /// the context as `context_length` beside `meta.n_ctx` and the dialect's effort tiers as
    /// `reasoning`.
    ///
    /// Deviations, all from facts the Rust core does not carry yet: the `n_ctx` fallback chain
    /// stops at `known_ctx` (Python also reads `configured_ctx`); `vision`/`video_on()` are not
    /// wired, so the input modalities read `["text"]`; `kv_formats` and `card` (the engine's
    /// `--kv` list and the console's model-menu facts) are not set, so Python's `kv` and `basalt`
    /// keys are absent exactly as they are when those fields are falsy. `created` reads
    /// `totals_since`, the core's start figure — the same field `ServiceUnit::started_at` states
    /// (Python keeps a separate `started_at`, set to the same value).
    pub fn model_entry(&mut self) -> Value {
        let value = if self.loading {
            "loading"
        } else if self.loaded() {
            "loaded"
        } else {
            "unloaded"
        };
        // Python's `or` chain: the first non-zero figure wins.
        let stated = self.engine.max_context();
        let n_ctx = if stated > 0 { stated } else { self.engine.known_ctx() };
        let mut row = json!({
            "id": self.model,
            "object": "model",
            "created": self.totals_since as i64,
            "owned_by": "basalt",
            "source": "preset",
            "status": { "value": value },
            "asleep": self.engine.asleep(),
            "meta": { "n_ctx": n_ctx },
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
            "reasoning": self.reasoning_entry(),
        });
        if n_ctx > 0 {
            // The top-level field OpenAI-shaped clients read; an unknown context is left out.
            row["context_length"] = json!(n_ctx);
        }
        row
    }

    /// Python's `_think_close_tag()`: the dialect's reasoning close, stripped, or `</think>`.
    pub(super) fn think_close_tag(&self) -> String {
        let tag = self.dialect.reasoning_close().trim();
        if tag.is_empty() {
            "</think>".to_string()
        } else {
            tag.to_string()
        }
    }

    /// Python's `think_close_id()`: the token id that closes a thinking block. `Err` when the tag encodes
    /// to nothing (Python's `ValueError`).
    pub fn think_close_id(&self) -> Result<u32, String> {
        let tag = self.think_close_tag();
        let ids = self.tok.encode(&tag, true, &[], &[]);
        if ids.is_empty() {
            return Err(format!("thinking_temperature: {tag} does not encode to any token"));
        }
        Ok(*ids.last().unwrap())
    }

    /// Python's `think_close_seq()`: the closing tag spelled as ordinary tokens.
    pub fn think_close_seq(&self) -> Vec<u32> {
        self.tok.encode(&self.think_close_tag(), false, &[], &[])
    }

    /// Python's `marks`: control token id -> the mark the Detokenizer writes for it. Cached on success;
    /// a marked control the tokenizer does not hold as one special token is an `Err` (Python's
    /// `ValueError`), recomputed on the next call as Python's is.
    pub fn marks(&mut self) -> Result<HashMap<u32, String>, String> {
        if let Some(marks) = &self.marks {
            return Ok(marks.clone());
        }
        let mut marks = HashMap::new();
        for tag in self.dialect.marked_controls() {
            let special = self.tok.encode(tag, true, &[], &[]);
            let plain = self.tok.encode(tag, false, &[], &[]);
            if special.len() != 1 || special == plain {
                return Err(format!(
                    "the tokenizer has no control token {tag}, which this model's replies are read by"
                ));
            }
            marks.insert(special[0], self.dialect.control_mark(tag));
        }
        self.marks = Some(marks.clone());
        Ok(marks)
    }

    /// Python's `stop_ids`: the token ids that end a reply.
    pub fn stop_ids(&mut self) -> HashSet<u32> {
        if let Some(ids) = &self.stop_ids {
            return ids.clone();
        }
        let mut set = HashSet::new();
        for text in self.dialect.stop_texts() {
            for token in self.tok.encode(text, true, &[], &[]) {
                set.insert(token);
            }
        }
        self.stop_ids = Some(set.clone());
        set
    }

    /// Python's `literals`: control texts that stay text inside a message.
    pub fn literals(&mut self) -> Vec<(String, String)> {
        if let Some(literals) = &self.literals {
            return literals.clone();
        }
        let controls = control_literals(&self.tok);
        let tags = self.dialect.literal_tags(&controls);
        self.literals = Some(tags.clone());
        tags
    }

    /// Python's `as_written`: `text` as the reply parser reads the model's tokens of it (control tokens
    /// as their marks). Text unchanged when there are no marks. `Err` when `marks` is (Python's raises).
    pub fn as_written(&mut self, text: &str) -> Result<String, String> {
        let marks = self.marks()?;
        if marks.is_empty() {
            return Ok(text.to_string());
        }
        let mut detok = Detokenizer::new(self.tok.clone(), marks);
        let mut out = String::new();
        for token in self.tok.encode(text, true, &[], &[]) {
            out.push_str(&detok.push(token));
        }
        Ok(out)
    }

    /// Python's `reasoning_budget(req, use_default=...)`: the request's thinking budget, the server's
    /// `reasoning_budget_tokens` as the default. Delegates to the pure [`reasoning_budget`].
    pub fn reasoning_budget(&self, req: &Value, use_default: bool) -> Result<Option<i64>, String> {
        reasoning_budget(req, self.reasoning_budget_tokens, use_default)
    }

    /// Python's `with_defaults(sampling)`. Delegates to the pure [`with_defaults`].
    pub fn with_defaults(&self, sampling: Option<&Value>) -> Value {
        with_defaults(sampling, &self.sampling_defaults)
    }

    /// Python's `answer_reserve(max_new)`. Delegates to the pure [`answer_reserve`].
    pub fn answer_reserve(&self, max_new: i64) -> i64 {
        answer_reserve(&self.answer_room, max_new)
    }

    /// Python's `wrap_up_text()`.
    pub fn wrap_up_text(&self) -> String {
        if self.reasoning_wrap_up_mode == "bare" {
            String::new()
        } else {
            self.dialect.reasoning_wrap_up().to_string()
        }
    }

    /// Python's `wrap_up_cost()`: the tokens of the wrap-up the server writes when thinking hits its budget.
    pub fn wrap_up_cost(&self) -> i64 {
        let wrap_up = self.wrap_up_text();
        if wrap_up.is_empty() {
            return 0;
        }
        let lead = self.dialect.answer_lead_for(None);
        self.tok.encode(&(wrap_up + &lead), true, &[], &[]).len() as i64
    }

    /// Python's `wrap_up_fits(max_new)`.
    pub fn wrap_up_fits(&self, max_new: i64) -> bool {
        max_new - self.answer_reserve(max_new) - self.wrap_up_cost() >= 1
    }

    /// Python's `answer_budget(req, max_new, budget)`. Delegates to the pure [`answer_budget`].
    pub fn answer_budget(
        &self,
        req: &Value,
        max_new: i64,
        budget: Option<i64>,
    ) -> Result<Option<i64>, String> {
        let reserve = self.answer_reserve(max_new);
        answer_budget(
            req,
            max_new,
            budget,
            reserve,
            self.wrap_up_fits(max_new),
            self.wrap_up_cost(),
            &self.answer_room.label(),
        )
    }
}
