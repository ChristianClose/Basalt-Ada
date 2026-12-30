#[allow(unused_imports)]
use super::*;

/// The tokenizer ServiceCore's model properties use: Python's `tok.encode(text, parse_special=..., plain=...,
/// cuts=...)`. Python duck-types it; [`ByteTokenizer`] and the real `Tokenizer` stand in for it. `plain` lists
/// (start, end) CHARACTER spans kept as ordinary text and `cuts` are CHARACTER offsets where pre-tokenizing
/// starts afresh; empty spans are the plain `tok.encode(text, parse_special=...)` call.
pub trait CoreTokenizer: Clone + Send + Sync {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32>;
}

/// The object-safe encode view of [`CoreTokenizer`]: the same `encode` without the `Clone` supertrait,
/// which is what keeps `CoreTokenizer` out of a vtable. A `dyn Dialect` method that needs the service's
/// tokenizer — [`Dialect::image_ids`](crate::dialect::Dialect::image_ids) — takes this instead, so a
/// `ServiceCore` whose tokenizer is generic can hand it `&self.tok`; every `CoreTokenizer` is an
/// `EncodeView`, forwarded by the blanket impl below.
pub trait EncodeView {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32>;
}

impl<T: CoreTokenizer + ?Sized> EncodeView for T {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], cuts: &[usize]) -> Vec<u32> {
        CoreTokenizer::encode(self, text, parse_special, plain, cuts)
    }
}

impl CoreTokenizer for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(usize, usize)], _cuts: &[usize]) -> Vec<u32> {
        // Python's `ByteTokenizer.encode` takes `cuts`, but they change nothing for a byte tokenizer.
        self.encode(text, parse_special, plain)
    }
}

/// The raw path's encode view of the byte stand-in: a raw prompt's `PromptText` holds a boxed
/// [`PromptTokenizer`](crate::prompt::PromptTokenizer), and the service builds that `PromptText` from
/// its own tokenizer, so the byte tokenizer implements the prompt seam as well. The `plain`/`cuts`
/// character spans narrow from the `i64` the prompt seam reads to the `usize` the byte encode takes;
/// `cuts` change nothing for a byte tokenizer, as above.
impl crate::prompt::PromptTokenizer for ByteTokenizer {
    fn encode(&self, text: &str, parse_special: bool, plain: &[(i64, i64)], _cuts: &[i64]) -> Vec<u32> {
        let plain: Vec<(usize, usize)> = plain.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
        self.encode(text, parse_special, &plain)
    }
}

/// The engine facts ServiceCore reads. Python reads these off the engine with `getattr` defaults; the
/// defaults here are those. `alive` returns `None` when the engine has no `alive` attribute (Python's
/// `hasattr(engine, "alive")`), which makes [`ServiceCore::loaded`] true.
pub trait EngineFacts: Send + Sync {
    fn max_context(&self) -> u64;
    fn alive(&self) -> Option<bool> {
        None
    }
    fn model_path(&self) -> Option<String> {
        None
    }
    /// The engine's `last` figures after its most recent DONE (Python's `getattr(engine, "last",
    /// None)`); `None` when the engine has no `last` or has not completed a run. The request
    /// accounting reads it to count each pass.
    fn last(&self) -> Option<RunState> {
        None
    }
    /// The engine process's generation (Python's `getattr(engine, "gen", ...)`): a best belongs to the
    /// engine that made it, so a restarted engine starts its own book. `None` when the engine has no
    /// `gen` attribute.
    fn gen(&self) -> Option<i64> {
        None
    }
    /// The engine's slot count (Python's `getattr(engine, "batch", 0)`): the slots a request can hold.
    fn batch(&self) -> u64 {
        0
    }
    /// The engine's own admission-queue depth (Python's `queue_depth()` callable): the requests
    /// waiting for a slot inside the engine. `None`: the engine has no such callable (Python's
    /// `getattr(self.engine, "queue_depth", None)`).
    fn queue_depth(&self) -> Option<i64> {
        None
    }
    /// The engine's mean prefill speed over newly read tokens, excluding the cached prefix (Python's
    /// `prefill_tok_s_mean`). `None`: the engine has not stated one.
    fn prefill_tok_s_mean(&self) -> Option<f64> {
        None
    }
    /// This thread's prompt-read state (Python's `engine.prompt_progress()`: the `tl.state` dict the
    /// PP/PL/RESUME lines fill). `None`: the engine has no such callable.
    fn prompt_progress(&self) -> Option<ProgressState> {
        None
    }
    /// The context the engine states when it has not stated `max_context` (Python's
    /// `getattr(engine, "known_ctx", 0)`); the settle and the rest-of-context checks read
    /// `max_context or known_ctx`.
    fn known_ctx(&self) -> u64 {
        0
    }
    /// Python's `getattr(engine, "takes_text", False)` (`service_prompt.py:300`): whether the engine
    /// tokenizes a text prompt itself (its `INFO text_prompt` fact). A text-only prompt is sent to the
    /// engine as text only when this is true; otherwise even a text prompt is encoded to ids here (the
    /// media path). The default is false — an engine that does not answer the seam takes ids only.
    fn takes_text(&self) -> bool {
        false
    }
    /// Python's `getattr(engine, "starting", False)` (`service_prompt.py:267`): the engine is
    /// starting (a restart is under way), so it has no context size to plan a prompt with yet. A
    /// prompt prepared meanwhile gets Python's `EngineStarting` (a retryable 503). The default is
    /// false — an engine that does not answer the seam is never mid-start.
    fn starting(&self) -> bool {
        false
    }
    /// The engine's info dict (Python's `getattr(engine, "info", None)`): the slot/logit-bias
    /// capabilities the reasoning ban checks. `None`: the engine has no `info` attribute.
    fn info(&self) -> Option<Map<String, Value>> {
        None
    }
    // ─── the model lifecycle commands (the Python `EngineControl` surface `service_load` drives) ───
    // Python reaches each as `getattr(engine, ...)`, so every one defaults to "the engine cannot /
    // is not". These are the mutating counterpart to the facts above; the production `impl` lands
    // with p4-engine-control. Each `Err` is the Python exception the command raises.

    /// Python's `getattr(engine, "asleep", False)`: the engine gave its VRAM back and is parked.
    fn asleep(&self) -> bool {
        false
    }
    /// Python's `engine.restart(tries=...)`: start it again; `None` tries is Python's argument-less
    /// `restart()` (the engine's own default). `Err` is Python's `EngineStartError`.
    fn restart(&self, _tries: Option<i64>) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.reap()`: collect a child that ended but still holds GPU/RAM. `Err` is Python's
    /// `EngineStuck` (it is genuinely still exiting).
    fn reap(&self) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.wake(vram_check=...)`: restore a sleeping engine. `vram_check` asks the
    /// service whether the VRAM the engine's state needs is free again on each card (`gpu -> MiB`);
    /// `Some(who)` is "not free, here is who holds it". `Err(WakeBlocked)` is Python's `WakeBlocked`;
    /// any other `Err` stands in for Python's `(ValueError, EngineDied)`, both of which make the
    /// caller load the engine again.
    fn wake(&self, _vram_check: &dyn Fn(Option<&HashMap<u32, u64>>) -> Option<String>) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.restore_s`: the seconds the driver's state restore took.
    fn restore_s(&self) -> f64 {
        0.0
    }
    /// Python's `engine.vram(reserve_mib)`: reapply a VRAM reserve. `Err` is Python's
    /// `(ValueError, EngineDied)`.
    fn apply_vram_reserve(&self, _reserve_mib: i64) -> Result<(), ServerFailure> {
        Ok(())
    }
    /// Python's `engine.death_note()`: why the engine last ended, "" when unknown.
    fn death_note(&self) -> String {
        String::new()
    }
    /// Python's `engine.log_path`: the engine's log, None when unknown.
    fn log_path(&self) -> Option<String> {
        None
    }
    /// Python's `engine.exit_code`: the exit code of an engine that ended, None while it runs or unknown.
    fn exit_code(&self) -> Option<i64> {
        None
    }
    /// Python's `getattr(engine, "unloaded", False)`: the engine was explicitly unloaded, not crashed.
    fn unloaded(&self) -> bool {
        false
    }
    /// Python's `engine.load_status`: the running load's progress from the engine's log, None when
    /// unknown.
    fn load_status(&self) -> Option<Map<String, Value>> {
        None
    }
    // ─── the engine's control commands (Python's engine `can_sleep`/`sleep`/`trim`/`trace`/
    // ─── `clear_cache`/`vram`/`unload`/`discard`/`close`/`held_mib`/`pid`) ───
    // Python reaches these with `hasattr(engine, ...)` and raises `ValueError` for an engine without
    // the command; the defaults here are those. The `supports_*` booleans are the `hasattr` reads the
    // service makes BEFORE its own load/asleep/busy checks (Python's check order stands: an engine
    // without the command refuses before the service reads its state); the command seams themselves
    // answer the engine's figures, or the refusal/timeout/death the control endpoints map. The
    // production engine implements them over its command channel.

    /// Python's `engine.can_sleep`: whether this engine can be slept at all. The default says no —
    /// an engine that does not answer the seam keeps the "cannot sleep" behaviour.
    fn can_sleep(&self) -> bool {
        false
    }
    /// Python's `engine.sleep(ram_check=...)`: the SLEEP command (the expert cache's VRAM back), then
    /// the driver moves the rest of the GPU state to host memory and releases the VRAM. `ram_check`,
    /// asked once the cache is down, says why the rest would not fit in RAM (`Ok(())`: it fits); on
    /// `Err` the engine wakes itself back and returns the refusal, keeping the engine as it was. The
    /// default refuses — `can_sleep` says no by default too, so an engine that does not answer the
    /// seam never reaches it.
    fn sleep(&self, _ram_check: &dyn Fn() -> Result<(), ControlFailure>) -> Result<(), ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine has no sleep command".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "trim")`: the service reads it before its own load/asleep checks.
    fn supports_trim(&self) -> bool {
        false
    }
    /// Python's `engine.trim()`: parked and live conversations go to the disk tier and the engine
    /// gives back the RAM it can; the answer carries its `before_mib`/`after_mib` free-RAM figures.
    fn trim(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot trim its memory".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "trace")`: the service reads it before calling the engine.
    fn supports_trace(&self) -> bool {
        false
    }
    /// Python's `engine.trace()`: the flight recorder dump's answer, `{"path": the file}`.
    fn trace(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot dump a trace".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "clear_cache")`: the service reads it after its loaded/asleep checks.
    fn supports_clear_cache(&self) -> bool {
        false
    }
    /// Python's `engine.clear_cache()`: the conversation cache's emptied figures.
    fn clear_cache(&self) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine has no conversation cache".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "vram")`: the service reads it before queueing a resize.
    fn supports_vram(&self) -> bool {
        false
    }
    /// Python's `engine.vram(reserve_mib)`: resize the expert cache to leave `reserve_mib` free
    /// (None: the starting reserve); the answer is the engine's figures.
    fn vram(&self, _reserve_mib: Option<i64>) -> Result<Map<String, Value>, ControlFailure> {
        Err(ControlFailure::Refused(
            "this engine cannot resize its VRAM use".to_string(),
        ))
    }
    /// Python's `hasattr(engine, "unload")`: the unload path reads it before taking the turn.
    fn supports_unload(&self) -> bool {
        false
    }
    /// Python's `hasattr(engine, "restart")` (`process.py:660`): an engine that can be restarted
    /// reloads the model by itself, so the console's `/props` reports `models_autoload`. The
    /// default is false — an engine that does not report a `restart` does not autoload.
    fn supports_restart(&self) -> bool {
        false
    }
    /// Python's `engine.unload()`: release a loaded engine's resources without restarting it. The
    /// `Err` is the engine's own answer (`EngineStuck` stands in for Python's `close` failing).
    fn unload(&self) -> Result<(), ServerFailure> {
        Err(ServerFailure::EngineStuck(
            "this engine has no unload command".to_string(),
        ))
    }
    /// Python's `engine.discard()`: release a parked engine's resources. The default is a no-op —
    /// an engine that does not answer the seam keeps the state the park left behind, which the
    /// router's swap teardown tolerates.
    fn discard(&self) -> Result<(), String> {
        Ok(())
    }
    /// Python's `engine.close()`: stop the engine process. The default is a no-op, like `discard`.
    fn close(&self) -> Result<(), String> {
        Ok(())
    }
    /// Python's `engine.held_mib()`: the RAM the engine's process holds besides file-backed pages
    /// (anonymous + shared, from /proc/PID/status); None where that is unreadable.
    fn held_mib(&self) -> Option<i64> {
        None
    }
    /// Python's `engine.proc.pid` (via `engine.proc`): the engine process's PID, for the sleep's
    /// RAM check and the unload's accounting. None for an engine without a process.
    fn pid(&self) -> Option<u32> {
        None
    }
    // ─── the live progress reads (the `getattr(engine, ...)` figures the live line reports) ───
    // Python reaches each as `getattr(engine, ...)` and skips it when the engine does not carry it,
    // so every one defaults to "the engine does not report it". The production `impl` lands with
    // p4-engine-control.

    /// Python's `getattr(engine, "window_stats", None)` and its call: the running engine's windows
    /// and the tokens they hold, `(windows, tokens)`. `None`: the engine reports no windows.
    fn window_stats(&self) -> Option<(i64, i64)> {
        None
    }
    /// Python's `getattr(engine, "progress", None)`: the engine's `(read, total)` of the prompt it is
    /// reading — the last PP/PL line of any request. `None`: the engine reports no progress.
    fn progress(&self) -> Option<(i64, i64)> {
        None
    }

    // ─── the status port's engine reads (service_status.py's `getattr` figures) ───
    // Python reaches each as `getattr(engine, ...)` and degrades when the engine does not carry it,
    // so every one defaults to "the engine does not report it". The production `impl` lands with
    // p4-engine-control; until then a scripted double drives them.

    /// Python's `getattr(engine, "slot_view", None)` call (`engine/process_slots.py:488`): the
    /// engine's own view of its slots, one row per slot — `{"owner": thread_id_or_None, "held":
    /// tokens}`. `slot_table` matches each running request's thread ([`RequestStatus::thread`])
    /// against `owner` to decide which slot it holds; `_engine_slots` ignores the view unless its
    /// length equals the slot total. `None`: the engine has no such callable.
    fn slot_view(&self) -> Option<Vec<SlotView>> {
        None
    }
    /// Python's `getattr(engine, "get_slot_drafts", None)` call (`engine/process.py:866`): each
    /// slot's draft counts `(accepted, offered, time)` for the request that last ran in it. Python
    /// falls back to the engine's `slot_drafts` attribute when the callable is absent
    /// (`engine/process.py:145`); that fallback is the production `impl`'s business, so the seam
    /// states one answer or none. `None`: the engine reports no drafts.
    fn get_slot_drafts(&self) -> Option<HashMap<usize, (Option<i64>, Option<i64>, f64)>> {
        None
    }
    /// Python's `engine.console` (`engine/process.py:172`): the console the slot table, the metrics
    /// and the Prometheus snapshot read their per-slot and per-expert figures from. `None`: the
    /// engine has no console — every figure they read from it degrades to null.
    fn console(&self) -> Option<Arc<ConsoleLines>> {
        None
    }
    /// Python's `getattr(engine, "conv_cfg", None)` (`engine/process.py:341`): the conversation's
    /// configured tier sizes, which the metrics' `conversation` block reports. `None`: the engine
    /// does not report one.
    fn conv_cfg(&self) -> Option<Map<String, Value>> {
        None
    }
    /// Python's `getattr(engine, "conversation", None)` (`engine/process.py:175`): the conversation's
    /// live figures, merged over `conv_cfg` in the metrics' `conversation` block. `None`: the engine
    /// does not report one.
    fn conversation(&self) -> Option<Map<String, Value>> {
        None
    }
    /// Python's `getattr(engine, "conversation_totals", None)` (`engine/process.py:176`): the
    /// restores and the tokens and milliseconds they saved, as the Prometheus snapshot reports them.
    /// `None`: the engine does not report totals.
    fn conversation_totals(&self) -> Option<ConversationTotals> {
        None
    }
    /// Python's `getattr(engine, "preempts", None)` (`engine/process_lines.py`'s [`PreemptClock`]):
    /// the preemption clock the Prometheus snapshot reads `seconds()` from, beside `info`'s
    /// `preemptions` count. `None`: the engine has no such clock.
    fn preempts(&self) -> Option<PreemptClock> {
        None
    }

    /// Python's `engine.generate(prompt, cap, sampling, cancel, embeddings=..., session=..., **more)`:
    /// drive one pass, yielding its tokens and heartbeats to `emit`. [`SoloFlow::Stop`] is the consumer
    /// closing the pass (Python's `gen.close()`: STOP the engine, then drain its lines to the DONE).
    /// The `Err` is the Python exception the generator raises — [`SoloFailure::Died`]/
    /// [`SoloFailure::Silent`] (the EngineDied family) or [`SoloFailure::Request`] (the engine's ERR
    /// line, a `ValueError`). The production `impl` lands with p4-engine-control (it bridges the
    /// engine to `engine_solo::generate_once`); until then a scripted double drives it, and the
    /// default is an engine that generates nothing and drains at once.
    fn generate(
        &self,
        _pass: &mut EnginePass<'_>,
        _emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure> {
        Ok(())
    }
}

/// A pass's prompt: text the engine tokenizes (a [`PromptText`]), or token ids. Python's `ids`
/// argument of `engine.generate`, which is one or the other; [`PromptText::add_ids`] and `__add__`
/// make a text prompt's continuation a plain id list, which [`PassPrompt::Ids`] then carries.
pub enum PassPrompt<'a> {
    /// A text prompt the engine tokenizes (Python's `PromptText`); the engine settles its count.
    Text(&'a mut PromptText),
    /// Token ids (Python's id list).
    Ids(&'a [u32]),
}

/// One engine pass's request — Python's `engine.generate(prompt, cap, pass_sampling, cancel,
/// embeddings=emb, session=session, **more)` arguments bundled. `stop_soon` is the answer-now
/// signal (Python's `soft`), `stamps` the request's timing stamps the engine fills with `admitted`,
/// and `pin_session` pins the request to its session's slot.
pub struct EnginePass<'a> {
    /// The prompt (Python's `prompt`): text or ids.
    pub prompt: PassPrompt<'a>,
    /// This pass's answer cap (Python's `cap`).
    pub cap: i64,
    /// The pass's sampling keys (Python's `pass_sampling or {}`); `None` sends no keys.
    pub sampling: Option<&'a Map<String, Value>>,
    /// The request's cancel event (Python's `cancel`).
    pub cancel: &'a Arc<WakeEvent>,
    /// The answer-now signal (Python's `stop_soon`/`soft`); `None` when the engine takes none.
    pub stop_soon: Option<&'a Arc<WakeEvent>>,
    /// The embeddings file path (Python's `emb`); `Some` sends a `GENI` line.
    pub embeddings: Option<&'a str>,
    /// The session key (Python's `session`).
    pub session: Option<&'a str>,
    /// The request's timing stamps (Python's `stamps`); the engine sets `admitted`.
    pub stamps: Option<&'a mut HashMap<String, f64>>,
    /// Pin the request to its session's slot (Python's `pin_session`).
    pub pin_session: bool,
}

/// Python's `load_kind`: what the running load is — loading weights from disk, or waking a parked
/// engine back into VRAM. The load's progress report branches on it.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoadKind {
    /// `load_kind == "weights"`: the engine is loading its model.
    #[default]
    Weights,
    /// `load_kind == "wake"`: a sleeping engine is being restored.
    Wake,
}

impl LoadKind {
    /// The string Python compares against (`"weights"` / `"wake"`).
    pub fn as_str(self) -> &'static str {
        match self {
            LoadKind::Weights => "weights",
            LoadKind::Wake => "wake",
        }
    }
}
