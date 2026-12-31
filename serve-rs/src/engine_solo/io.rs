#[allow(unused_imports)]
use super::*;

/// Drive one solo request against the engine's run: write the prompt, read the engine's lines as
/// they come, yield the tokens and heartbeats to `emit`, and run the STOP-and-drain `finally` when
/// the request ends before its DONE. This is the IO half of `process_solo.py::_generate_once`; the
/// per-line state machine it drives is [`SoloRun::feed`].
///
/// Python's generator yields each token and the consumer's `break` closes it; here `emit` answers
/// each yield with [`SoloFlow`], and [`SoloFlow::Stop`] is the consumer leaving early — the run's
/// `finally` (STOP the engine, then drain its lines to the DONE) runs before this returns. A drain
/// that never finishes comes back as [`SoloFailure::Silent`]; Python lets that raise surface only
/// on the cancel paths (a consumer `break` lets it die with the closed generator), so callers that
/// leave early should treat it as the engine's fate, not the request's.
///
/// One piece of Python's `_generate_once` is not here: the `yield from self.generate_batched(...)`
/// dispatch for a batch engine (process_solo.py:91-94 — `generate_batched` is unported, so the
/// dispatch lands with the engine manager). The outer `generate`'s media-`supply` and "media cache
/// miss" retries are [`generate_media`] and [`generate_manifest`], reached through [`generate`].
pub fn generate_once(
    engine: &SoloEngine,
    request: SoloRequest,
    cancel: &Arc<WakeEvent>,
    stop_soon: Option<&Arc<WakeEvent>>,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    let run = engine.run;
    let is_current = engine.is_current;
    let death_note = engine.death_note;
    let can_stop = engine.can_stop;
    let max_context = engine.max_context;
    let silence_s = engine.silence_s;
    let text_prompt = engine.text_prompt;
    let SoloRequest {
        mut ids,
        mut text,
        mut max_new,
        sampling,
        embeddings,
        progress,
        last,
        mut stamps,
    } = request;
    // Python's `embeddings or ...`: an empty handle is falsy, like Python's empty string.
    let embeddings = embeddings.filter(|handle| !handle.is_empty());

    // Python: `if not self.alive(): raise EngineDied("the engine is unavailable; ...")`.
    if !run.alive() {
        return Err(SoloFailure::Died(
            "the engine is unavailable; this request was not sent".to_string(),
        ));
    }
    // Python: a text prompt this engine does not take (or one carrying embeddings) resolves to ids.
    if text.is_some() && (embeddings.is_some() || !text_prompt) {
        if let Some(text) = text.as_deref_mut() {
            let (resolved, settled) = text
                .resolve(max_new, max_context)
                .map_err(|overflow| SoloFailure::Request(RequestError::Overflow(overflow)))?;
            ids = resolved.into_iter().map(|token| token as i64).collect();
            max_new = settled;
        }
        text = None;
    }

    // Python: `self.progress = None; self._reset_read(); self.prefill_tok_s_mean = None`.
    progress.progress = None;
    progress.prefill_tok_s_mean = None;
    progress.reset_read();

    // The payload (Python's GENT for a text prompt, GEN/GENI for ids).
    let no_keys = Sampling::default();
    let sampling = sampling.unwrap_or(&no_keys);
    let payload = match text.as_deref_mut() {
        Some(text) => {
            let body = text.text.clone();
            let plain = text.byte_spans();
            let cuts = text.byte_cuts();
            build_gent_payload(max_new as u32, sampling, &body, &plain, &cuts, text.clip)
                .map_err(|message| SoloFailure::Request(RequestError::Client(message)))?
        }
        None => build_ids_payload(max_new as u32, sampling, &ids, embeddings)
            .map_err(|message| SoloFailure::Request(RequestError::Client(message)))?,
    };

    // Python: write the payload under the write lock; a gone pipe is the engine's death. The run was
    // captured above, so a restart cannot move the write off this request's child.
    run.write_stdin(&payload)
        .map_err(|_| SoloFailure::Died((death_note)()))?;
    // Python: `stamps.setdefault("admitted", time.time())` — the engine reads the prompt from here on.
    if let Some(stamps) = stamps.as_deref_mut() {
        stamps.entry("admitted".to_string()).or_insert_with(wall_clock_secs);
    }

    // The run's own state (Python's `clock`, `beat`, `soft_sent`, `lp`, the wake attaches).
    // Python's `ProgressDeadline(self.silence_s, len(ids))`: `ids` is the PromptText on the GENT
    // path (its `__len__`), else the ids list.
    let prompt_len = match text.as_ref() {
        Some(text) => text.len(),
        None => ids.len() as i64,
    };
    let mut clock = ProgressDeadline::new(silence_s, prompt_len);
    let mut beat = monotonic_secs();
    let mut soft_sent = false;
    let lines = run.lines();
    let detach_cancel = attach_wake(Some(Arc::clone(cancel)), lines);
    let detach_stop = attach_wake(stop_soon.map(Arc::clone), lines);

    let mut done = false;
    let mut outcome: Result<(), SoloFailure> = Ok(());
    {
        let mut solo = SoloRun::new(text, &mut clock, progress, last, max_context);
        'request: loop {
            // Python: `if self._run is not run` — the engine restarted under the request.
            if !(is_current)() {
                done = true;
                outcome = Err(SoloFailure::Died(
                    "the engine restarted during the request".to_string(),
                ));
                break 'request;
            }
            // Python: stop_soon sends one STOP; an engine that cannot stop early skips straight to
            // the drain below.
            if !soft_sent && stop_soon.is_some_and(|event| event.is_set()) {
                if !can_stop {
                    break 'request;
                }
                let _ = run.write_stdin("STOP\n"); // Python swallows the gone-pipe errors here
                soft_sent = true;
            }
            // Python: `if cancel.is_set(): return`.
            if cancel.is_set() {
                break 'request;
            }
            // Python: the deadline caps the wait; a passed deadline ends the request silently.
            let mut wait = WAIT_BASE_S;
            if solo.allow() > 0.0 {
                wait = wait.min(solo.deadline(0.0) - solo.now());
                if wait <= 0.0 {
                    done = true;
                    let silent_for = solo.now() - solo.progress_at();
                    outcome = Err(silent(
                        run,
                        &format!("the engine said nothing for {silent_for:.0} s during the request"),
                    ));
                    break 'request;
                }
            }
            // Python: `lines.get(timeout=min(wait, 0.5))` — the plain poll; a wake arrives at once.
            let poll_s = {
                let raw = wait.min(WAIT_CAP_S);
                if raw.is_finite() { raw.max(0.0) } else { WAIT_CAP_S }
            };
            let item = match lines.get_timeout(Duration::from_secs_f64(poll_s)) {
                Ok(item) => item,
                Err(QueueEmpty) => {
                    if cancel.is_set() {
                        break 'request;
                    }
                    if solo.expired(solo.now(), 0.0) {
                        // Enforce the expired deadline before another heartbeat.
                        continue;
                    }
                    let now = solo.now();
                    if now - beat >= HEARTBEAT_S {
                        beat = now;
                        if emit(SoloYield::Heartbeat) == SoloFlow::Stop {
                            break 'request;
                        }
                    }
                    continue;
                }
            };
            match item {
                // Python: `if line is _WAKE: continue`.
                QueueItem::Wake => continue,
                // Python: `if line is None: done = True; raise self._died()`.
                QueueItem::Eof => {
                    done = true;
                    outcome = Err(SoloFailure::Died((death_note)()));
                    break 'request;
                }
                QueueItem::Line(line) => {
                    // Python: `beat = time.monotonic()` — transport liveness for the heartbeat.
                    beat = solo.now();
                    // Python re-checks the cancel Event inside the T/PP/PL branches, after the state
                    // update and before the yield: `cancelled` is that check's answer.
                    let event = solo.feed(&line, cancel.is_set());
                    match event {
                        SoloLine::Token(token) => {
                            if emit(SoloYield::Token(token)) == SoloFlow::Stop {
                                break 'request;
                            }
                        }
                        SoloLine::Heartbeat => {
                            if emit(SoloYield::Heartbeat) == SoloFlow::Stop {
                                break 'request;
                            }
                        }
                        SoloLine::Done => {
                            done = true;
                            break 'request;
                        }
                        SoloLine::Err(request) => {
                            done = true;
                            outcome = Err(SoloFailure::Request(request));
                            break 'request;
                        }
                        // Python's `return` with `done` still false: the drain below runs.
                        SoloLine::Cancelled => break 'request,
                        // A P line, a RESUME line, or a line the solo path does not parse.
                        SoloLine::Silent => {}
                    }
                }
            }
        }
    }

    // Python's `finally`: detach the wakes; a request that ends before its DONE stops the engine
    // and drains its lines to the DONE, so the next request does not inherit a half-read reply.
    detach_cancel();
    detach_stop();
    if !done && (is_current)() {
        if can_stop {
            let _ = run.write_stdin("STOP\n"); // Python swallows the gone-pipe errors here
        }
        // Never wait untimed: this holds the request FIFO. With STOP the whole drain gets the
        // current allowance; without it the engine runs to max_new, so each line only has to come
        // in time.
        let drain_allow = clock.allow;
        let mut heard = monotonic_secs();
        'drain: loop {
            let left = if drain_allow > 0.0 {
                drain_allow - (monotonic_secs() - heard)
            } else {
                f64::INFINITY // Python's `timeout=None` blocks until a line arrives
            };
            let item = if left <= 0.0 {
                outcome = Err(silent(
                    run,
                    &format!(
                        "the engine did not finish the request after it was stopped (STOP) within {drain_allow:.0} s"
                    ),
                ));
                break 'drain;
            } else if !left.is_finite() {
                Ok(lines.get())
            } else {
                lines.get_timeout(Duration::from_secs_f64(left.max(0.0)))
            };
            match item {
                Ok(QueueItem::Wake) => continue,
                // Python: `if line is None or line.startswith("ERR"): break`.
                Ok(QueueItem::Eof) => break 'drain,
                Ok(QueueItem::Line(line)) => {
                    if line.starts_with("ERR") {
                        break 'drain;
                    }
                    if line.starts_with("DONE") {
                        // Python: `self._parse_done(line)`.
                        let progress_state = progress.prompt_progress();
                        last.parse_done(&line, progress_state.cap, progress_state.prompt);
                        break 'drain;
                    }
                    if !can_stop {
                        // Without a STOP the engine runs to max_new: each line only has to come in time.
                        heard = monotonic_secs();
                    }
                }
                // Python's `queue.Empty` from the timed get is the drain's timeout; the `left <= 0`
                // check above raises before a zero-or-negative wait, so an Empty here is one too.
                Err(QueueEmpty) => {
                    outcome = Err(silent(
                        run,
                        &format!(
                            "the engine did not finish the request after it was stopped (STOP) within {drain_allow:.0} s"
                        ),
                    ));
                    break 'drain;
                }
            }
        }
    }
    outcome
}

// ---------------------------------------------------------------------------
// The media request: the re-read retry of `process_solo.py::_generate_media`
// ---------------------------------------------------------------------------

/// The engine-coupled half of `MediaFile` the media retry loop drives: the handle the GENI line
/// carries, the note that the engine read the prompt, and the re-supply of refused rows. Production
/// is `MediaFile` — its gather/pin/lock `supply` lands with p3-vision-engine; the media-retry tests
/// inject a scripted one.
pub trait MediaSupply {
    /// The embeddings handle the GENI line carries (Python's `str(media_file)` — its file path, which
    /// a re-supply rewrites).
    fn handle(&self) -> String;
    /// The engine has read this request's prompt: note its media so the next request can name it
    /// instead of carrying its rows (Python's `media.read()`).
    fn note_read(&mut self);
    /// Put the rows `error` (the engine's refusal) asks for back in the file; false when it asks for
    /// none this file lacks, so the request fails instead of being rewritten for nothing (Python's
    /// `media.supply(error)`).
    fn supply(&mut self, error: &str) -> bool;
}

/// One pass of the inner single request the media retry loop replays (Python's `self._generate_once`).
/// Production runs `generate_once` against the engine; the media-retry tests inject a scripted pass.
pub trait MediaInner {
    /// Run one pass with the prompt `ids`, cap `max_new` and `sampling`, carrying the embeddings
    /// handle `embeddings` on the GENI line (`None` sends a plain GEN), emitting tokens/heartbeats to
    /// `emit`. The `Err` is the engine error the pass ended on (Python's `except EngineError as e`).
    fn run_pass(
        &mut self,
        ids: &[i64],
        max_new: i64,
        sampling: &Sampling,
        embeddings: Option<&str>,
        emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
    ) -> Result<(), SoloFailure>;
}

/// The media request of `process_solo.py::_generate_media`: a request whose prompt names pictures or
/// videos the engine may have to read again. Those the engine has read before go by name; when it has
/// to read one again (its conversation is gone) it refuses with [`MEDIA_NEEDED`], the rows are put back
/// in the file, and the request is sent again. That can happen after the first token, when the request
/// moved from the solo run to a slot: it goes on after the tokens it has, with the prompt extended to
/// them and the cap reduced by their count, so the reply continues where it left off.
///
/// `ids` and `max_new` are the request's prompt already resolved to ids — a text prompt is resolved
/// before this, as `_generate_media`'s first lines do. `sampling` gains the `_gprompt` marker when a
/// grammar is in force and the reply must continue past the tokens already generated.
pub fn generate_media(
    inner: &mut dyn MediaInner,
    media: &mut dyn MediaSupply,
    cancel: &Arc<WakeEvent>,
    mut ids: Vec<i64>,
    mut max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    let mut started = false;
    loop {
        let mut out: Vec<i64> = Vec::new();
        // Python: run one pass, collecting the tokens it emits and forwarding every yield to the
        // consumer; the first token notes the media as read.
        let result = {
            let handle = media.handle();
            let mut collect = |item: SoloYield| -> SoloFlow {
                if let SoloYield::Token(token) = &item {
                    out.push(token.id);
                    if !started {
                        started = true;
                        media.note_read();
                    }
                }
                emit(item)
            };
            inner.run_pass(&ids, max_new, sampling, Some(&handle), &mut collect)
        };
        match result {
            // The pass ran to its DONE (or the consumer left): the request is over.
            Ok(()) => return Ok(()),
            Err(failure) => {
                // Python: `except EngineError as e` — only the engine's own refusal is retried; the
                // request's faults (400s) and the engine's death propagate.
                let message = match &failure {
                    SoloFailure::Request(request) if request.is_engine() => {
                        request.message().to_string()
                    }
                    _ => return Err(failure),
                };
                if !message.starts_with(MEDIA_NEEDED) {
                    return Err(failure);
                }
                if cancel.is_set() {
                    return Ok(());
                }
                if !media.supply(&message) {
                    return Err(failure);
                }
            }
        }
        // Python: `if out:` — the reply lost its slot after some tokens. Carry on after them: the
        // prompt grows to the tokens already generated, the cap shrinks by their count, and a grammar
        // in force learns where the prompt ends and the reply starts.
        if !out.is_empty() {
            if sampling.grammar.is_some() && sampling.gprompt.is_none() {
                sampling.gprompt = Some(ids.len() as i64);
            }
            ids.extend_from_slice(&out);
            max_new -= out.len() as i64;
            if max_new < 1 {
                return Ok(());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The request's embeddings: the `process_solo.py::generate` dispatcher
// ---------------------------------------------------------------------------

/// The engine's "media cache miss" refusal: the handle names a cached media the engine no longer has,
/// sent before the first token. Python's `str(e) != "media cache miss"`.
pub(super) const MEDIA_CACHE_MISS: &str = "media cache miss";

/// What a request's `embeddings` is — Python's polymorphic `embeddings` of `process_solo.py::generate`,
/// which decides how the request is sent and whether a media re-read or a cache miss is retried:
/// `None` (a plain GEN line), an engine handle (a GENI line), a request's media file (the re-read
/// retry), or a cached handle with a verified-byte fallback (the "media cache miss" retry).
pub enum RequestEmbeddings<'a> {
    /// No embeddings: a plain GEN line (Python's `None`).
    None,
    /// An engine handle: a GENI line carrying it (Python's str handle).
    Handle(&'a str),
    /// A request's media file: the media re-read retry of [`generate_media`] (Python's `MediaFile`).
    Media(&'a mut dyn MediaSupply),
    /// A cached handle with a verified-byte fallback (Python's `MediaManifest`): try the handle, and on
    /// a [`MEDIA_CACHE_MISS`] before the first token, rewrite the bytes and retry. `legacy` is the
    /// manifest's `legacy_path`, which writes the verified bytes and hands back their path.
    Manifest {
        handle: &'a str,
        legacy: &'a mut dyn FnMut() -> Result<String, SoloFailure>,
    },
}

/// The request dispatcher of `process_solo.py::generate`: send the request once with its embeddings,
/// or run its media re-read retry ([`generate_media`]) or its "media cache miss" retry, as the
/// embeddings decide. Python's `self.net_read = None` — the engine's network-read figure — is engine
/// state the batch path owns; it is not reset here.
pub fn generate(
    inner: &mut dyn MediaInner,
    embeddings: RequestEmbeddings,
    cancel: &Arc<WakeEvent>,
    ids: Vec<i64>,
    max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    match embeddings {
        // Python: `fallback is None` — a plain request, sent once.
        RequestEmbeddings::None => inner.run_pass(&ids, max_new, sampling, None, emit),
        RequestEmbeddings::Handle(handle) => {
            inner.run_pass(&ids, max_new, sampling, Some(handle), emit)
        }
        // Python: `isinstance(embeddings, MediaFile)`.
        RequestEmbeddings::Media(media) => {
            generate_media(inner, media, cancel, ids, max_new, sampling, emit)
        }
        // Python: `embeddings` carries a `legacy_path`.
        RequestEmbeddings::Manifest { handle, legacy } => {
            generate_manifest(inner, handle, legacy, cancel, ids, max_new, sampling, emit)
        }
    }
}

/// The "media cache miss" retry of `process_solo.py::generate`: the request names a cached media the
/// engine no longer has, and — when it says so before its first token — the verified bytes are written
/// to a plain file and the request sent again carrying that path. A token already emitted, any other
/// refusal, or a set cancel ends it; the retry itself is not caught, so its failure propagates.
pub(super) fn generate_manifest(
    inner: &mut dyn MediaInner,
    handle: &str,
    legacy: &mut dyn FnMut() -> Result<String, SoloFailure>,
    cancel: &Arc<WakeEvent>,
    ids: Vec<i64>,
    max_new: i64,
    sampling: &mut Sampling,
    emit: &mut dyn FnMut(SoloYield) -> SoloFlow,
) -> Result<(), SoloFailure> {
    // Python: run the first pass, noting whether any token was emitted.
    let mut emitted = false;
    let result = {
        let mut collect = |item: SoloYield| -> SoloFlow {
            if let SoloYield::Token(_) = &item {
                emitted = true;
            }
            emit(item)
        };
        inner.run_pass(&ids, max_new, sampling, Some(handle), &mut collect)
    };
    match result {
        Ok(()) => Ok(()),
        Err(failure) => {
            // Python: `except EngineError as e: if emitted or str(e) != "media cache miss": raise`.
            let message = match &failure {
                SoloFailure::Request(request) if request.is_engine() => {
                    request.message().to_string()
                }
                _ => return Err(failure),
            };
            if emitted || message != MEDIA_CACHE_MISS {
                return Err(failure);
            }
            if cancel.is_set() {
                return Ok(());
            }
            // Python: `yield from self._generate_once(ids, ..., fallback(), ...)` — the retry is not
            // caught, so its own failure propagates; rewriting the bytes can fail too.
            let legacy_handle = legacy()?;
            inner.run_pass(&ids, max_new, sampling, Some(&legacy_handle), emit)
        }
    }
}
