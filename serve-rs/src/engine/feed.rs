#[allow(unused_imports)]
use super::*;

/// Render a pass's sampling keys into the engine's [`Sampling`], the way Python's
/// `ProcessEngine.sampling_keys` reads the request's dict: every key the pass carries becomes its
/// field and every absent key stays `None`, so the payload builder omits it from the wire. The client
/// keys are their own names; the server-internal ones ride their `_`-prefixed request keys. The
/// projection, reply and script-filter keys follow with the work that owns them.
pub(super) fn sampling_from_map(map: &Map<String, Value>) -> Sampling {
    fn number(map: &Map<String, Value>, key: &str) -> Option<f64> {
        map.get(key).and_then(Value::as_f64)
    }
    fn count(map: &Map<String, Value>, key: &str) -> Option<i64> {
        map.get(key).and_then(|value| match value {
            Value::Number(number) => number
                .as_i64()
                .or_else(|| number.as_f64().map(|float| float as i64)),
            _ => None,
        })
    }
    Sampling {
        temperature: number(map, "temperature"),
        top_p: number(map, "top_p"),
        top_k: count(map, "top_k"),
        min_p: number(map, "min_p"),
        repetition_penalty: number(map, "repetition_penalty"),
        frequency_penalty: number(map, "frequency_penalty"),
        presence_penalty: number(map, "presence_penalty"),
        penalty_last_n: count(map, "penalty_last_n"),
        thinking_temperature: number(map, "thinking_temperature"),
        think_close: count(map, "think_close"),
        think_close_seq: count(map, "think_close_seq"),
        seed: count(map, "seed"),
        tfs: number(map, "tfs"),
        typical: number(map, "typical"),
        top_a: number(map, "top_a"),
        xtc_probability: number(map, "xtc_probability"),
        xtc_threshold: number(map, "xtc_threshold"),
        dynatemp_min: number(map, "dynatemp_min"),
        dynatemp_max: number(map, "dynatemp_max"),
        dynatemp_exponent: number(map, "dynatemp_exponent"),
        smoothing_factor: number(map, "smoothing_factor"),
        smoothing_curve: number(map, "smoothing_curve"),
        grammar: map.get(GRAMMAR_KEY).cloned(),
        gprompt: count(map, GPROMPT_KEY),
        logit_bias: map.get(BIAS_KEY).and_then(logit_bias_from),
        logprobs: count(map, LOGPROBS_KEY),
    }
}

/// The request's checked logit-bias map (`_logit_bias`): token ids as the object's keys, each a bias.
/// Mirrors `normalize` in `serve/api/logit_bias.py`, which the handler has already run, so an
/// unparseable key or value is skipped rather than refused.
pub(super) fn logit_bias_from(value: &Value) -> Option<BTreeMap<i64, f64>> {
    let object = value.as_object()?;
    let mut bias = BTreeMap::new();
    for (token, weight) in object {
        let (Ok(id), Some(weight)) = (token.parse::<i64>(), weight.as_f64()) else {
            continue;
        };
        bias.insert(id, weight);
    }
    Some(bias)
}

/// The per-request reader: drain the lifetime reader's stdout channel into the run's queues, routing
/// each line exactly as [`crate::engine_run::run_reader`] does — the role Python's reader thread
/// plays (`process.py`'s `start_reader`). It differs from `run_reader` in one way, forced by the
/// per-request run: it stops at the request's terminal line — a `DONE`/`ERR` reply or a fatal
/// verifier line — or at the engine's EOF, so the next request's reader can take the stdout channel,
/// then publishes the EOF sentinel to every queue, as `run_reader`'s `finally` does. INFO/READY/VIDEO
/// are start-up lines and do not appear mid-request.
pub(super) async fn feed_run_stdout(
    stdout_rx: Arc<Mutex<Option<mpsc::Receiver<EngineLine>>>>,
    run: Arc<EngineRun>,
    console: Arc<ConsoleLines>,
) {
    let mut guard = stdout_rx.lock().await;
    let Some(receiver) = guard.as_mut() else {
        run.state().lock().unwrap_or_else(|e| e.into_inner()).finish(None);
        let queues = run.queues();
        queues.lines.put_eof();
        queues.prompt_q.put_eof();
        queues.trace_q.put_eof();
        queues.cache_q.put_eof();
        for queue in &queues.slot_q {
            queue.put_eof();
        }
        return;
    };
    let batch = run.queues().slot_q.len();
    let mut last_line: Option<String> = None;
    loop {
        let line = match receiver.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => break,
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };
        let normalized = engine_line(&line);
        let routed = route(&normalized, batch);
        run.state().lock().unwrap_or_else(|e| e.into_inner()).apply(&routed, &normalized, batch, monotonic_secs());
        let terminal = match &routed {
            Route::Control => {
                run.queues().lines.put_line(normalized.clone());
                // `SoloRun::feed` ends the run on a line starting DONE or ERR; stop here so the next
                // request's reader can take the stdout channel.
                normalized.starts_with(DONE_KEYWORD) || normalized.starts_with(ERR_KEYWORD)
            }
            Route::Prompt => {
                run.queues().prompt_q.put_line(normalized.clone());
                false
            }
            Route::Trace => {
                run.queues().trace_q.put_line(normalized.clone());
                false
            }
            Route::Cache => {
                run.queues().cache_q.put_line(normalized.clone());
                false
            }
            Route::Slot { slot, .. } => {
                run.queues().slot_q[*slot].put_line(normalized.clone());
                false
            }
            Route::Console => {
                // Python's reader feeds the engine's console every console line
                // (`process_run.py:107-108`: `self.console.feed(line)`); the console accumulates on
                // the engine, so the per-request reader feeds the engine's console here.
                console.feed(&normalized, monotonic_secs());
                false
            }
            Route::Fatal(_) => {
                // The engine may stay alive but takes no more requests: end it, as `run_reader` does.
                if let Some(proc) = run.proc() {
                    proc.terminate();
                }
                true
            }
            // Auto/Info/Conversation/Wait update state only; they are not replies.
            _ => false,
        };
        last_line = Some(normalized);
        if terminal {
            break;
        }
    }
    // Python's `finally`: the run has ended; publish EOF to every queue so a waiting request wakes.
    run.state().lock().unwrap_or_else(|e| e.into_inner()).finish(last_line.as_deref());
    let queues = run.queues();
    queues.lines.put_eof();
    queues.prompt_q.put_eof();
    queues.trace_q.put_eof();
    queues.cache_q.put_eof();
    for queue in &queues.slot_q {
        queue.put_eof();
    }
}

/// The batched engine's lifetime reader: drain the lifetime reader's stdout channel into the SHARED
/// run's queues for the engine's whole life, routing each line exactly as [`feed_run_stdout`] does.
/// It differs in one way, forced by the shared run: it does not stop at a request's `DONE`/`ERR`
/// reply, because one shared run serves many concurrent requests and one request's terminal line is
/// not the engine's — the control lines go to the shared control queue and every request's reader
/// picks its own terminal out of them. It ends only at a fatal verifier line or the engine's EOF,
/// then publishes the EOF sentinel to every queue. Python's reader thread (`process.py`'s
/// `start_reader`) plays this role on a batched engine, for the life of the process.
pub(super) async fn feed_run_batched(
    stdout_rx: Arc<Mutex<Option<mpsc::Receiver<EngineLine>>>>,
    run: Arc<EngineRun>,
    console: Arc<ConsoleLines>,
) {
    let mut guard = stdout_rx.lock().await;
    let Some(receiver) = guard.as_mut() else {
        run.state().lock().unwrap_or_else(|e| e.into_inner()).finish(None);
        let queues = run.queues();
        queues.lines.put_eof();
        queues.prompt_q.put_eof();
        queues.trace_q.put_eof();
        queues.cache_q.put_eof();
        for queue in &queues.slot_q {
            queue.put_eof();
        }
        return;
    };
    let batch = run.queues().slot_q.len();
    let mut last_line: Option<String> = None;
    loop {
        let line = match receiver.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => break,
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };
        let normalized = engine_line(&line);
        let routed = route(&normalized, batch);
        run.state().lock().unwrap_or_else(|e| e.into_inner()).apply(&routed, &normalized, batch, monotonic_secs());
        let terminal = match &routed {
            Route::Control => {
                // The control lines are shared: a request's DONE/ERR ends THAT request, not the
                // shared run, so the feeder keeps draining for the engine's whole life.
                run.queues().lines.put_line(normalized.clone());
                false
            }
            Route::Prompt => {
                run.queues().prompt_q.put_line(normalized.clone());
                false
            }
            Route::Trace => {
                run.queues().trace_q.put_line(normalized.clone());
                false
            }
            Route::Cache => {
                run.queues().cache_q.put_line(normalized.clone());
                false
            }
            Route::Slot { slot, .. } => {
                run.queues().slot_q[*slot].put_line(normalized.clone());
                false
            }
            Route::Console => {
                // Python's reader feeds the engine's console every console line; the console
                // accumulates on the engine, so the lifetime reader feeds it here.
                console.feed(&normalized, monotonic_secs());
                false
            }
            Route::Fatal(_) => {
                // The engine may stay alive but takes no more requests: end it, as `run_reader` does.
                if let Some(proc) = run.proc() {
                    proc.terminate();
                }
                true
            }
            // Auto/Info/Conversation/Wait update state only; they are not replies.
            _ => false,
        };
        last_line = Some(normalized);
        if terminal {
            break;
        }
    }
    // Python's `finally`: the run has ended; publish EOF to every queue so a waiting request wakes.
    run.state().lock().unwrap_or_else(|e| e.into_inner()).finish(last_line.as_deref());
    let queues = run.queues();
    queues.lines.put_eof();
    queues.prompt_q.put_eof();
    queues.trace_q.put_eof();
    queues.cache_q.put_eof();
    for queue in &queues.slot_q {
        queue.put_eof();
    }
}
