#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The engine's control commands: one command line out, its reply line back
//
// Python's `EngineControl` (`serve/engine/process_control.py`) sends a control command over the
// engine's stdin and reads its reply off the shared control lines (`_vram_command`) or off the
// command's own queue (`trace`, `clear_cache`). Here the reply is read off the engine's stdout
// channel directly: the exchange holds `request_lock` for its whole duration, so — exactly as a
// request's read loop does — no other reader is on the channel and the reply cannot be confused
// with a request's lines. The alive check is inlined rather than routed through `EngineFacts::alive`
// so the runtime crossing the seam enters below does not nest.
// ---------------------------------------------------------------------------

/// The reply prefixes and the timeouts of the control commands, mirroring the `timeout` defaults of
/// `EngineControl.vram`/`trim`/`trace`/`clear_cache` in `serve/engine/process_control.py`.
pub(super) const VRAM_REPLY_PREFIX: &str = "VRAM ";
pub(super) const TRIM_REPLY_PREFIX: &str = "TRIM ";
pub(super) const TRACE_REPLY_PREFIX: &str = "TRACE ";
pub(super) const CACHE_REPLY_PREFIX: &str = "CACHE ";
pub(super) const VRAM_TIMEOUT_S: f64 = 120.0;
pub(super) const TRIM_TIMEOUT_S: f64 = 300.0;
pub(super) const TRACE_TIMEOUT_S: f64 = 15.0;
pub(super) const CACHE_TIMEOUT_S: f64 = 300.0;
/// Python's `sleep(timeout=120.0)` and `wake(timeout=120.0)` defaults
/// (`process_control.py:271`, `:290`): the SLEEP and WAKE exchanges ride the VRAM family's reply
/// shape and patience — the engine's expert cache moves out on SLEEP and back on WAKE, and the
/// driver's state move rides with them.
pub(super) const SLEEP_TIMEOUT_S: f64 = 120.0;
pub(super) const WAKE_TIMEOUT_S: f64 = 120.0;

impl Engine {
    /// Send one control command and collect the engine's reply line, as Python's `_vram_command` does:
    /// the engine is alive-checked, the command goes over stdin as one line, and the reply is read off
    /// the engine's stdout until it carries `reply_prefix`, an `ERR` refusal, the engine ends, or the
    /// timeout expires. Returns the raw reply line (the caller parses its figures); the `Err` is the
    /// Python `ValueError` (an `ERR` reply, `ControlFailure::Refused`), `EngineDied`
    /// (`ControlFailure::Engine`) or `TimeoutError` (`ControlFailure::Timeout`) the command raises.
    ///
    /// `retire_on_timeout` is Python's `_retire` on a `_vram_command` timeout — a late reply would leave
    /// the command stream unsafe to reuse — which the VRAM/TRIM family sets and `trace`/`clear_cache`
    /// leave off (their late answer is still queued and runs when the engine reaches it). `what` names
    /// the command in the failure messages: Python's `command.split()[0]` for the `_vram_command`
    /// family and the whole command for TRACE/CACHE CLEAR.
    pub(super) fn control_command(
        &self,
        command: &str,
        what: &str,
        reply_prefix: &str,
        timeout_s: f64,
        retire_on_timeout: bool,
    ) -> Result<String, ControlFailure> {
        self.block_on_server(move |runtime| {
            // Serialise against generation and the other control commands: the engine answers one
            // control command at a time, and holding the lock is what keeps this exchange's reply off
            // the interleaving path of a request's lines.
            let _request_guard = runtime.block_on(self.request_lock.lock());
            runtime.block_on(async {
                // Python: `if not self.alive(): raise EngineDied("the engine is not running")`.
                if !matches!(
                    self.child.lock().await.as_mut().map(Child::try_wait),
                    Some(Ok(None))
                ) {
                    return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                        "the engine is not running".to_string(),
                    )));
                }
                // Python's `_send`: the whole line plus its newline in one write. A broken pipe is the
                // engine being gone, which `_vram_command` retires and re-raises.
                {
                    let mut guard = self.stdin.lock().await;
                    let payload = format!("{command}\n");
                    let broke = match guard.as_mut() {
                        Some(stdin) => {
                            stdin.write_all(payload.as_bytes()).await.is_err()
                                || stdin.flush().await.is_err()
                        }
                        None => true,
                    };
                    if broke {
                        drop(guard);
                        self.retire(&format!("the {what} command failed")).await;
                        return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                            "the engine is not running".to_string(),
                        )));
                    }
                }
                // The reply loop, as `_vram_command`'s: every line until this command's reply, an `ERR`
                // refusal, the engine's end, or the deadline. Lines that are not the reply (a late
                // progress line, console output) are skipped, as Python skips what is not its answer.
                //
                // A batched engine gives its stdout a single owner: `feed_run_batched` locks
                // `stdout_rx` for the engine's whole life and routes each answer to its queue —
                // TRACE to `trace_q`, CACHE to `cache_q`, and the VRAM/TRIM family to the shared
                // `lines` queue (Python's `_vram_command` reads `self.lines`; `trace` and
                // `clear_cache` read their own queue). This exchange holds `request_lock`, so it is
                // the only reader on that queue. A solo engine (no batch slots) has no lifetime
                // reader, so it reads `stdout_rx` directly, below.
                if self.batch() > 0 {
                    let run = self.batch_run();
                    let queue = if reply_prefix == TRACE_REPLY_PREFIX {
                        Arc::clone(&run.queues().trace_q)
                    } else if reply_prefix == CACHE_REPLY_PREFIX {
                        Arc::clone(&run.queues().cache_q)
                    } else {
                        Arc::clone(&run.queues().lines)
                    };
                    let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(timeout_s);
                    loop {
                        let wait = deadline.saturating_duration_since(tokio::time::Instant::now());
                        match queue.get_timeout(wait) {
                            Ok(QueueItem::Line(text)) => {
                                let trimmed = text.trim();
                                if trimmed.starts_with(reply_prefix) {
                                    return Ok(trimmed.to_string());
                                }
                                if let Some(message) = trimmed.strip_prefix(ERR_KEYWORD) {
                                    let message = message.trim();
                                    return Err(ControlFailure::Refused(
                                        if message.is_empty() {
                                            format!("the engine refused the {what} command")
                                        } else {
                                            message.to_string()
                                        },
                                    ));
                                }
                                // Not this command's reply: skip it, as Python skips what is not its
                                // answer.
                            }
                            // The wake sentinel carries no line: re-check and keep waiting.
                            Ok(QueueItem::Wake) => continue,
                            // The engine ended without answering: `_vram_command`'s `EngineDied("the engine ended")`.
                            Ok(QueueItem::Eof) => {
                                return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                    "the engine ended".to_string(),
                                )));
                            }
                            Err(QueueEmpty) => {
                                if retire_on_timeout {
                                    self.retire(&format!("the {what} command timed out")).await;
                                    return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                        format!("the engine did not answer the {what} command"),
                                    )));
                                }
                                return Err(ControlFailure::Timeout(format!(
                                    "the engine did not answer the {what} command"
                                )));
                            }
                        }
                    }
                }
                let mut guard = self.stdout_rx.lock().await;
                let Some(stdout_rx) = guard.as_mut() else {
                    return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                        "the engine ended".to_string(),
                    )));
                };
                let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(timeout_s);
                loop {
                    let wait = deadline.saturating_duration_since(tokio::time::Instant::now());
                    match tokio::time::timeout(wait, stdout_rx.recv()).await {
                        Ok(Some(EngineLine::Other(text))) => {
                            let line = engine_line(&text);
                            let trimmed = line.trim();
                            if trimmed.starts_with(reply_prefix) {
                                return Ok(trimmed.to_string());
                            }
                            if let Some(message) = trimmed.strip_prefix(ERR_KEYWORD) {
                                let message = message.trim();
                                return Err(ControlFailure::Refused(
                                    if message.is_empty() {
                                        format!("the engine refused the {what} command")
                                    } else {
                                        message.to_string()
                                    },
                                ));
                            }
                        }
                        // The engine ended without answering: `_vram_command`'s `EngineDied("the engine ended")`.
                        Ok(Some(EngineLine::Eof)) | Ok(None) => {
                            return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                "the engine ended".to_string(),
                            )));
                        }
                        // INFO/READY/VIDEO are start-up lines; they do not appear here.
                        Ok(Some(_)) => continue,
                        Err(_) => {
                            if retire_on_timeout {
                                self.retire(&format!("the {what} command timed out")).await;
                                return Err(ControlFailure::Engine(ServerFailure::EngineDied(
                                    format!("the engine did not answer the {what} command"),
                                )));
                            }
                            return Err(ControlFailure::Timeout(format!(
                                "the engine did not answer the {what} command"
                            )));
                        }
                    }
                }
            })
        })
    }

    /// Python's `with self.sleep_lock:` (`process.py:300`): the lifecycle exchanges — sleep, wake,
    /// unload, close, discard — run one at a time. Python's lock is reentrant (discard takes it,
    /// then unload, then close each take it again); this port models that reentrancy with locked
    /// inner methods, so the lock itself is plain. A poisoned lock is Python's: the lock outlives
    /// any panic that held it.
    pub(super) fn sleep_guard(&self) -> std::sync::MutexGuard<'_, ()> {
        self.sleep_lock.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Python's `_kill_silent` (`process.py:848`): end the child and wait for it, ignoring a child
    /// already going or one that outlives the wait — `restart()`/`close()` handles one still
    /// exiting. The runtime crossing carries the child lock across the synchronous seam exactly as
    /// [`EngineFacts::alive`] does.
    pub(super) fn kill_silent(&self) {
        self.block_on_server(|runtime| {
            runtime.block_on(async {
                let should_wait = {
                    let mut guard = self.child.lock().await;
                    if let Some(child) = guard.as_mut() {
                        let _ = child.start_kill();
                        true
                    } else {
                        false
                    }
                };
                if should_wait {
                    let _ = wait_child_exited(&self.child, QUIT_TIMEOUT).await;
                }
            });
        });
    }
}

/// Parse the `key=value` figures off a control reply's words after its first, as Python's
/// `_vram_command` and `clear_cache` do: a whole-number value becomes a number, anything else stays
/// the string it is.
pub(super) fn reply_figures(line: &str) -> Map<String, Value> {
    let mut out = Map::new();
    for word in line.split_whitespace().skip(1) {
        if let Some((key, value)) = word.split_once('=') {
            out.insert(
                key.to_string(),
                match value.parse::<i64>() {
                    Ok(number) => Value::from(number),
                    Err(_) => Value::String(value.to_string()),
                },
            );
        }
    }
    out
}
