#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The vision encoder's view of the engine (the IO half of `p4-engine-control`).
//
// Python's `EngineVision` calls `self.engine.encode_images` / `encode_video` on the `ProcessEngine`, and
// `Vision` reaches that encoder through the `VisionEngine` seam (`crate::vision`). This is the production
// implementation of that seam over the async `Engine`: write one `ENC`/`ENCM`/`ENCV` command and collect the
// engine's reply — the IO shell of `EngineControl._encode` (`process_control.py`).
//
// The `VisionEngine` trait is synchronous (its caller, `Vision::encode_pinned_batch`, is), while the engine's
// pipes are tokio-async, so each encode drives exactly one `block_on` around an async `encode_async`; the reply
// loop mirrors `engine_control::collect_encode_replies` and shares its `classify_encode_line`. The batch-slot
// control turn (`_take_control`), the `ended`/`silent_note` state on `_retire` and the cgroup `suspend` dance
// land with the code that owns them (`p4-engine-slots`, the wider `EngineControl` port, `suspend.py`).
//
// Nothing boxes an `Engine` as a `dyn VisionEngine` until the service pipeline wires `Vision` to the handler
// (`p4-router-service` / `p4-handler`), so this seam is not reachable yet; `Handle::current` assumes the caller
// runs on a runtime worker, which the async handler does.
// ---------------------------------------------------------------------------

#[allow(dead_code)] // TODO(p4-router-service): the handler attaches the engine to `Vision`.
impl Engine {
    /// Whether the engine process is still running (Python's `Engine.alive`).
    pub async fn alive(&self) -> bool {
        matches!(
            self.child.lock().await.as_mut().map(Child::try_wait),
            Some(Ok(None))
        )
    }

    /// One control line to the engine (Python's `EngineControl._send`): the whole line plus its newline in
    /// one write. A broken pipe here is the engine being gone.
    pub(super) async fn send_command(&self, text: &str) -> Result<(), String> {
        let mut guard = self.stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            return Err("the engine is not running".to_string());
        };
        let payload = format!("{text}\n");
        if let Err(error) = stdin.write_all(payload.as_bytes()).await {
            return Err(format!("could not write the command to the engine: {error}"));
        }
        if let Err(error) = stdin.flush().await {
            return Err(format!("could not flush the engine pipe: {error}"));
        }
        Ok(())
    }

    /// Retire a wedged engine (Python's `EngineControl._retire`, `process_control.py:444`): the
    /// engine is over, and a live child that carries no death note yet takes this reason as it —
    /// retirement is the cause. The child is ended now, so a late reply cannot leave the command
    /// stream half-read.
    pub(super) async fn retire(&self, why: &str) {
        self.ended.store(true, Ordering::SeqCst);
        let should_wait = {
            let mut guard = self.child.lock().await;
            if let Some(child) = guard.as_mut() {
                if matches!(child.try_wait(), Ok(None)) {
                    // Python: `not self.silent_note` — a death note already recorded stands.
                    {
                        let mut note = self.silent_note.lock().unwrap_or_else(|e| e.into_inner());
                        if note.is_none() {
                            *note = Some(format!("{why}; the engine was retired"));
                        }
                    }
                    let _ = child.start_kill();
                    true
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_wait {
            let _ = wait_child_exited(&self.child, QUIT_TIMEOUT).await;
        }
    }

    /// The child's PID without the runtime crossing the sync `pid()` carries — for the lifecycle
    /// exchanges that already run inside a `block_on`.
    pub(super) async fn child_pid(&self) -> Option<u32> {
        self.child.lock().await.as_ref().and_then(Child::id)
    }

    /// One signal to the child (Python's `proc.terminate()` / `proc.kill()`). A child already gone
    /// reads the signal as a no-op, as Python's `except OSError: pass` guard does.
    #[cfg(unix)]
    pub(super) async fn signal_child(&self, signal: libc::c_int) {
        if let Some(pid) = self.child.lock().await.as_ref().and_then(Child::id) {
            unsafe { libc::kill(pid as i32, signal) };
        }
    }

    #[cfg(not(unix))]
    pub(super) async fn signal_child(&self, _signal: i32) {
        if let Some(child) = self.child.lock().await.as_mut() {
            let _ = child.start_kill();
        }
    }

    /// Wait up to `budget` for the child to exit; the result is Python's `proc.poll() is not None`
    /// after the wait — true when the child exited (or had).
    pub(super) async fn wait_exited(&self, budget: Duration) -> bool {
        wait_child_exited(&self.child, budget).await
    }

    /// Python's `Engine._close` under the sleep lock (`process.py:875`): end the engine — QUIT,
    /// then terminate, then kill, 20 s each (Python's `QUIT_S`; its `QUIT_DISK_S` variant waits on
    /// the engine's arguments, which this engine does not retain yet) — and `EngineStuck` if it
    /// still runs. Runs inside the caller's runtime crossing, so every child exchange here is
    /// plain async — no nested crossing.
    pub(super) async fn close_locked(&self) -> Result<(), String> {
        // Python: `proc = self.proc; if proc is None: return` — an engine already closed (its
        // `ended` flag stands in for Python's cleared `proc`) has no child left to end.
        if self.ended.load(Ordering::SeqCst) {
            return Ok(());
        }
        // Python: `if self.asleep: self.asleep = False;
        //          if suspend.resume(proc.pid) is not None: proc.kill(); proc.wait(20)` — its GPU
        // state back first: QUIT runs CUDA calls, and an engine that cannot be restored cannot
        // answer QUIT either, so it is killed where it sleeps (best effort, as Python's).
        if self.asleep.swap(false, Ordering::SeqCst)
            && suspend::resume(self.child_pid().await.unwrap_or(0) as i32).is_some()
        {
            #[cfg(unix)]
            let sig = libc::SIGKILL;
            #[cfg(not(unix))]
            let sig = 9;
            self.signal_child(sig).await;
            let _ = self.wait_exited(QUIT_TIMEOUT).await;
        }
        // Python: `exited = proc.poll() is not None` — an engine that already ended skips the QUIT.
        if !matches!(
            self.child.lock().await.as_mut().map(Child::try_wait),
            Some(Ok(None))
        ) {
            self.ended.store(true, Ordering::SeqCst);
            return Ok(());
        }
        // Python: `with wlock: stdin.write("QUIT\n"); stdin.flush(); stdin.close()`, then
        // `proc.wait(timeout=self.quit_s)` — the engine must see EOF before shutdown. A pipe that
        // will not take the QUIT is the engine being gone: the except path terminates it.
        let pipe_broke = {
            let mut guard = self.stdin.lock().await;
            match guard.as_mut() {
                Some(stdin) => {
                    stdin.write_all(QUIT_COMMAND.as_bytes()).await.is_err()
                        || stdin.flush().await.is_err()
                        || stdin.shutdown().await.is_err()
                }
                None => true,
            }
        };
        // Python: `except (OSError, ValueError, TimeoutExpired): proc.terminate();
        //         proc.wait(timeout=20)` — an engine that ignores QUIT is terminated first;
        // kill is the last resort.
        if pipe_broke || !self.wait_exited(QUIT_TIMEOUT).await {
            #[cfg(unix)]
            let term = libc::SIGTERM;
            #[cfg(not(unix))]
            let term = 15;
            self.signal_child(term).await;
            // Python: the terminate wait can time out too — the outer except then kills.
            if !self.wait_exited(QUIT_TIMEOUT).await {
                // Python: `except (TimeoutExpired, OSError): proc.kill(); proc.wait(20)` — the
                // last resort, and best effort: a child still unreleasable is not this call's.
                #[cfg(unix)]
                let kill = libc::SIGKILL;
                #[cfg(not(unix))]
                let kill = 9;
                self.signal_child(kill).await;
                let _ = self.wait_exited(QUIT_TIMEOUT).await;
            }
        }
        // Python: `finally: ... if exited: self._run.release(stdin_closed); self.proc = None;
        //          self.ended = True; progress/last/conversation reset`. The run's queues and the
        // progress figures land with the line routing and the live progress reads; `proc = None`
        // is this engine's `ended` flag — a closed engine answers no further command.
        let exited = !matches!(
            self.child.lock().await.as_mut().map(Child::try_wait),
            Some(Ok(None))
        );
        if exited {
            self.ended.store(true, Ordering::SeqCst);
            *self.stdin.lock().await = None;
            *self.stdout_rx.lock().await = None;
        }
        // Python: `if not exited and self.proc is proc:
        //          raise EngineStuck("the engine is still releasing GPU/RAM; ...")`.
        if !exited {
            return Err(
                "the engine is still releasing GPU/RAM; retry unloading after it exits".to_string()
            );
        }
        Ok(())
    }

    /// One `ENC`/`ENCM`/`ENCV` round trip (the IO shell of Python's `EngineControl._encode`): the alive check,
    /// the one command write, then the reply loop over the engine's output.
    pub(super) async fn encode_async(
        &self,
        command: &str,
        replies: usize,
        what: &str,
        timeout: f64,
    ) -> EncodeOutcome {
        // Python: `if not self.alive(): raise EngineDied("the engine is not running")`.
        if !self.alive().await {
            return EncodeOutcome::Died("the engine is not running".to_string());
        }
        // A broken pipe on the write is the engine being gone; `_encode` lets it through without retiring —
        // only the reply loop's timeouts retire the child.
        if let Err(error) = self.send_command(command).await {
            return EncodeOutcome::Died(error);
        }
        let deadline = monotonic_secs() + timeout;
        let mut got: Vec<String> = Vec::with_capacity(replies);
        // This encode owns the reply stream for its whole duration, as a request's read loop does.
        let mut guard = self.stdout_rx.lock().await;
        let Some(stdout_rx) = guard.as_mut() else {
            return EncodeOutcome::Died("the engine is not running".to_string());
        };
        while got.len() < replies {
            let wait = (deadline - monotonic_secs()).max(ENC_WAIT_FLOOR_S);
            let line = match tokio::time::timeout(Duration::from_secs_f64(wait), stdout_rx.recv())
                .await
            {
                Ok(Some(EngineLine::Other(text))) => text,
                Ok(Some(EngineLine::Eof)) | Ok(None) => {
                    return EncodeOutcome::Died("the engine ended".to_string());
                }
                // INFO/READY/VIDEO are start-up lines; they do not appear mid-encode.
                Ok(Some(_)) => continue,
                Err(_) => {
                    self.retire(&format!("the {what} command timed out")).await;
                    return EncodeOutcome::Died(format!(
                        "the engine did not answer the {what} command"
                    ));
                }
            };
            match classify_encode_line(&line) {
                EncodeLine::Refusal(reason) => {
                    return EncodeOutcome::Refused(format!("the {what} could not be read: {reason}"));
                }
                EncodeLine::Answer(payload) => got.push(format!("OK {payload}")),
                EncodeLine::Noise => {
                    if monotonic_secs() > deadline {
                        self.retire(&format!("the {what} command timed out")).await;
                        return EncodeOutcome::Died(format!(
                            "the engine did not answer the {what} command"
                        ));
                    }
                }
            }
        }
        EncodeOutcome::Replied(got)
    }
}

impl VisionEngine for Engine {
    fn encode_images(
        &mut self,
        jobs: &[(PathBuf, PathBuf)],
        register: bool,
    ) -> Result<Vec<String>, String> {
        let command = encode_images_command(jobs, register)?;
        let outcome = self.block_on_server(|runtime| {
            runtime.block_on(self.encode_async(&command, jobs.len(), "image", ENC_TIMEOUT_S))
        });
        match outcome {
            EncodeOutcome::Replied(lines) => Ok(lines),
            EncodeOutcome::Refused(message) | EncodeOutcome::Died(message) => Err(message),
        }
    }

    fn encode_video(&mut self, video: &Path, out: &Path, words: &str) -> Result<String, String> {
        let command = encode_video_command(video, out, words)?;
        let outcome = self.block_on_server(|runtime| {
            runtime.block_on(self.encode_async(&command, 1, "video", ENC_TIMEOUT_S))
        });
        match outcome {
            EncodeOutcome::Replied(mut lines) => lines
                .pop()
                .ok_or_else(|| "the engine answered no video".to_string()),
            EncodeOutcome::Refused(message) | EncodeOutcome::Died(message) => Err(message),
        }
    }

    /// Whether the engine registers media handles, its `info["media_cache"] == 1` (Python's
    /// `EngineVision.registers_media`). The INFO facts arrive as strings here, so the value is compared
    /// numerically, matching Python's `info_facts`, which stores integers as integers.
    fn registers_media(&self) -> bool {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("media_cache")
            .and_then(|value| value.parse::<i64>().ok())
            == Some(1)
    }

    /// The engine's video capability from its start lines (Python's `EngineVision.video_state`).
    fn video_state(&self) -> Option<String> {
        self.info
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get("video")
            .cloned()
    }
}

/// Drive one request: write the payload, then read the engine's lines until it reports DONE or ERR.
///
/// Holds [`Engine::request_lock`] for the whole exchange, which is what serializes concurrent requests.
/// stdin is locked only for the brief payload write, so [`Engine::stop`] and shutdown stay reachable while
/// the read loop runs. The sender is the request's event channel; a send failure means the handler went
/// away (the client left), and the exchange ends without touching the engine further.
#[allow(dead_code)] // old direct-engine path, replaced by the prepare/run seams; regression tests still exercise it.
pub(super) async fn run_request(engine: &Engine, payload: &str, sender: mpsc::UnboundedSender<GenEvent>) {
    let _request_guard = engine.request_lock.lock().await;

    {
        let mut guard = engine.stdin.lock().await;
        let Some(stdin) = guard.as_mut() else {
            let _ = sender.send(GenEvent::Err("the engine is not running".to_string()));
            return;
        };
        if let Err(error) = stdin.write_all(payload.as_bytes()).await {
            let _ = sender.send(GenEvent::Err(format!(
                "could not write the request to the engine: {error}"
            )));
            return;
        }
        if let Err(error) = stdin.flush().await {
            let _ = sender.send(GenEvent::Err(format!(
                "could not flush the engine pipe: {error}"
            )));
            return;
        }
    }

    // A batched engine gives its stdout a single owner: `feed_run_batched` (spawned by `batch_run`)
    // locks `stdout_rx` for the engine's whole life and routes every line into the shared run's
    // queues — the control lines into the run's `lines` queue. This request reads its reply off that
    // queue instead of `stdout_rx`; it holds `request_lock` for the whole exchange, so it is the only
    // reader on the shared queue, exactly as a solo request is the only reader on stdout. A solo
    // engine (no batch slots) has no lifetime reader, so it reads `stdout_rx` directly, below.
    if engine.batch() > 0 {
        let run = engine.batch_run();
        let lines = Arc::clone(run.lines());
        let engine = engine.clone();
        // The run's queue is a blocking Condvar queue (Python's `queue.Queue`): read it on this
        // worker, declared blocking, the way the service pipeline's blocking bridge does. The
        // lifetime reader wakes a blocked `get` the moment it routes the reply in.
        tokio::task::block_in_place(move || {
            // Set once the client leaves mid-generation: STOP the engine and drain it to DONE instead
            // of abandoning the generation (Python's `gen.close()`), so the next request does not have
            // to wait for the tokens nobody is reading anymore.
            let mut client_gone = false;
            loop {
                match lines.get() {
                    QueueItem::Line(line) => {
                        if let Some(token) = line.strip_prefix(TOKEN_PREFIX) {
                            match token.trim().parse::<u32>() {
                                Ok(id) => {
                                    if client_gone {
                                        continue; // draining an abandoned generation: drop the token
                                    }
                                    if sender.send(GenEvent::Token(id)).is_err() {
                                        // The client left mid-generation. Mirror Python's `gen.close()`:
                                        // STOP the engine and drain it to DONE before releasing the
                                        // locks, so the next request does not wait for the abandoned
                                        // generation.
                                        client_gone = true;
                                        tokio::runtime::Handle::current().block_on(engine.stop());
                                    }
                                }
                                Err(_) => {
                                    let _ = sender
                                        .send(GenEvent::Err(format!("malformed token line: {line}")));
                                    return;
                                }
                            }
                        } else if line == DONE_KEYWORD || line.starts_with(&format!("{DONE_KEYWORD} ")) {
                            let _ = sender.send(GenEvent::Done(parse_done(&line)));
                            return;
                        } else if let Some(message) = line.strip_prefix(ERR_KEYWORD) {
                            let _ = sender.send(GenEvent::Err(message.trim().to_string()));
                            return;
                        }
                        // `PT`/`PP`/`PL`/`RESUME`/`P` lines carry progress and cache figures that M1
                        // does not use yet.
                    }
                    // The wake sentinel carries no line: re-check and keep waiting.
                    QueueItem::Wake => continue,
                    QueueItem::Eof => {
                        let _ = sender.send(GenEvent::Err(
                            "the engine closed its output mid-request".to_string(),
                        ));
                        return;
                    }
                }
            }
        });
        return;
    }

    // A solo engine: no lifetime reader, so this request reads the engine's stdout directly.
    // This request already holds `request_lock`, so nothing else reads the engine's stdout.
    let mut guard = engine.stdout_rx.lock().await;
    let Some(stdout_rx) = guard.as_mut() else {
        let _ = sender.send(GenEvent::Err("the engine is not running".to_string()));
        return;
    };
    // Set once the client leaves mid-generation: STOP the engine and drain it to DONE instead of
    // abandoning the generation (Python's `gen.close()`), so the next request does not have to
    // wait for the tokens nobody is reading anymore.
    let mut client_gone = false;
    loop {
        let line = match stdout_rx.recv().await {
            Some(EngineLine::Other(text)) => text,
            Some(EngineLine::Eof) | None => {
                let _ = sender.send(GenEvent::Err(
                    "the engine closed its output mid-request".to_string(),
                ));
                return;
            }
            // INFO/READY/VIDEO do not appear mid-request; ignore anything stray rather than fail.
            Some(_) => continue,
        };

        if let Some(token) = line.strip_prefix(TOKEN_PREFIX) {
            match token.trim().parse::<u32>() {
                Ok(id) => {
                    if client_gone {
                        continue; // draining an abandoned generation: drop the token
                    }
                    if sender.send(GenEvent::Token(id)).is_err() {
                        // The client left mid-generation. Mirror Python's `gen.close()`: STOP the
                        // engine and drain it to DONE before releasing the locks, so the next
                        // request does not wait for the abandoned generation.
                        client_gone = true;
                        engine.stop().await;
                    }
                }
                Err(_) => {
                    let _ = sender.send(GenEvent::Err(format!("malformed token line: {line}")));
                    return;
                }
            }
        } else if line == DONE_KEYWORD || line.starts_with(&format!("{DONE_KEYWORD} ")) {
            let _ = sender.send(GenEvent::Done(parse_done(&line)));
            return;
        } else if let Some(message) = line.strip_prefix(ERR_KEYWORD) {
            let _ = sender.send(GenEvent::Err(message.trim().to_string()));
            return;
        }
        // `PT`/`PP`/`PL`/`RESUME`/`P` lines carry progress and cache figures that M1 does not use yet.
    }
}
