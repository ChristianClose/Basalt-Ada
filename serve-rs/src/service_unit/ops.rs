#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource + crate::prompt::PromptTokenizer + 'static> ServiceUnit<T> {
    pub(super) fn unit_run_raw(
        &self,
        args: RawRunArgs,
        emit: &mut dyn FnMut(RawItem) -> ServiceFlow,
    ) -> Result<(), SoloFailure> {
        // Python's `RawRoutes._completions` / `_kobold_generate` answer budget: an unset cap (`<= 0`)
        // fills the rest of the context, read off the engine the way the handler reads
        // `svc.engine.max_context` / `known_ctx`, and the cap is clipped to the room the context leaves
        // when it is unset or the server clamps (`svc.fit_max_tokens`).
        let (max_new, clip, tok) = {
            let core = self.core.lock().unwrap();
            let mut max_new = args.max_tokens;
            let unset = max_new <= 0;
            let mut ctx = core.engine.max_context();
            if ctx == 0 {
                ctx = core.engine.known_ctx();
            }
            if unset {
                max_new = if ctx > 0 {
                    (ctx as i64 - crate::errors::CTX_SLACK).max(0)
                } else {
                    4096
                };
            }
            let clip = unset || core.fit_max_tokens;
            (max_new, clip, core.tok.clone())
        };
        // Python's `PromptText(tok, prompt + suffix if suffix else prompt, (), tail=suffix or "",
        // clip=...)`: the raw prompt as the text, the suffix as the tail the engine reads after it.
        let text = if args.suffix.is_empty() {
            args.prompt.clone()
        } else {
            format!("{}{}", args.prompt, args.suffix)
        };
        let mut prompt_text = PromptText::new(
            Box::new(tok),
            text,
            Vec::new(),
            args.suffix.clone(),
            clip,
            Vec::new(),
        );
        prompt_text.max_new = Some(max_new);
        let req = crate::service_raw::RawRequest {
            ids: ReqPrompt::Text(&mut prompt_text),
            max_new,
            sampling: Some(&args.sampling),
            cancel: &args.cancel,
            session: args.session.as_deref(),
            // The live-request handle (Python's `live=self.live`) the handler registered; a raw run
            // without one still runs, it just updates no live entry.
            live: args.live,
            pin_session: args.pin_session,
        };

        // ── The phased raw run (hang suspect 2's fix): the core's mutex is held only for the
        // phases that write its plain fields — the setup, the admission and the settle. The two
        // blocking phases run without it: the turn wait (`wait_turn_shared`) and the engine
        // generation (`RawRun::generate`). A status reader therefore never queues behind a
        // running generation, and — the subtlety the naive release-around-the-generation would
        // miss — a second request's turn wait can poll the FIFO while a first request generates,
        // instead of holding the mutex the first request's settle needs to give the turn back.
        let mut run = match self.core.lock().unwrap().run_raw_begin(req) {
            Ok(run) => run,
            Err(e) => return Err(e),
        };

        // The turn wait, without the lock: the Cancelled/Closed exits' `unqueue` re-locks the
        // core briefly through this closure.
        let core = Arc::clone(&self.core);
        let turn = run.wait_turn_shared(&mut |key: usize| core.lock().unwrap().unqueue(key));
        match turn {
            TurnWait::Acquired(guard) => run.adopt_turn(guard),
            TurnWait::Cancelled => {
                // Cancelled while queued: a minimal cancel-done, no settle (service_raw.py:60-66).
                let _ = emit(RawItem::Done(run.cancelled_done()));
                // The outer `finally` (service_raw.py:251-253) unlinks on every exit path.
                run.unlink_emb();
                return Ok(());
            }
            TurnWait::Closed => {
                // The consumer closed us at a ping: unqueued, the request ends (GeneratorExit).
                run.unlink_emb();
                return Ok(());
            }
        }

        // The admission (dequeue + ensure_loaded + the status registration), under the lock.
        self.core.lock().unwrap().run_raw_admit(&mut run);

        // The generation, without the lock: status readers run while it blocks.
        let gen = run.generate(emit);

        // The settle, under the lock; the turn is given back there, after the settle has mirrored
        // into the shared status, so the next request's registration lands after this one's.
        let settle = self.core.lock().unwrap().run_raw_settle(&mut run, gen);
        // The consumer left: wind down without emitting Done (service_raw.py:226-228).
        if settle.disconnected {
            return Ok(());
        }
        if let Some(e) = settle.body_err {
            return Err(e);
        }
        run.emit_tail(emit);
        Ok(())
    }

    /// Phased `load()` over `ServiceCore`: acquires `fifo` and runs `run_ensure_loaded_body`
    /// without holding `core.lock()`, so `/health`, `/status`, `/metrics`, and `load_progress`
    /// never stall behind a 30-90s model load.
    pub(super) fn unit_load(&self) -> Result<(), ServerFailure> {
        let fifo = {
            let mut core = self.core.lock().unwrap();
            core.last_request_at = Some(crate::service_core::now());
            if core.external_sleep {
                return Err(ServerFailure::GpuBusy(
                    "the model was put to sleep externally; POST /wake before using it".into(),
                ));
            }
            if let Some(e) = &core.boot_error {
                return Err(ServerFailure::EngineStartError {
                    message: e.message().to_string(),
                    log: e.log().map(str::to_string),
                    shown: e.shown(),
                });
            }
            if !core.external_sleep
                && core.loaded()
                && !core.vision_down()
                && !core.engine.asleep()
            {
                return Ok(());
            }
            Arc::clone(&core.fifo)
        };
        if !fifo.acquire_timeout(LOAD_FIFO_TIMEOUT) {
            return Err(ServerFailure::QueueTimeout("waiting for the model's turn".into()));
        }
        let out = self.unit_ensure_loaded_with_fifo_held();
        fifo.release();
        out
    }

    /// Runs `ensure_loaded` without holding `core.lock()`, assuming `core.fifo` is already held
    /// by the caller (e.g., `unit_load` or `PrepareCtx::encode_items` / `prompt_ids_with`).
    pub(super) fn unit_ensure_loaded_with_fifo_held(&self) -> Result<(), ServerFailure> {
        let (kind, snap, on_loaded, early) = {
            let mut core = self.core.lock().unwrap();
            if core.external_sleep {
                (
                    LoadKind::Weights,
                    None,
                    None,
                    Some(Err(ServerFailure::GpuBusy(
                        "the model was put to sleep externally; POST /wake before using it".into(),
                    ))),
                )
            } else if let Some(e) = &core.boot_error {
                (
                    LoadKind::Weights,
                    None,
                    None,
                    Some(Err(ServerFailure::EngineStartError {
                        message: e.message().to_string(),
                        log: e.log().map(str::to_string),
                        shown: e.shown(),
                    })),
                )
            } else if core.loaded() && !vision_down_of(core.vision.as_ref()) && !core.engine.asleep() {
                (LoadKind::Weights, None, None, Some(Ok(())))
            } else {
                let kind = if core.engine.asleep() {
                    LoadKind::Wake
                } else {
                    LoadKind::Weights
                };
                core.set_load_state(true, kind);
                (kind, Some(core.load_snapshot()), core.on_loaded.clone(), None)
            }
        };
        if let Some(res) = early {
            return res;
        }
        let snap = snap.expect("load snapshot");
        let out = run_ensure_loaded_body(&snap);
        {
            let mut core = self.core.lock().unwrap();
            core.set_load_state(false, kind);
            match &out {
                Ok(()) => {
                    core.last_request_at = Some(crate::service_core::now());
                }
                Err(e) => {
                    if core.booting {
                        let kept = match e {
                            ServerFailure::EngineStartError { .. } => e.clone(),
                            other => ServerFailure::EngineStartError {
                                message: other.message().to_string(),
                                log: None,
                                shown: false,
                            },
                        };
                        core.boot_error = Some(kept);
                    }
                }
            }
        }
        if out.is_ok() {
            if let Some(f) = on_loaded {
                f();
            }
        }
        out
    }

    pub(super) fn unit_prepare(&self, args: &ChatPrepareArgs) -> Result<ChatPrepared, PrepareFailure> {
        let ctx = self.core.lock().unwrap().prepare_ctx();
        ctx.prepare_with(args, &mut || self.unit_ensure_loaded_with_fifo_held())
    }

    pub(super) fn unit_count_tokens(&self, req: &Value) -> Result<usize, String> {
        let ctx = self.core.lock().unwrap().prepare_ctx();
        ctx.count_tokens_with(req, &mut || self.unit_ensure_loaded_with_fifo_held())
    }

    pub(super) fn unit_apply_template(&self, req: &Value) -> Result<String, String> {
        let ctx = self.core.lock().unwrap().prepare_ctx();
        ctx.apply_template(req)
    }
}
