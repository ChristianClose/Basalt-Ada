#[allow(unused_imports)]
use super::*;

impl<T: CoreTokenizer + ControlSource + DetokSource> ServiceCore<T> {
    /// `_tok_s` in `serve/service_status.py`: tok/s over the last [`RATE_WINDOW_S`], summed over the
    /// parallel requests; 0.0 when idle. `now`: the clock the window is read at (Python's
    /// `time.time()`).
    pub fn tok_s(&self, now: f64) -> f64 {
        // Python's first snapshot: every running request's status and rate window.
        let many: Vec<(LiveStatus, Vec<(f64, i64)>)> = {
            let _guard = self.status_lock.lock().unwrap();
            self.live_reqs
                .iter()
                .map(|e| {
                    let st = e.status.lock().unwrap();
                    let rt = e.rate.lock().unwrap();
                    (
                        LiveStatus { busy: st.busy, first_token: st.first_token, generated: st.generated },
                        rt.iter().copied().collect(),
                    )
                })
                .collect()
        };
        if !many.is_empty() {
            return many.iter().map(|(st, rt)| rate_of(st, rt, now)).sum();
        }
        // Nothing runs in parallel: the service's own status and rate window.
        let (s, rate) = {
            let _guard = self.status_lock.lock().unwrap();
            let st = self.status.lock().unwrap();
            let rt = self.rate.lock().unwrap();
            (
                LiveStatus { busy: st.busy, first_token: st.first_token, generated: st.generated },
                rt.iter().copied().collect::<Vec<_>>(),
            )
        };
        rate_of(&s, &rate, now)
    }

    /// `_tok_s_mean` in `serve/service_status.py`: the mean tok/s since the first token, summed over
    /// the running requests (the service's own status when nothing runs in parallel). `now`: the
    /// clock the mean is taken at.
    pub fn tok_s_mean(&self, now: f64) -> f64 {
        let many = {
            let _guard = self.status_lock.lock().unwrap();
            if self.live_reqs.is_empty() {
                vec![self.status.lock().unwrap().clone()]
            } else {
                self.live_reqs.iter().map(|e| e.status.lock().unwrap().clone()).collect::<Vec<_>>()
            }
        };
        // Python's `s["generated"] / max(1e-6, time.time() - s["first_token"])` over the busy
        // requests with a first token; a request still reading contributes nothing.
        many.iter()
            .filter(|s| s.busy && s.first_token.is_some())
            .map(|s| (s.generated as f64) / (now - s.first_token.unwrap_or(now)).max(1e-6))
            .sum()
    }

    /// `_prefill_tok_s_mean` in `serve/service_status.py`: the engine-reported mean over newly read
    /// tokens, excluding the cached prefix, while a request is still reading its prompt; 0.0 once
    /// every running request has its first token. `None` when the engine has not stated one.
    pub fn prefill_tok_s_mean(&self) -> Option<f64> {
        let reading = {
            let _guard = self.status_lock.lock().unwrap();
            let many = if self.live_reqs.is_empty() {
                vec![self.status.lock().unwrap().clone()]
            } else {
                self.live_reqs.iter().map(|e| e.status.lock().unwrap().clone()).collect::<Vec<_>>()
            };
            many.iter().any(|s| s.busy && s.first_token.is_none())
        };
        if reading {
            self.engine.prefill_tok_s_mean()
        } else {
            Some(0.0)
        }
    }

    /// `slot_stats` in `serve/service_status.py`: request slots — how many exist, how many requests
    /// run in them, and how many wait for one. The engine-side figures (its slot count and its own
    /// admission queue) come through [`EngineFacts`](crate::service_core::EngineFacts); the
    /// arithmetic is [`slot_stats`]'s.
    pub fn slot_stats(&self) -> SlotStats {
        // Python's `int(getattr(self.engine, "batch", 0) or 0)`: a zero-slot engine still shows one.
        let total = self.engine.batch() as i64;
        let (running, queued) = {
            let _guard = self.status_lock.lock().unwrap();
            // Python's `len(self.live_reqs) if total else int(bool(self.status.get("busy")))`.
            let running = if total != 0 {
                self.live_reqs.len() as i64
            } else {
                i64::from(self.status.lock().unwrap().busy)
            };
            (running, self.status.lock().unwrap().queued)
        };
        // Python's `waiting = depth() if total and depth else 0`: the engine's own queue counts only
        // when it has slots and the figure.
        let waiting = if total != 0 { self.engine.queue_depth().unwrap_or(0) } else { 0 };
        slot_stats(total, running, queued, waiting)
    }

    /// `prompt_progress` in `serve/service_status.py`: llama.cpp's `prompt_progress` for the request
    /// this thread runs; `None` before the engine has said anything of the read (or when it has no
    /// such figures). `n_prompt` stands in for the total when only the cache is known.
    pub fn prompt_progress(&self, n_prompt: Option<i64>) -> Option<PromptProgressView> {
        // Python's `getattr(self.engine, "prompt_progress", None)`: the engine has no such callable.
        let state = self.engine.prompt_progress()?;
        prompt_progress_view(&state, n_prompt)
    }

    /// `run_state` in `serve/service_status.py`: what the model does now — its state and, while
    /// busy, the newest request's tokens and time and the model's rate. `now`: the clock the
    /// elapsed time and the rate window are read at (Python reads `time.time()` inside the method).
    pub fn run_state(&self, now: f64) -> Value {
        // Python's first snapshot, under the status lock: the service's own status, replaced by the
        // newest live request's status when requests run in parallel — the merge `{**s, **live}` of
        // one shape over the other reads as the live one. `decoding` is true while any live request
        // has its first token, so a reply generating in one slot reads as generating even though the
        // newest request still waits or reads its prompt.
        let (status, decoding) = {
            let _guard = self.status_lock.lock().unwrap();
            let decoding = self
                .live_reqs
                .iter()
                .any(|entry| entry.status.lock().unwrap().first_token.is_some());
            let status = match self.live_reqs.last() {
                Some(entry) => entry.status.lock().unwrap().clone(),
                None => self.status.lock().unwrap().clone(),
            };
            (status, decoding)
        };
        let busy = status.busy;
        // The state machine, read off the lock as Python reads `self.loading`, `loaded()` and the
        // engine's `asleep` outside its condition: a load in progress outranks everything, a busy
        // request with no first token and nothing decoding is reading, any other busy request is
        // generating, then an engine that is down or asleep, else idle.
        let state = if self.loading {
            "loading"
        } else if busy && status.first_token.is_none() && !decoding {
            "reading"
        } else if busy {
            "generating"
        } else if !self.loaded() {
            "unloaded"
        } else if self.engine.asleep() {
            "asleep"
        } else {
            "idle"
        };
        // Python's `s.get(...) if busy else None`: the request's figures read only while it runs,
        // and `elapsed_s` only once it has started (a zero `started` is Python's falsy).
        json!({
            "state": state,
            "prompt_tokens": if busy { json!(status.prompt_tokens) } else { Value::Null },
            "generated": if busy { json!(status.generated) } else { Value::Null },
            "elapsed_s": if busy && status.started != 0.0 {
                json!(py_round(now - status.started, 1))
            } else {
                Value::Null
            },
            "tok_s": if state == "generating" {
                json!(py_round(self.tok_s(now), 1))
            } else {
                Value::Null
            },
            "phase": if busy { json!(status.phase) } else { Value::Null },
            "prefill_tok_s_mean": if busy {
                self.engine.prefill_tok_s_mean().map_or(Value::Null, |mean| json!(mean))
            } else {
                Value::Null
            },
        })
    }

    /// `scheduler` in `serve/service_status.py`: the requests that run, wait for admission and sit
    /// preempted (their cells in RAM until the KV pool has room). The engine's own figures come
    /// through [`EngineFacts`](crate::service_core::EngineFacts); the arithmetic is [`scheduler`]'s.
    pub fn scheduler(&self) -> Scheduler {
        // Python's `info = getattr(self.engine, "info", {}) or {}`.
        let info = self.engine.info().unwrap_or_default();
        let base = self.slot_stats();
        // Python's `int(info.get("preempted") or 0)` / `int(info.get("preemptions") or 0)`.
        let preempted = fact_int(&info, "preempted");
        let preemptions = fact_int(&info, "preemptions");
        scheduler(base.active, base.queue_depth, preempted, preemptions)
    }
}
