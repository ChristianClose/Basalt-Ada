#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The monitor
// ---------------------------------------------------------------------------

thread_local! {
    // Python's `threading.local()`: each thread's current record, per monitor. Keyed by the
    // monitor's address so two monitors on one thread keep separate records.
    static TRACE: RefCell<Vec<(usize, Option<RecordHandle>)>> = const { RefCell::new(Vec::new()) };
}

pub struct Monitor {
    pub(super) host: Arc<dyn MonitorHost>,
    /// Python's `svc.status_lock`: the critical section guarding `records` and, through
    /// `with_lock`, shared with the service's own status.
    pub(super) lock: Arc<Mutex<()>>,
    /// Python's module `CHARS`, per instance so the suite can vary it.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps each recorded field.
    pub(super) chars: usize,
    /// Guarded by `lock`, as Python's deque under `svc.status_lock`. A `Mutex` (not `RefCell`) so
    /// the monitor is `Sync` and can be shared across the threads the suite exercises.
    pub(super) records: Mutex<VecDeque<RecordHandle>>,
}

use std::collections::VecDeque;

impl Monitor {
    pub fn new(host: Arc<dyn MonitorHost>) -> Self {
        Self::with_lock(host, Arc::new(Mutex::new(())))
    }

    /// A monitor sharing an existing lock, as Python's `Monitor.__init__` takes `svc.status_lock`.
    pub fn with_lock(host: Arc<dyn MonitorHost>, lock: Arc<Mutex<()>>) -> Self {
        Monitor {
            host,
            lock,
            chars: CHARS,
            records: Mutex::new(VecDeque::new()),
        }
    }

    /// A monitor whose per-field bound is `chars`, standing in for Python's
    /// `patch("serve.monitor.CHARS", …)`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this constructor varies its per-field cap.
    pub fn with_chars(host: Arc<dyn MonitorHost>, chars: usize) -> Self {
        Monitor {
            host,
            lock: Arc::new(Mutex::new(())),
            chars,
            records: Mutex::new(VecDeque::new()),
        }
    }

    /// The shared critical section, for a caller that holds it across a fold (Python's
    /// `with mon.lock:`).
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; callers fold a request across this lock.
    pub fn lock(&self) -> MutexGuard<'_, ()> {
        self.lock.lock().unwrap()
    }

    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this reads the thread's current record.
    pub(super) fn trace_get(&self) -> Option<RecordHandle> {
        let key = self as *const Monitor as usize;
        TRACE.with(|t| {
            t.borrow()
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, h)| h.clone())
        })
    }

    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this sets the thread's current record.
    pub(super) fn trace_set(&self, record: Option<RecordHandle>) {
        let key = self as *const Monitor as usize;
        TRACE.with(|t| {
            let mut t = t.borrow_mut();
            match t.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = record,
                None => t.push((key, record)),
            }
        });
    }

    // ------------------------------------------------------------------ lifecycle

    /// Start recording this request; the record the capture and the reply fold into.
    #[allow(dead_code)] // staged: the request path begins its record here once the service wiring lands.
    pub fn begin(&self, path: &str, req: &Value) -> RecordHandle {
        let raw = serde_json::to_string_pretty(req).unwrap_or_else(|_| py_str(req));
        let (input, input_truncated) = truncate(&raw, self.chars);
        let req_obj = req.as_object();
        let response_format = req_obj
            .and_then(|o| o.get("response_format"))
            .and_then(Value::as_object)
            .and_then(|f| f.get("type"))
            .filter(|v| truthy(v))
            .map(py_str);
        let model = req_obj
            .and_then(|o| o.get("model"))
            .filter(|v| truthy(v))
            .map(py_str)
            .unwrap_or_else(|| self.host.model());
        let stream = req_obj
            .and_then(|o| o.get("stream"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let id: String = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
        let record = Record {
            id,
            path: path.to_string(),
            model,
            started_at: epoch_secs(),
            finished_at: None,
            state: "queued".to_string(),
            stream,
            response_format,
            input,
            input_truncated,
            output: String::new(),
            output_truncated: false,
            reasoning: String::new(),
            reasoning_truncated: false,
            response: String::new(),
            response_truncated: false,
            tools: offered(req_obj.and_then(|o| o.get("tools")).unwrap_or(&Value::Null)),
            tool_calls: Vec::new(),
            tool_calls_truncated: false,
            error: None,
            http_status: None,
            usage: json!({}),
            timings: json!({}),
            wallclock_s: None,
            first_token_s: None,
            clock: Instant::now(),
            cleared: false,
            bufs: Some(Bufs {
                output: TextBuf::new("", self.chars),
                reasoning: TextBuf::new("", self.chars),
                calls: Vec::new(),
            }),
            slots: IndexMap::new(),
        };
        let handle: RecordHandle = Arc::new(Mutex::new(record));
        {
            let _g = self.lock.lock().unwrap();
            let mut records = self.records.lock().unwrap();
            records.push_back(handle.clone());
            while records.len() > RECORDS {
                records.pop_front();
            }
        }
        self.trace_set(Some(handle.clone()));
        handle
    }

    /// Forget the finished requests; those still running stay until they finish. Returns how many
    /// remain.
    pub fn clear(&self) -> usize {
        let _g = self.lock.lock().unwrap();
        let mut records = self.records.lock().unwrap();
        let mut running: Vec<RecordHandle> = Vec::new();
        for record in records.iter() {
            if record.lock().unwrap().finished_at.is_none() {
                record.lock().unwrap().cleared = true; // finish() drops it
                running.push(record.clone());
            }
        }
        records.clear();
        let remaining = running.len();
        records.extend(running);
        remaining
    }

    /// Close this request's record; safe to call more than once.
    #[allow(dead_code)] // staged: the request path finishes its record here once the service wiring lands.
    pub fn finish(&self) {
        let record = match self.trace_get() {
            Some(r) => r,
            None => return,
        };
        let _g = self.lock.lock().unwrap();
        let mut records = self.records.lock().unwrap();
        {
            let mut rec = record.lock().unwrap();
            flush(&mut rec, true);
        }
        {
            // Match by identity (Python's `record in self.records`); re-locking the record here would
            // deadlock, its mutex is not reentrant and `record` is already in hand.
            let cleared = record.lock().unwrap().cleared;
            if cleared {
                if let Some(pos) = records.iter().position(|r| Arc::ptr_eq(r, &record)) {
                    records.remove(pos);
                }
            }
        }
        {
            let mut rec = record.lock().unwrap();
            if rec.finished_at.is_none() {
                rec.finished_at = Some(epoch_secs());
                rec.wallclock_s = Some(round3(rec.clock.elapsed().as_secs_f64()));
                if rec.http_status.is_none() && rec.state != "error" {
                    rec.http_status = Some(200); // SSE replies never go through _json
                }
                if rec.state != "error" {
                    rec.state = "completed".to_string();
                }
                if rec.timings.as_object().map_or(false, |o| o.is_empty()) {
                    if let Some(last) = self.host.last_timings() {
                        if last.is_object() {
                            rec.timings = last;
                        }
                    }
                }
            }
        }
        self.trace_set(None);
    }

    // ------------------------------------------------------------------ capture

    /// Yield the API's chunks unchanged while recording them; `api` is "openai", "anthropic" or
    /// "responses".
    #[allow(dead_code)] // staged: the streaming path captures its deltas here once the service wiring lands.
    pub fn capture<'a, I: IntoIterator<Item = Value> + 'a>(
        &'a self,
        items: I,
        api: &'a str,
    ) -> Capture<'a> {
        let record = self.trace_get();
        Capture {
            mon: self,
            api,
            items: Box::new(items.into_iter()),
            record,
            finished: false,
        }
    }

    /// Fold one tool-call fragment into the record's call for `slot` (the API's index or item id).
    /// The caller holds the lock, as Python's `_call` expects.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records a tool call.
    pub fn call(
        &self,
        record: &RecordHandle,
        slot: SlotKey,
        call_id: Option<&str>,
        name: Option<&str>,
        arguments: &str,
        whole: bool,
    ) {
        let mut rec = record.lock().unwrap();
        self.call_inner(&mut rec, slot, call_id, name, arguments, whole);
    }

    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this folds a tool-call fragment.
    pub(super) fn call_inner(
        &self,
        rec: &mut Record,
        slot: SlotKey,
        call_id: Option<&str>,
        name: Option<&str>,
        arguments: &str,
        whole: bool,
    ) {
        let existing = rec.slots.get(&slot).copied();
        let idx = match existing {
            None => {
                if rec.tool_calls.len() >= TOOL_CALLS {
                    return;
                }
                if rec.bufs.is_none() {
                    let (output, reasoning) = (rec.output.clone(), rec.reasoning.clone());
                    let calls = rec.tool_calls.clone();
                    rec.bufs = Some(Bufs::new(self.chars, &output, &reasoning, &calls));
                }
                rec.tool_calls.push(CallEntry {
                    id: String::new(),
                    name: String::new(),
                    arguments: String::new(),
                });
                rec.bufs
                    .as_mut()
                    .unwrap()
                    .calls
                    .push(TextBuf::new("", self.chars));
                let idx = rec.tool_calls.len() - 1;
                rec.slots.insert(slot, idx);
                idx
            }
            Some(idx) => idx,
        };
        if let Some(cid) = call_id {
            if !cid.is_empty() {
                rec.tool_calls[idx].id = cid.to_string();
            }
        }
        if let Some(n) = name {
            if !n.is_empty() {
                rec.tool_calls[idx].name = n.to_string();
            }
        }
        if !arguments.is_empty() {
            let cut = if whole {
                let (text, cut) = rec.bufs.as_mut().unwrap().calls[idx].reset(arguments);
                rec.tool_calls[idx].arguments = text;
                cut
            } else {
                rec.bufs.as_mut().unwrap().calls[idx].append(arguments)
            };
            if cut {
                rec.tool_calls_truncated = true;
            }
        }
    }
}
