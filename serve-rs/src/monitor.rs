//! API request monitor: the recent calls' input, output, reasoning and raw response.
//!
//! Mirrors `serve/monitor.py`. Always on, within [`RECORDS`] per model. Self-contained on purpose:
//! the hooks in the handler and the service are one call each, so a server update touches at most
//! those few lines. The page lives at /api-monitor, data at /api/monitor.
//!
//! The [`MonitorHost`] seam replaces Python's `svc`: the monitor touches only the model name, the
//! live-request count and the service's last timings. `Monitor::with_lock` lets the service share
//! its status lock so the monitor's records and the service's status stay mutually exclusive, as
//! Python's `svc.status_lock` does.
//!
//! Deviations from the Python:
//! - Anthropic stream items are Python `(name, data)` tuples; here they are two-element JSON arrays
//!   `[name, data]`.
//! - Python's `round(x, n)` is correctly rounded (banker's); [`round3`]/[`round1`] use half-away-
//!   from-zero. The wallclock, first-token and per-second figures are unaffected at the precisions
//!   the suite checks.
//! - `capture`'s generator `close()` has no Rust iterator counterpart; the final flush runs in
//!   [`Capture`]'s `Drop`, which covers both normal exhaustion and an early stop.
//! - Python's `str(None)` is `"None"`; [`py_str`] renders a null as `"null"`. The monitor's paths
//!   never stringify a null.
//! - `prom_entries`-style figures aside, the three handler-bound tests (an unauthenticated GET, the
//!   clear endpoint's key, a refusal with a body) land with p4-handler.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

pub const RECORDS: usize = 100; // requests kept in memory, per model
pub const CHARS: usize = 131072; // per field (input, output, reasoning, response, each tool call's arguments)
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the offered tools per request.
pub const TOOLS: usize = 128; // offered tools kept per request
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the parameters per tool.
pub const TOOL_PARAMS: usize = 64; // parameters kept per tool
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps a description's length.
pub const TOOL_TEXT: usize = 240; // characters of a tool's or parameter's description, one line
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the tool calls per request.
pub const TOOL_CALLS: usize = 64; // tool calls kept per request

/// Keys a summary leaves out: the fields' full text, which only the detail carries.
const SUMMARY_SKIP: [&str; 6] =
    ["input", "output", "reasoning", "response", "tools", "tool_calls"];

// ---------------------------------------------------------------------------
// Python-flavoured value helpers
// ---------------------------------------------------------------------------

/// Python's `str(v)`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this renders the recorded values.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

/// Python's truthiness.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map_or(true, |f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `value[:limit], len(value) > limit`, counted in characters.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the recorded text.
fn truncate(value: &str, limit: usize) -> (String, bool) {
    let count = value.chars().count();
    if count > limit {
        let cut: String = value.chars().take(limit).collect();
        (cut, true)
    } else {
        (value.to_string(), false)
    }
}

/// Python's `round(x, 3)`; see the header for the rounding deviation.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this formats the recorded timings.
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this timestamps the records.
fn epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn opt_f64(v: Option<f64>) -> Value {
    match v {
        Some(f) => json!(f),
        None => Value::Null,
    }
}

fn opt_i64(v: Option<i64>) -> Value {
    match v {
        Some(i) => json!(i),
        None => Value::Null,
    }
}

fn opt_str(v: Option<&str>) -> Value {
    match v {
        Some(s) => json!(s),
        None => Value::Null,
    }
}

// ---------------------------------------------------------------------------
// Bounded text buffer
// ---------------------------------------------------------------------------

/// Bounded chunk buffer for one streamed text field. Python's `_TextBuf`; the bound is an instance
/// field where Python reads the module's [`CHARS`], so the suite's `patch("serve.monitor.CHARS", …)`
/// maps to [`Monitor::with_chars`].
#[derive(Debug)]
pub struct TextBuf {
    chunks: Vec<String>,
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this tracks the buffer's fill.
    length: usize,
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the buffer.
    limit: usize,
}

impl TextBuf {
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this seeds the recorded-text buffer.
    pub fn new(text: &str, limit: usize) -> Self {
        TextBuf {
            chunks: if text.is_empty() {
                Vec::new()
            } else {
                vec![text.to_string()]
            },
            length: text.chars().count(),
            limit,
        }
    }

    /// Append a chunk; true when the buffer is now full (the value was cut, or the field is capped).
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this appends a recorded chunk.
    pub fn append(&mut self, value: &str) -> bool {
        let rem = self.limit.saturating_sub(self.length);
        if rem == 0 {
            return true;
        }
        let n = value.chars().count();
        if n > rem {
            let cut: String = value.chars().take(rem).collect();
            self.chunks.push(cut);
            self.length = self.limit;
            return true;
        }
        self.chunks.push(value.to_string());
        self.length += n;
        false
    }

    /// Replace the buffer's contents; the (possibly truncated) text and whether it was cut.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this replaces the buffer's contents.
    pub fn reset(&mut self, value: &str) -> (String, bool) {
        let (text, cut) = truncate(value, self.limit);
        self.chunks = if text.is_empty() {
            Vec::new()
        } else {
            vec![text.clone()]
        };
        self.length = text.chars().count();
        (text, cut)
    }

    /// The buffered text, collapsing the chunks into one.
    pub fn text(&mut self) -> String {
        if self.chunks.is_empty() {
            return String::new();
        }
        if self.chunks.len() == 1 {
            return self.chunks[0].clone();
        }
        let joined: String = self.chunks.concat();
        self.chunks = vec![joined.clone()];
        joined
    }
}

/// The buffered stream fields of one record.
#[derive(Debug)]
pub struct Bufs {
    output: TextBuf,
    reasoning: TextBuf,
    calls: Vec<TextBuf>,
}

impl Bufs {
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this sets up a record's buffers.
    fn new(chars: usize, output: &str, reasoning: &str, calls: &[CallEntry]) -> Self {
        Bufs {
            output: TextBuf::new(output, chars),
            reasoning: TextBuf::new(reasoning, chars),
            calls: calls
                .iter()
                .map(|c| TextBuf::new(&c.arguments, chars))
                .collect(),
        }
    }
}

// ---------------------------------------------------------------------------
// The request's offered tools
// ---------------------------------------------------------------------------

/// A description cut to one bounded line. Python's `_line`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this renders a bounded description line.
fn line(value: &Value, limit: usize) -> String {
    let raw = if truthy(value) { py_str(value) } else { String::new() };
    let text: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= limit {
        text
    } else {
        let head: String = text.chars().take(limit - 1).collect();
        format!("{}\u{2026}", head.trim_end())
    }
}

/// The type a JSON schema states, in the page's words. Python's `_schema_type`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this names a schema's type.
fn schema_type(spec: &Value) -> String {
    let obj = match spec.as_object() {
        Some(o) => o,
        None => return String::new(),
    };
    let mut kind: String = match obj.get("type") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr.iter().map(py_str).collect::<Vec<_>>().join(" | "),
        Some(other) if truthy(other) => py_str(other),
        _ => String::new(),
    };
    if kind.is_empty() {
        // Python's `spec.get("anyOf") or spec.get("oneOf")`: a missing or empty one falls through.
        let options = obj
            .get("anyOf")
            .filter(|v| truthy(v))
            .or_else(|| obj.get("oneOf").filter(|v| truthy(v)));
        let mut handled = false;
        if let Some(options) = options {
            if let Some(list) = options.as_array() {
                handled = true;
                kind = list
                    .iter()
                    .map(schema_type)
                    .filter(|t| !t.is_empty())
                    .collect::<Vec<_>>()
                    .join(" | ");
            }
        }
        // Python's `elif "enum" in spec`: only when no option list was present.
        if !handled && obj.contains_key("enum") {
            kind = "enum".to_string();
        }
    }
    if kind == "array" {
        if let Some(items) = obj.get("items") {
            if let Some(items_obj) = items.as_object() {
                if truthy(items_obj.get("type").unwrap_or(&Value::Null)) {
                    kind = format!("array of {}", schema_type(items));
                }
            }
        }
    }
    kind
}

/// The request's tools as `[{name, description, params: [{name, type, required, description}]}]`,
/// bounded. Python's `_offered`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records the request's offered tools.
fn offered(tools: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    let list = match tools.as_array() {
        Some(l) => l,
        None => return out,
    };
    for tool in list.iter().take(TOOLS) {
        let tool_obj = match tool.as_object() {
            Some(o) => o,
            None => continue,
        };
        // chat nests it under "function", the others do not
        let fn_obj: &Map<String, Value> = match tool_obj.get("function").and_then(Value::as_object)
        {
            Some(f) => f,
            None => tool_obj,
        };
        let name = fn_obj
            .get("name")
            .filter(|v| truthy(v))
            .or_else(|| tool_obj.get("type").filter(|v| truthy(v)));
        let name = match name {
            Some(n) => py_str(n),
            None => continue,
        };
        let schema = fn_obj
            .get("parameters")
            .filter(|v| truthy(v))
            .or_else(|| fn_obj.get("input_schema").filter(|v| truthy(v)))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let props = schema
            .as_object()
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let needed: Vec<String> = schema
            .as_object()
            .and_then(|s| s.get("required"))
            .and_then(Value::as_array)
            .map(|a| a.iter().map(py_str).collect())
            .unwrap_or_default();
        let mut params = Vec::new();
        if let Some(props) = props {
            for (pname, spec) in props.iter().take(TOOL_PARAMS) {
                let spec_val = if spec.as_object().is_some() {
                    spec.clone()
                } else {
                    json!({})
                };
                params.push(json!({
                    "name": pname.clone(),
                    "type": schema_type(&spec_val),
                    "required": needed.contains(&pname.clone()),
                    "description": line(spec_val.get("description").unwrap_or(&Value::Null), TOOL_TEXT),
                }));
            }
        }
        out.push(json!({
            "name": name,
            "description": line(fn_obj.get("description").unwrap_or(&Value::Null), TOOL_TEXT),
            "params": params,
        }));
    }
    out
}

/// A tool call's arguments as text: a string as it is, anything else pretty-printed. Python's
/// `_argument_text`. Python's `repr` fallback is unreachable for a JSON value.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this renders a tool call's arguments.
fn argument_text(value: &Value) -> String {
    if let Value::String(s) = value {
        return s.clone();
    }
    serde_json::to_string_pretty(value).unwrap_or_else(|_| py_str(value))
}

// ---------------------------------------------------------------------------
// The monitor's host seam
// ---------------------------------------------------------------------------

/// The minimum the monitor touches of its service: a name, a live-request count, and the last
/// timings. Python reads these off `svc`.
pub trait MonitorHost: Send + Sync {
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; the monitor reads the model name off the service.
    fn model(&self) -> String;
    fn live_reqs(&self) -> usize;
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; the monitor reads the last timings off the service.
    fn last_timings(&self) -> Option<Value>;
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

/// One folded tool call.
#[derive(Clone, Debug)]
pub struct CallEntry {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// The API's index or item id a tool-call fragment belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SlotKey {
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; a tool-call fragment keys on this.
    Index(i64),
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; a tool-call fragment keys on this.
    Id(String),
}

#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this keys a tool-call fragment.
fn slot_key(v: &Value) -> SlotKey {
    match v {
        Value::String(s) => SlotKey::Id(s.clone()),
        Value::Number(n) => SlotKey::Index(n.as_i64().unwrap_or(0)),
        // Python would key on whatever the field holds; an index defaults to 0.
        _ => SlotKey::Index(0),
    }
}

/// One model's last [`RECORDS`] requests, kept in memory until the server restarts.
#[derive(Debug)]
pub struct Record {
    pub id: String,
    pub path: String,
    pub model: String,
    pub started_at: f64,
    pub finished_at: Option<f64>,
    pub state: String,
    pub stream: bool,
    pub response_format: Option<String>,
    pub input: String,
    pub input_truncated: bool,
    pub output: String,
    pub output_truncated: bool,
    pub reasoning: String,
    pub reasoning_truncated: bool,
    pub response: String,
    pub response_truncated: bool,
    pub tools: Vec<Value>,
    pub tool_calls: Vec<CallEntry>,
    pub tool_calls_truncated: bool,
    pub error: Option<Value>,
    pub http_status: Option<i64>,
    pub usage: Value,
    pub timings: Value,
    pub wallclock_s: Option<f64>,
    pub first_token_s: Option<f64>,
    /// Python's `_clock`: a monotonic reading taken at `begin`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this times the request.
    clock: Instant,
    cleared: bool,
    /// Python's `_bufs`: None once [`Monitor::finish`] has materialised them.
    bufs: Option<Bufs>,
    /// Python's `_slots`: a slot to its index in `tool_calls`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this indexes the recorded tool calls.
    slots: IndexMap<SlotKey, usize>,
}

/// A record shared between the monitor's deque and the caller's thread, as Python's dict is.
pub type RecordHandle = Arc<Mutex<Record>>;

// ---------------------------------------------------------------------------
// The monitor
// ---------------------------------------------------------------------------

thread_local! {
    // Python's `threading.local()`: each thread's current record, per monitor. Keyed by the
    // monitor's address so two monitors on one thread keep separate records.
    static TRACE: RefCell<Vec<(usize, Option<RecordHandle>)>> = const { RefCell::new(Vec::new()) };
}

pub struct Monitor {
    host: Arc<dyn MonitorHost>,
    /// Python's `svc.status_lock`: the critical section guarding `records` and, through
    /// `with_lock`, shared with the service's own status.
    lock: Arc<Mutex<()>>,
    /// Python's module `CHARS`, per instance so the suite can vary it.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps each recorded field.
    chars: usize,
    /// Guarded by `lock`, as Python's deque under `svc.status_lock`. A `Mutex` (not `RefCell`) so
    /// the monitor is `Sync` and can be shared across the threads the suite exercises.
    records: Mutex<VecDeque<RecordHandle>>,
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
    fn trace_get(&self) -> Option<RecordHandle> {
        let key = self as *const Monitor as usize;
        TRACE.with(|t| {
            t.borrow()
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, h)| h.clone())
        })
    }

    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this sets the thread's current record.
    fn trace_set(&self, record: Option<RecordHandle>) {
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
    fn call_inner(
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

    /// Fold one streamed chunk into the record. Python's `_eat`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records a response item.
    pub fn eat(&self, record: &RecordHandle, api: &str, item: &Value) {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut usage: Option<Value> = None;
        let mut timings: Option<Value> = None;
        // (slot, id, name, arguments fragment, whole)
        let mut calls: Vec<(SlotKey, Option<String>, Option<String>, String, bool)> = Vec::new();

        if api == "openai" {
            if let Some(item_obj) = item.as_object() {
                let choice = item_obj
                    .get("choices")
                    .and_then(Value::as_array)
                    .and_then(|a| a.first())
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let delta = choice
                    .as_object()
                    .and_then(|c| c.get("delta"))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                content = delta
                    .get("content")
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_default();
                reasoning = delta
                    .get("reasoning_content")
                    .filter(|v| truthy(v))
                    .map(py_str)
                    .unwrap_or_default();
                usage = item_obj.get("usage").cloned();
                timings = item_obj.get("timings").cloned();
                if let Some(parts) = delta.get("tool_calls").and_then(Value::as_array) {
                    for part in parts {
                        let part_obj = part.as_object();
                        let index = part_obj
                            .and_then(|p| p.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let id = part_obj
                            .and_then(|p| p.get("id"))
                            .filter(|v| truthy(v))
                            .map(py_str);
                        let fn_obj = part_obj.and_then(|p| p.get("function")).and_then(Value::as_object);
                        let name = fn_obj
                            .and_then(|f| f.get("name"))
                            .filter(|v| truthy(v))
                            .map(py_str);
                        let args = fn_obj
                            .and_then(|f| f.get("arguments"))
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                        calls.push((index, id, name, args, false));
                    }
                }
            }
        } else if api == "anthropic" {
            // A two-element `[name, data]` array stands in for Python's `(name, data)` tuple.
            if let Some(arr) = item.as_array() {
                if arr.len() == 2 {
                    let name_ev = arr[0].as_str().unwrap_or("");
                    let data = &arr[1];
                    let data_obj = data.as_object();
                    let delta = data_obj
                        .and_then(|d| d.get("delta"))
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    let kind = delta.get("type").and_then(Value::as_str).unwrap_or("");
                    if kind == "text_delta" {
                        content = delta
                            .get("text")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                    } else if kind == "thinking_delta" {
                        reasoning = delta
                            .get("thinking")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                    } else if kind == "input_json_delta" {
                        let index = data_obj
                            .and_then(|d| d.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let args = delta
                            .get("partial_json")
                            .filter(|v| truthy(v))
                            .map(py_str)
                            .unwrap_or_default();
                        calls.push((index, None, None, args, false));
                    }
                    let block = data_obj
                        .and_then(|d| d.get("content_block"))
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    if name_ev == "content_block_start"
                        && block.get("type").and_then(Value::as_str) == Some("tool_use")
                    {
                        let index = data_obj
                            .and_then(|d| d.get("index"))
                            .map(slot_key)
                            .unwrap_or(SlotKey::Index(0));
                        let id = block.get("id").filter(|v| truthy(v)).map(py_str);
                        let name = block.get("name").filter(|v| truthy(v)).map(py_str);
                        calls.push((index, id, name, String::new(), false));
                    }
                    if name_ev == "message_delta" {
                        usage = data_obj.and_then(|d| d.get("usage")).cloned();
                    }
                }
            }
        } else if api == "responses" {
            if let Some(item_obj) = item.as_object() {
                let kind = item_obj.get("type").and_then(Value::as_str).unwrap_or("");
                if kind == "response.output_text.delta" {
                    content = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                } else if kind == "response.reasoning_text.delta"
                    || kind == "response.reasoning_summary_text.delta"
                {
                    reasoning = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                } else if kind == "response.output_item.added"
                    && item_obj
                        .get("item")
                        .and_then(Value::as_object)
                        .map_or(false, |it| {
                            it.get("type").and_then(Value::as_str) == Some("function_call")
                        })
                {
                    let it = item_obj.get("item").and_then(Value::as_object).cloned().unwrap();
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            it.get("id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let id = it
                        .get("call_id")
                        .filter(|v| truthy(v))
                        .or_else(|| it.get("id").filter(|v| truthy(v)))
                        .map(py_str);
                    let name = it.get("name").filter(|v| truthy(v)).map(py_str);
                    calls.push((index, id, name, String::new(), false));
                } else if kind == "response.function_call_arguments.delta" {
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            item_obj.get("item_id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let args = item_obj
                        .get("delta")
                        .filter(|v| truthy(v))
                        .map(py_str)
                        .unwrap_or_default();
                    calls.push((index, None, None, args, false));
                } else if kind == "response.output_item.done"
                    && item_obj
                        .get("item")
                        .and_then(Value::as_object)
                        .map_or(false, |it| {
                            it.get("type").and_then(Value::as_str) == Some("function_call")
                        })
                {
                    let it = item_obj.get("item").and_then(Value::as_object).cloned().unwrap();
                    let index = item_obj
                        .get("output_index")
                        .map(slot_key)
                        .unwrap_or_else(|| {
                            it.get("id").map(slot_key).unwrap_or(SlotKey::Index(0))
                        });
                    let id = it
                        .get("call_id")
                        .filter(|v| truthy(v))
                        .or_else(|| it.get("id").filter(|v| truthy(v)))
                        .map(py_str);
                    let name = it.get("name").filter(|v| truthy(v)).map(py_str);
                    let args = argument_text(it.get("arguments").unwrap_or(&Value::Null));
                    calls.push((index, id, name, args, true));
                } else if kind == "response.completed" || kind == "response.incomplete" {
                    usage = item_obj
                        .get("response")
                        .and_then(Value::as_object)
                        .and_then(|r| r.get("usage"))
                        .cloned();
                }
            }
        }

        if content.is_empty()
            && reasoning.is_empty()
            && usage.is_none()
            && timings.is_none()
            && calls.is_empty()
        {
            return;
        }
        let _g = self.lock.lock().unwrap();
        let mut rec = record.lock().unwrap();
        if !calls.is_empty() {
            for (slot, call_id, name, arguments, whole) in &calls {
                self.call_inner(
                    &mut rec,
                    slot.clone(),
                    call_id.as_deref(),
                    name.as_deref(),
                    arguments,
                    *whole,
                );
            }
        }
        if !content.is_empty() || !reasoning.is_empty() {
            if rec.bufs.is_none() {
                let (output, reasoning, calls) =
                    (rec.output.clone(), rec.reasoning.clone(), rec.tool_calls.clone());
                rec.bufs = Some(Bufs::new(self.chars, &output, &reasoning, &calls));
            }
            let (out_cut, reason_cut);
            {
                let bufs = rec.bufs.as_mut().unwrap();
                out_cut = !content.is_empty() && bufs.output.append(&content);
                reason_cut = !reasoning.is_empty() && bufs.reasoning.append(&reasoning);
            }
            if out_cut {
                rec.output_truncated = true;
            }
            if reason_cut {
                rec.reasoning_truncated = true;
            }
        }
        if let Some(u) = usage {
            if truthy(&u) {
                rec.usage = u;
            }
        }
        if let Some(t) = timings {
            if truthy(&t) {
                rec.timings = t;
            }
        }
        if rec.first_token_s.is_none() && (!content.is_empty() || !reasoning.is_empty() || !calls.is_empty())
        {
            rec.first_token_s = Some(round3(rec.clock.elapsed().as_secs_f64()));
            rec.state = "generating".to_string();
        }
    }

    /// The handler's JSON reply for the request in flight, if any: raw body, status, usage and
    /// errors. Python's `json`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this records a JSON reply.
    pub fn json(&self, code: i64, obj: &Value) {
        let record = match self.trace_get() {
            Some(r) => r,
            None => return,
        };
        let raw = serde_json::to_string(obj).unwrap_or_else(|_| py_str(obj));
        let (body, cut) = truncate(&raw, self.chars);
        let mut error: Option<Value> = None;
        if code >= 400 {
            if let Some(o) = obj.as_object() {
                if let Some(detail) = o.get("error") {
                    if let Some(d) = detail.as_object() {
                        let message = d
                            .get("message")
                            .filter(|v| truthy(v))
                            .or_else(|| d.get("type").filter(|v| truthy(v)))
                            .map(py_str)
                            .unwrap_or_else(|| "error".to_string());
                        error = Some(json!({ "message": message }));
                    } else if truthy(detail) {
                        error = Some(json!({ "message": py_str(detail) }));
                    }
                }
            }
        }
        let _g = self.lock.lock().unwrap();
        let mut rec = record.lock().unwrap();
        rec.http_status = Some(code);
        rec.response = body;
        rec.response_truncated = cut;
        if let Some(e) = error {
            rec.error = Some(e);
            rec.state = "error".to_string();
        }
        if let Some(o) = obj.as_object() {
            if rec.tool_calls.is_empty() {
                for (n, (call_id, name, arguments)) in replied_calls(obj).iter().enumerate() {
                    let name_or_tool = name
                        .as_deref()
                        .filter(|s| !s.is_empty())
                        .unwrap_or("tool");
                    self.call_inner(
                        &mut rec,
                        SlotKey::Index(n as i64),
                        call_id.as_deref(),
                        Some(name_or_tool),
                        arguments,
                        true,
                    );
                }
            }
            if o.get("usage").map_or(false, |u| u.is_object()) {
                rec.usage = o.get("usage").cloned().unwrap();
            }
            if o.get("timings").map_or(false, |t| t.is_object()) {
                rec.timings = o.get("timings").cloned().unwrap();
            }
        }
    }

    // ------------------------------------------------------------------ read side

    /// This model's records, newest first.
    pub fn snapshot(&self) -> Value {
        let _g = self.lock.lock().unwrap();
        let in_flight = self.host.live_reqs();
        let requests: Vec<Value> = self
            .records
            .lock()
            .unwrap()
            .iter()
            .rev()
            .map(|r| {
                let rec = r.lock().unwrap();
                summary(&rec)
            })
            .collect();
        json!({ "requests": requests, "in_flight": in_flight })
    }

    /// With an id, that one record in full, or None.
    pub fn snapshot_id(&self, request_id: &str) -> Option<Value> {
        let _g = self.lock.lock().unwrap();
        for r in self.records.lock().unwrap().iter().rev() {
            if r.lock().unwrap().id == request_id {
                let mut rec = r.lock().unwrap();
                return Some(detail(&mut rec));
            }
        }
        None
    }

    // Python's `Monitor.summary(record)` / `Monitor.detail(record)` instance methods: lock, then
    // the record's summary/detail. The handler calls these; no pure test does, so they read as
    // dead until p4-handler wires them up.
    #[allow(dead_code)]
    pub fn summary(&self, record: &RecordHandle) -> Value {
        let _g = self.lock.lock().unwrap();
        summary(&record.lock().unwrap())
    }

    #[allow(dead_code)]
    pub fn detail(&self, record: &RecordHandle) -> Value {
        let _g = self.lock.lock().unwrap();
        detail(&mut record.lock().unwrap())
    }
}

/// Wraps an API's chunks, recording each as it passes. Python's `capture` generator.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this accumulates a streamed reply.
pub struct Capture<'a> {
    mon: &'a Monitor,
    api: &'a str,
    items: Box<dyn Iterator<Item = Value> + 'a>,
    record: Option<RecordHandle>,
    finished: bool,
}

impl<'a> Iterator for Capture<'a> {
    type Item = Value;

    fn next(&mut self) -> Option<Value> {
        if let Some(item) = self.items.next() {
            if let Some(record) = &self.record {
                if !item.is_null() {
                    self.mon.eat(record, self.api, &item);
                }
            }
            Some(item)
        } else {
            None
        }
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.finished = true;
            if let Some(record) = &self.record {
                let _g = self.mon.lock.lock().unwrap();
                let mut rec = record.lock().unwrap();
                flush(&mut rec, false);
            }
        }
    }
}

/// Materialise buffered stream chunks into the record; the lock is held. Python's `_flush`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this materialises the buffers into a record.
fn flush(rec: &mut Record, final_: bool) {
    if let Some(bufs) = rec.bufs.as_mut() {
        rec.output = bufs.output.text();
        rec.reasoning = bufs.reasoning.text();
        for (call, buf) in rec.tool_calls.iter_mut().zip(bufs.calls.iter_mut()) {
            call.arguments = buf.text();
        }
        if final_ {
            rec.bufs = None;
            rec.slots.clear();
        }
    }
}

/// (id, name, arguments) of the tool calls in a finished reply of any of the three APIs. Python's
/// `_replied_calls`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this reads a reply's tool calls.
fn replied_calls(obj: &Value) -> Vec<(Option<String>, Option<String>, String)> {
    let mut out = Vec::new();
    let obj = match obj.as_object() {
        Some(o) => o,
        None => return out,
    };
    if let Some(choices) = obj.get("choices").and_then(Value::as_array) {
        for choice in choices {
            let calls = choice
                .as_object()
                .and_then(|c| c.get("message"))
                .and_then(Value::as_object)
                .and_then(|m| m.get("tool_calls"))
                .and_then(Value::as_array);
            if let Some(calls) = calls {
                for call in calls {
                    let call_obj = call.as_object();
                    let id = call_obj
                        .and_then(|c| c.get("id"))
                        .filter(|v| truthy(v))
                        .map(py_str);
                    let fn_obj = call_obj.and_then(|c| c.get("function")).and_then(Value::as_object);
                    let name = fn_obj.and_then(|f| f.get("name")).filter(|v| truthy(v)).map(py_str);
                    let args =
                        argument_text(fn_obj.and_then(|f| f.get("arguments")).unwrap_or(&Value::Null));
                    out.push((id, name, args));
                }
            }
        }
    }
    if let Some(content) = obj.get("content").and_then(Value::as_array) {
        for block in content {
            if block
                .as_object()
                .map_or(false, |b| b.get("type").and_then(Value::as_str) == Some("tool_use"))
            {
                let b = block.as_object().unwrap();
                let id = b.get("id").filter(|v| truthy(v)).map(py_str);
                let name = b.get("name").filter(|v| truthy(v)).map(py_str);
                let args = argument_text(b.get("input").unwrap_or(&Value::Null));
                out.push((id, name, args));
            }
        }
    }
    if let Some(output) = obj.get("output").and_then(Value::as_array) {
        for part in output {
            if part
                .as_object()
                .map_or(false, |p| p.get("type").and_then(Value::as_str) == Some("function_call"))
            {
                let p = part.as_object().unwrap();
                let id = p
                    .get("call_id")
                    .filter(|v| truthy(v))
                    .or_else(|| p.get("id").filter(|v| truthy(v)))
                    .map(py_str);
                let name = p.get("name").filter(|v| truthy(v)).map(py_str);
                let args = argument_text(p.get("arguments").unwrap_or(&Value::Null));
                out.push((id, name, args));
            }
        }
    }
    out
}

/// A record without the fields' full text. Python's `_summary`.
fn summary(rec: &Record) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), json!(rec.id.clone()));
    out.insert("path".into(), json!(rec.path.clone()));
    out.insert("model".into(), json!(rec.model.clone()));
    out.insert("started_at".into(), json!(rec.started_at));
    out.insert("finished_at".into(), opt_f64(rec.finished_at));
    out.insert("state".into(), json!(rec.state.clone()));
    out.insert("stream".into(), json!(rec.stream));
    out.insert("response_format".into(), opt_str(rec.response_format.as_deref()));
    out.insert("input_truncated".into(), json!(rec.input_truncated));
    out.insert("output_truncated".into(), json!(rec.output_truncated));
    out.insert("reasoning_truncated".into(), json!(rec.reasoning_truncated));
    out.insert("response_truncated".into(), json!(rec.response_truncated));
    out.insert("tool_calls_truncated".into(), json!(rec.tool_calls_truncated));
    out.insert("error".into(), rec.error.clone().unwrap_or(Value::Null));
    out.insert("http_status".into(), opt_i64(rec.http_status));
    out.insert("usage".into(), rec.usage.clone());
    out.insert("timings".into(), rec.timings.clone());
    out.insert("wallclock_s".into(), opt_f64(rec.wallclock_s));
    out.insert("first_token_s".into(), opt_f64(rec.first_token_s));
    // Python copies the dict-valued fields; the JSON values are already owned.
    let _ = &SUMMARY_SKIP;
    Value::Object(out)
}

/// A record in full, the buffered fields materialised and the timings' rate added. Python's
/// `_detail`.
fn detail(rec: &mut Record) -> Value {
    let mut out = Map::new();
    out.insert("id".into(), json!(rec.id.clone()));
    out.insert("path".into(), json!(rec.path.clone()));
    out.insert("model".into(), json!(rec.model.clone()));
    out.insert("started_at".into(), json!(rec.started_at));
    out.insert("finished_at".into(), opt_f64(rec.finished_at));
    out.insert("state".into(), json!(rec.state.clone()));
    out.insert("stream".into(), json!(rec.stream));
    out.insert("response_format".into(), opt_str(rec.response_format.as_deref()));
    out.insert("input".into(), json!(rec.input.clone()));
    out.insert("input_truncated".into(), json!(rec.input_truncated));
    let (output, reasoning, tool_calls);
    if let Some(bufs) = rec.bufs.as_mut() {
        output = bufs.output.text();
        reasoning = bufs.reasoning.text();
        tool_calls = rec
            .tool_calls
            .iter()
            .zip(bufs.calls.iter_mut())
            .map(|(call, buf)| {
                json!({
                    "id": call.id.clone(),
                    "name": call.name.clone(),
                    "arguments": buf.text(),
                })
            })
            .collect::<Vec<_>>();
    } else {
        output = rec.output.clone();
        reasoning = rec.reasoning.clone();
        tool_calls = rec
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id.clone(),
                    "name": call.name.clone(),
                    "arguments": call.arguments.clone(),
                })
            })
            .collect();
    }
    out.insert("output".into(), json!(output));
    out.insert("output_truncated".into(), json!(rec.output_truncated));
    out.insert("reasoning".into(), json!(reasoning));
    out.insert("reasoning_truncated".into(), json!(rec.reasoning_truncated));
    out.insert("response".into(), json!(rec.response.clone()));
    out.insert("response_truncated".into(), json!(rec.response_truncated));
    out.insert("tools".into(), json!(rec.tools.clone()));
    out.insert("tool_calls".into(), json!(tool_calls));
    out.insert("tool_calls_truncated".into(), json!(rec.tool_calls_truncated));
    out.insert("error".into(), rec.error.clone().unwrap_or(Value::Null));
    out.insert("http_status".into(), opt_i64(rec.http_status));
    out.insert("usage".into(), rec.usage.clone());
    // The timings, with the decode rate added where the engine did not send one.
    let mut timings = rec.timings.clone();
    if !truthy(&timings) {
        timings = json!({});
    }
    if timings.is_object() {
        let t = timings.as_object_mut().unwrap();
        if !t.contains_key("predicted_per_second") {
            let generated = t.get("generated").filter(|v| v.is_number());
            let decode_ms = t.get("decode_ms").filter(|v| v.is_number());
            if let (Some(g), Some(d)) = (generated, decode_ms) {
                let g = g.as_f64().unwrap_or(0.0);
                let d = d.as_f64().unwrap_or(0.0);
                if d != 0.0 {
                    let pps = round1(g / (d / 1000.0));
                    t.insert("predicted_per_second".into(), json!(pps));
                }
            }
        }
    }
    out.insert("timings".into(), timings);
    out.insert("wallclock_s".into(), opt_f64(rec.wallclock_s));
    out.insert("first_token_s".into(), opt_f64(rec.first_token_s));
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// The module-level helpers the handler calls
// ---------------------------------------------------------------------------

/// Clear every configured model's finished requests; the count left are those still in flight.
/// Python's `clear(services)`, which reads `svc.monitor`.
pub fn clear(monitors: &[&Monitor]) -> Value {
    let remaining: usize = monitors.iter().map(|m| m.clear()).sum();
    json!({ "remaining": remaining })
}

/// The monitor's answer over every configured model: one list, newest first, each record naming its
/// model. Python's `gather(services, request_id)`.
pub fn gather(monitors: &[&Monitor], request_id: Option<&str>) -> Option<Value> {
    if let Some(id) = request_id {
        for mon in monitors {
            if let Some(found) = mon.snapshot_id(id) {
                return Some(found);
            }
        }
        return None;
    }
    let parts: Vec<Value> = monitors.iter().map(|m| m.snapshot()).collect();
    let mut requests: Vec<Value> = parts
        .iter()
        .flat_map(|p| p.get("requests").and_then(Value::as_array).cloned().unwrap_or_default())
        .collect();
    // Python's `sorted(..., key=started_at, reverse=True)`: a stable sort, newest first.
    requests.sort_by(|a, b| {
        let ta = a.get("started_at").and_then(Value::as_f64).unwrap_or(0.0);
        let tb = b.get("started_at").and_then(Value::as_f64).unwrap_or(0.0);
        tb.partial_cmp(&ta).unwrap_or(std::cmp::Ordering::Equal)
    });
    let in_flight: usize = parts
        .iter()
        .map(|p| p.get("in_flight").and_then(Value::as_u64).unwrap_or(0) as usize)
        .sum();
    Some(json!({
        "requests": requests,
        "in_flight": in_flight,
        "capacity": RECORDS * monitors.len(),
    }))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct TestSvc {
        model: String,
    }

    impl MonitorHost for TestSvc {
        fn model(&self) -> String {
            self.model.clone()
        }
        fn live_reqs(&self) -> usize {
            0
        }
        fn last_timings(&self) -> Option<Value> {
            None
        }
    }

    fn svc(model: &str) -> Arc<TestSvc> {
        Arc::new(TestSvc {
            model: model.to_string(),
        })
    }

    fn monitor(model: &str) -> Monitor {
        Monitor::new(svc(model))
    }

    fn monitor_chars(model: &str, chars: usize) -> Monitor {
        Monitor::with_chars(svc(model), chars)
    }

    fn rec_field<T>(handle: &RecordHandle, f: impl FnOnce(&Record) -> T) -> T {
        f(&handle.lock().unwrap())
    }

    fn rec_id(handle: &RecordHandle) -> String {
        handle.lock().unwrap().id.clone()
    }

    fn rec_state(handle: &RecordHandle) -> String {
        handle.lock().unwrap().state.clone()
    }

    fn rec_str(handle: &RecordHandle, field: &str) -> String {
        let rec = handle.lock().unwrap();
        match field {
            "output" => rec.output.clone(),
            "reasoning" => rec.reasoning.clone(),
            _ => panic!("unknown field {}", field),
        }
    }

    fn rec_tool_calls(handle: &RecordHandle) -> Vec<Value> {
        let rec = handle.lock().unwrap();
        rec.tool_calls
            .iter()
            .map(|c| json!({ "id": c.id, "name": c.name, "arguments": c.arguments }))
            .collect()
    }

    fn rec_usage(handle: &RecordHandle) -> Value {
        handle.lock().unwrap().usage.clone()
    }

    // -- the suite's tests, one per Python test -------------------------------

    #[test]
    fn without_a_request_it_is_transparent() {
        let mon = monitor("test-model"); // no begin() on this thread: nothing to record into
        let chunks = vec![json!({"choices": [{"delta": {"content": "hi"}}]})];
        let got: Vec<Value> = mon.capture(chunks.clone(), "openai").collect();
        assert_eq!(got, chunks);
        mon.json(200, &json!({"ok": true}));
        mon.finish();
        assert_eq!(mon.snapshot()["requests"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn openai_stream_records_reasoning_and_answer() {
        let mon = monitor("test-model");
        let rec = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        assert_eq!(rec_state(&rec), "queued");
        let chunks = vec![
            json!({"choices": [{"delta": {"reasoning_content": "think"}}]}),
            json!({"choices": [{"delta": {"content": "Hel"}}]}),
            json!({"choices": [{"delta": {"content": "lo"}, "finish_reason": "stop"}]}),
            json!({"usage": {"completion_tokens": 2}, "timings": {"generated": 2, "decode_ms": 40.0}}),
        ];
        let got: Vec<Value> = mon.capture(chunks.clone(), "openai").collect();
        assert_eq!(got, chunks);
        assert_eq!(rec_str(&rec, "reasoning"), "think");
        assert_eq!(rec_str(&rec, "output"), "Hello");
        assert_eq!(rec_usage(&rec), json!({"completion_tokens": 2}));
        // raw timings as the engine sent them; the read side adds the rate
        assert!(rec_field(&rec, |r| r.timings.clone())
            .as_object()
            .map_or(true, |t| !t.contains_key("predicted_per_second")));
        assert_eq!(rec_state(&rec), "generating");
        assert!(rec.lock().unwrap().first_token_s.is_some());
        mon.finish();
        assert_eq!(rec_state(&rec), "completed");
        assert_eq!(rec_field(&rec, |r| opt_i64(r.http_status)), json!(200)); // SSE never goes through _json
    }

    #[test]
    fn responses_and_anthropic_shapes() {
        let mon = monitor("test-model");
        let rec = mon.begin("/v1/responses", &json!({"model": "test-model", "input": "hi"}));
        let events = vec![
            json!({"type": "response.reasoning_text.delta", "delta": "r1"}),
            json!({"type": "response.output_text.delta", "delta": "a1"}),
            json!({"type": "response.completed", "response": {"usage": {"output_tokens": 1}}}),
        ];
        let _: Vec<Value> = mon.capture(events, "responses").collect();
        assert_eq!(rec_str(&rec, "reasoning"), "r1");
        assert_eq!(rec_str(&rec, "output"), "a1");
        assert_eq!(rec_usage(&rec), json!({"output_tokens": 1}));
        mon.finish();

        let mon = monitor("test-model");
        let rec = mon.begin("/v1/messages", &json!({"model": "test-model", "messages": []}));
        // Anthropic items are two-element `[name, data]` arrays (Python tuples).
        let events = vec![
            json!(["content_block_delta", {"delta": {"type": "thinking_delta", "thinking": "tt"}}]),
            json!(["content_block_delta", {"delta": {"type": "text_delta", "text": "tx"}}]),
            json!(["message_delta", {"usage": {"output_tokens": 3}}]),
        ];
        let _: Vec<Value> = mon.capture(events, "anthropic").collect();
        assert_eq!(rec_str(&rec, "reasoning"), "tt");
        assert_eq!(rec_str(&rec, "output"), "tx");
        assert_eq!(rec_usage(&rec), json!({"output_tokens": 3}));
        mon.finish();
    }

    #[test]
    fn json_reply_captures_body_usage_and_errors() {
        let mon = monitor("test-model");
        let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
        let _: Vec<Value> = mon
            .capture(
                vec![json!({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                             "usage": {"completion_tokens": 1}})],
                "openai",
            )
            .collect();
        mon.json(200, &json!({"choices": [], "usage": {"completion_tokens": 1}}));
        assert_eq!(rec_field(&rec, |r| opt_i64(r.http_status)), json!(200));
        assert_eq!(rec_usage(&rec), json!({"completion_tokens": 1}));
        mon.finish();

        let mon = monitor("test-model");
        let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model"}));
        mon.json(400, &json!({"error": {"message": "bad request"}}));
        mon.finish();
        assert_eq!(rec_state(&rec), "error");
        assert_eq!(rec_field(&rec, |r| r.error.clone().unwrap()), json!({"message": "bad request"}));
    }

    #[test]
    fn snapshot_order_detail_and_truncation() {
        let mon = monitor("test-model");
        let first = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
        mon.finish();
        let long = "x".repeat(CHARS + 10);
        let second = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "messages": [{"role": "user", "content": long}]}),
        );
        mon.finish();
        let snap = mon.snapshot();
        let requests = snap["requests"].as_array().unwrap();
        let ids: Vec<String> = requests
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids, vec![rec_id(&second), rec_id(&first)]);
        assert!(requests[0].get("input").is_none()); // the list is summaries only
        let detail = mon.snapshot_id(&rec_id(&second)).unwrap();
        assert_eq!(detail["input_truncated"], json!(true));
        assert_eq!(detail["input"].as_str().unwrap().chars().count(), CHARS);
        assert!(mon.snapshot_id("deadbeef0000").is_none());
    }

    #[test]
    fn openai_stream_assembles_tool_calls_by_index() {
        let mon = monitor("test-model");
        let rec = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        let part = |kw: Value| json!({"choices": [{"delta": {"tool_calls": [kw]}}]});
        let chunks = vec![
            part(json!({"index": 0, "id": "call_a", "type": "function",
                        "function": {"name": "get_weather", "arguments": ""}})),
            part(json!({"index": 1, "id": "call_b", "type": "function",
                        "function": {"name": "search", "arguments": "{\"q\":"}})),
            part(json!({"index": 0, "function": {"arguments": "{\"city\":"}})),
            part(json!({"index": 0, "function": {"arguments": " \"Oslo\"}"}})),
            part(json!({"index": 1, "function": {"arguments": " \"x\"}"}})),
        ];
        let _: Vec<Value> = mon.capture(chunks, "openai").collect();
        assert_eq!(
            rec_tool_calls(&rec),
            vec![
                json!({"id": "call_a", "name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}),
                json!({"id": "call_b", "name": "search", "arguments": "{\"q\": \"x\"}"}),
            ]
        );
        mon.finish();
    }

    #[test]
    fn anthropic_stream_records_tool_use() {
        let mon = monitor("test-model");
        let rec = mon.begin(
            "/v1/messages",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        let chunks = vec![
            json!(["content_block_start", {"index": 1, "content_block": {"type": "tool_use",
                     "id": "toolu_1", "name": "search", "input": {}}}]),
            json!(["content_block_delta", {"index": 1, "delta": {"type": "input_json_delta",
                     "partial_json": "{\"q\": \"a"}}]),
            json!(["content_block_delta", {"index": 1, "delta": {"type": "input_json_delta",
                     "partial_json": "b\"}"}}]),
            json!(["content_block_stop", {"index": 1}]),
        ];
        let _: Vec<Value> = mon.capture(chunks, "anthropic").collect();
        assert_eq!(
            rec_tool_calls(&rec),
            vec![json!({"id": "toolu_1", "name": "search", "arguments": "{\"q\": \"ab\"}"})]
        );
        mon.finish();

        let mon = monitor("test-model");
        let rec = mon.begin(
            "/v1/responses",
            &json!({"model": "test-model", "stream": true, "input": "hi"}),
        );
        let chunks = vec![
            json!({"type": "response.output_item.added", "output_index": 0,
                   "item": {"type": "function_call", "call_id": "c1", "name": "f"}}),
            json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                   "delta": "{\"a\":1}"}),
        ];
        let _: Vec<Value> = mon.capture(chunks, "responses").collect();
        assert_eq!(
            rec_tool_calls(&rec),
            vec![json!({"id": "c1", "name": "f", "arguments": "{\"a\":1}"})]
        );
        mon.finish();
    }

    #[test]
    fn non_streamed_tool_call_is_read_from_the_body() {
        let mon = monitor("test-model");
        let rec = mon.begin("/v1/chat/completions", &json!({"model": "test-model", "messages": []}));
        mon.json(
            200,
            &json!({"choices": [{"message": {"tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}}]}}]}),
        );
        mon.finish();
        assert_eq!(
            rec_tool_calls(&rec),
            vec![json!({"id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"})]
        );

        let mon = monitor("test-model");
        let rec = mon.begin("/v1/messages", &json!({"model": "test-model", "messages": []}));
        mon.json(
            200,
            &json!({"content": [{"type": "text", "text": "ok"},
                                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}]}),
        );
        mon.finish();
        let calls = rec_tool_calls(&rec);
        assert_eq!(calls[0]["id"], json!("t1"));
        assert_eq!(calls[0]["name"], json!("f"));
        assert_eq!(serde_json::from_str::<Value>(&calls[0]["arguments"].as_str().unwrap().to_string()).unwrap(), json!({"a": 1}));
    }

    #[test]
    fn offered_tools_are_recorded_with_their_parameters() {
        let mon = monitor("test-model");
        let schema = json!({"type": "object", "required": ["city"], "properties": {
            "city": {"type": "string", "description": "Where\nto look"},
            "days": {"type": "integer"}}});
        let req = json!({"model": "test-model", "messages": [], "tools": [
            {"type": "function", "function": {"name": "get_weather",
                "description": "Weather.\nSecond line.", "parameters": schema}},
            {"name": "search", "description": "x".repeat(1000),
                "input_schema": {"type": "object", "properties": {}}}]});
        let rec = mon.begin("/v1/chat/completions", &req);
        mon.finish();
        let detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
        let tools = detail["tools"].as_array().unwrap();
        let weather = &tools[0];
        let search = &tools[1];
        assert_eq!(weather["name"], json!("get_weather"));
        assert_eq!(weather["description"], json!("Weather. Second line."));
        assert_eq!(
            weather["params"],
            json!([
                {"name": "city", "type": "string", "required": true, "description": "Where to look"},
                {"name": "days", "type": "integer", "required": false, "description": ""}])
        );
        assert!(search["description"].as_str().unwrap().chars().count() < 300);
        // the list is summaries only; the detail carries the tools
        assert!(mon.snapshot()["requests"][0].get("tools").is_none());
        assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tools"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn gather_merges_every_model_newest_first() {
        let a = monitor("alpha");
        let b = monitor("beta");
        let one = a.begin("/v1/chat/completions", &json!({"messages": []}));
        a.finish();
        let two = b.begin("/v1/messages", &json!({"messages": []}));
        b.finish();
        one.lock().unwrap().started_at = 1.0;
        two.lock().unwrap().started_at = 2.0;
        let got = gather(&[&a, &b], None).unwrap();
        assert!(got.get("enabled").is_none());
        let requests = got["requests"].as_array().unwrap();
        let pairs: Vec<(String, String)> = requests
            .iter()
            .map(|r| {
                (
                    r["model"].as_str().unwrap().to_string(),
                    r["id"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(pairs, vec![("beta".to_string(), rec_id(&two)), ("alpha".to_string(), rec_id(&one))]);
        assert_eq!(gather(&[&a, &b], Some(&rec_id(&two))).unwrap()["id"], json!(rec_id(&two)));
        assert!(gather(&[&a, &b], Some("deadbeef0000")).is_none());
    }

    #[test]
    fn clear_drops_finished_keeps_running_until_they_finish() {
        let a = monitor("alpha");
        let b = monitor("beta");
        let done = a.begin("/v1/chat/completions", &json!({"messages": []}));
        a.finish();
        let running = b.begin("/v1/chat/completions", &json!({"stream": true, "messages": []}));
        assert_eq!(clear(&[&a, &b]), json!({"remaining": 1}));
        assert_eq!(a.snapshot()["requests"].as_array().unwrap().len(), 0);
        let ids: Vec<String> = b
            .snapshot()["requests"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["id"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(ids, vec![rec_id(&running)]);
        let _: Vec<Value> = mon_capture_content(&b, &running, "still recorded");
        assert_eq!(rec_str(&running, "output"), "still recorded");
        b.finish();
        assert_eq!(b.snapshot()["requests"].as_array().unwrap().len(), 0);
        assert!(!a
            .snapshot()["requests"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["id"] == json!(rec_id(&done))));
    }

    // Helper mirroring the suite's `list(b.capture(iter([{"choices": [{"delta":
    // {"content": "still recorded"}}]}]), "openai"))`.
    fn mon_capture_content(mon: &Monitor, _rec: &RecordHandle, content: &str) -> Vec<Value> {
        let chunks = vec![json!({"choices": [{"delta": {"content": content}}]})];
        mon.capture(chunks, "openai").collect()
    }

    #[test]
    fn stream_truncation_boundaries_output_and_reasoning() {
        for limit in [32, CHARS] {
            for unit in ["a", "\u{6c49}", "\u{1f600}"] {
                for (field, key) in [("output", "content"), ("reasoning", "reasoning_content")] {
                    // Build chunks that land on limit - 1, then +1 to limit, then empty, then +1 over limit
                    let mon = monitor_chars("test-model", limit);
                    let rec = mon.begin(
                        "/v1/chat/completions",
                        &json!({"model": "test-model", "stream": true, "messages": []}),
                    );
                    let step = if limit == 32 { 7 } else { 4093 };
                    let base_len = limit - 1;
                    let mut chunks: Vec<Value> = Vec::new();
                    let mut made = 0;
                    while made + step <= base_len {
                        chunks.push(json!({"choices": [{"delta": {key: unit.repeat(step)}}]}));
                        made += step;
                    }
                    if base_len % step != 0 {
                        chunks.push(json!({"choices": [{"delta": {key: unit.repeat(base_len % step)}}]}));
                    }
                    for chunk in &chunks {
                        mon.eat(&rec, "openai", chunk);
                    }
                    let d_under = mon.snapshot_id(&rec_id(&rec)).unwrap();
                    assert_eq!(d_under[field].as_str().unwrap(), unit.repeat(limit - 1));
                    assert_eq!(d_under[format!("{}_truncated", field)], json!(false));

                    mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit}}]}));
                    let d_exact = mon.snapshot_id(&rec_id(&rec)).unwrap();
                    assert_eq!(d_exact[field].as_str().unwrap(), unit.repeat(limit));
                    assert_eq!(d_exact[format!("{}_truncated", field)], json!(false));

                    // Empty delta at exact limit must not mark truncated
                    mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: ""}}]}));
                    assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()[format!("{}_truncated", field)], json!(false));

                    // One more character tips over the limit and stops appending
                    mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit}}]}));
                    mon.eat(&rec, "openai", &json!({"choices": [{"delta": {key: unit.repeat(5)}}]}));
                    let d_over = mon.snapshot_id(&rec_id(&rec)).unwrap();
                    assert_eq!(d_over[field].as_str().unwrap(), unit.repeat(limit));
                    assert_eq!(d_over[format!("{}_truncated", field)], json!(true));

                    mon.finish();
                    assert!(rec_field(&rec, |r| r.bufs.is_none()));
                    assert_eq!(rec_str(&rec, field), unit.repeat(limit));
                    assert!(rec_field(&rec, |r| match field {
                        "output" => r.output_truncated,
                        _ => r.reasoning_truncated,
                    }));
                    let d_final = mon.snapshot_id(&rec_id(&rec)).unwrap();
                    let s_final = &mon.snapshot()["requests"][0];
                    assert!(!d_final
                        .as_object()
                        .unwrap()
                        .keys()
                        .any(|k| k.starts_with('_')));
                    assert!(!s_final
                        .as_object()
                        .unwrap()
                        .keys()
                        .any(|k| k.starts_with('_')));
                    assert_eq!(d_final[field].as_str().unwrap(), unit.repeat(limit));
                    assert_eq!(d_final[format!("{}_truncated", field)], json!(true));
                }
            }
        }

        // Multi-character chunk straddling the exact boundary
        let mon = monitor_chars("test-model", 10);
        let rec = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        let chunks = vec![
            json!({"choices": [{"delta": {"content": "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}",
                                            "reasoning_content": "\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f600}\u{1f680}\u{1f525}\u{2728}"}}]}),
            json!({"choices": [{"delta": {"content": "\u{7532}\u{4e59}\u{4e19}\u{4e36}",
                                            "reasoning_content": "\u{1f389}\u{1f38a}\u{1f388}\u{1f381}"}}]}),
            json!({"choices": [{"delta": {"content": "\u{620a}\u{5df1}", "reasoning_content": "\u{1f31f}"}}]}),
        ];
        let _: Vec<Value> = mon.capture(chunks, "openai").collect();
        assert_eq!(
            rec_str(&rec, "output"),
            "\u{4f60}\u{597d}\u{4e16}\u{754c}\u{4f60}\u{597d}\u{4e16}\u{754c}\u{7532}\u{4e59}"
        );
        assert!(rec_field(&rec, |r| r.output_truncated));
        assert_eq!(
            rec_str(&rec, "reasoning"),
            "\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f600}\u{1f680}\u{1f525}\u{2728}\u{1f389}\u{1f38a}"
        );
        assert!(rec_field(&rec, |r| r.reasoning_truncated));
        mon.finish();
    }

    #[test]
    fn tool_call_arguments_truncation_incremental_and_whole() {
        let chars = 16;
        for unit in ["x", "\u{4e2d}", "\u{1f680}"] {
            // Incremental streaming across CHARS - 1, CHARS, CHARS + 1
            let mon = monitor_chars("test-model", chars);
            let rec = mon.begin(
                "/v1/chat/completions",
                &json!({"model": "test-model", "stream": true, "messages": []}),
            );
            let part = |args: &str, with_id: bool| {
                let mut fn_obj = json!({"arguments": args});
                if with_id {
                    fn_obj["name"] = json!("fn");
                }
                let mut delta_call = json!({"index": 0, "function": fn_obj});
                if with_id {
                    delta_call["id"] = json!("c0");
                }
                json!({"choices": [{"delta": {"tool_calls": [delta_call]}}]})
            };
            mon.eat(&rec, "openai", &part(&unit.repeat(10), true));
            mon.eat(&rec, "openai", &part(&unit.repeat(5), false));
            let d1 = mon.snapshot_id(&rec_id(&rec)).unwrap();
            assert_eq!(
                d1["tool_calls"],
                json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(15) }])
            );
            assert_eq!(d1["tool_calls_truncated"], json!(false));

            mon.eat(&rec, "openai", &part(&unit.repeat(1), false));
            let d2 = mon.snapshot_id(&rec_id(&rec)).unwrap();
            assert_eq!(
                d2["tool_calls"],
                json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(16) }])
            );
            assert_eq!(d2["tool_calls_truncated"], json!(false));

            // Empty fragment at exact CHARS must not set truncated
            mon.eat(&rec, "openai", &part("", false));
            assert_eq!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls_truncated"], json!(false));

            // Exceeding CHARS caps arguments and sets truncated
            mon.eat(&rec, "openai", &part(&unit.repeat(3), false));
            let d3 = mon.snapshot_id(&rec_id(&rec)).unwrap();
            assert_eq!(
                d3["tool_calls"],
                json!([{ "id": "c0", "name": "fn", "arguments": unit.repeat(16) }])
            );
            assert_eq!(d3["tool_calls_truncated"], json!(true));
            mon.finish();
            assert_eq!(
                rec_tool_calls(&rec),
                vec![json!({ "id": "c0", "name": "fn", "arguments": unit.repeat(16) })]
            );

            // whole=True via Responses output_item.done at CHARS - 1, CHARS, CHARS + 1
            for (count, expected_cut) in [(15, false), (16, false), (17, true)] {
                let mon = monitor_chars("test-model", chars);
                let rec = mon.begin(
                    "/v1/responses",
                    &json!({"model": "test-model", "stream": true, "input": "hi"}),
                );
                let payload: String = "\u{4f60}".repeat(count);
                let chunks = vec![
                    json!({"type": "response.output_item.added", "output_index": 0,
                           "item": {"type": "function_call", "call_id": "fc1", "name": "run"}}),
                    json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                           "delta": "ab"}),
                    json!({"type": "response.output_item.done", "output_index": 0,
                           "item": {"type": "function_call", "call_id": "fc1", "name": "run",
                                    "arguments": payload}}),
                ];
                let _: Vec<Value> = mon.capture(chunks, "responses").collect();
                let expected: String = payload.chars().take(16).collect();
                assert_eq!(
                    rec_tool_calls(&rec),
                    vec![json!({ "id": "fc1", "name": "run", "arguments": expected })]
                );
                assert_eq!(
                    rec_field(&rec, |r| r.tool_calls_truncated),
                    expected_cut
                );
                mon.finish();
            }

            // whole=True shorter replacement preserves earlier truncation flag and resets buffer length
            let mon = monitor_chars("test-model", chars);
            let rec = mon.begin(
                "/v1/responses",
                &json!({"model": "test-model", "stream": true, "input": "hi"}),
            );
            mon.eat(
                &rec,
                "responses",
                &json!({"type": "response.output_item.added", "output_index": 0,
                        "item": {"type": "function_call", "call_id": "fc2", "name": "run"}}),
            );
            mon.eat(
                &rec,
                "responses",
                &json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                        "delta": "\u{1f680}".repeat(20)}),
            );
            assert!(mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls_truncated"] == json!(true));
            mon.eat(
                &rec,
                "responses",
                &json!({"type": "response.output_item.done", "output_index": 0,
                        "item": {"type": "function_call", "call_id": "fc2", "name": "run",
                                 "arguments": "ok"}}),
            );
            let d_done = mon.snapshot_id(&rec_id(&rec)).unwrap();
            assert_eq!(
                d_done["tool_calls"],
                json!([{ "id": "fc2", "name": "run", "arguments": "ok" }])
            );
            assert_eq!(d_done["tool_calls_truncated"], json!(true));
            mon.eat(
                &rec,
                "responses",
                &json!({"type": "response.function_call_arguments.delta", "output_index": 0,
                        "delta": "!"}),
            );
            assert_eq!(
                mon.snapshot_id(&rec_id(&rec)).unwrap()["tool_calls"][0]["arguments"],
                json!("ok!")
            );
            mon.finish();
        }
    }

    #[test]
    fn detail_and_summary_return_detached_copies() {
        let mon = monitor("test-model");
        let rec = mon.begin(
            "/v1/chat/completions",
            &json!({"model": "test-model", "stream": true, "messages": []}),
        );
        mon.eat(
            &rec,
            "openai",
            &json!({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "type": "function",
                 "function": {"name": "search", "arguments": "{\"q\": \"a"}}]}}],
                "usage": {"completion_tokens": 1},
                "timings": {"generated": 1, "decode_ms": 50.0}}),
        );

        let mut before_detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
        let mut before_summary = mon.snapshot()["requests"][0].clone();
        assert_eq!(
            before_detail["tool_calls"],
            json!([{ "id": "call_1", "name": "search", "arguments": "{\"q\": \"a" }])
        );

        // Subsequent _call() updates slot 0 and adds slot 1
        mon.eat(
            &rec,
            "openai",
            &json!({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "function": {"arguments": "b\"}"}},
                {"index": 1, "id": "call_2", "type": "function",
                 "function": {"name": "fetch", "arguments": "{}"}}]}}]}),
        );

        // Previously returned detail must be completely unchanged
        assert_eq!(
            before_detail["tool_calls"],
            json!([{ "id": "call_1", "name": "search", "arguments": "{\"q\": \"a" }])
        );

        // Mutating returned snapshots must not leak back into the monitor's stored record
        before_detail["tool_calls"][0]["arguments"] = json!("mutated");
        before_detail["tool_calls"]
            .as_array_mut()
            .unwrap()
            .push(json!({"id": "fake", "name": "fake", "arguments": ""}));
        before_detail["usage"]["completion_tokens"] = json!(999);
        before_detail["timings"]["generated"] = json!(999);
        before_summary["usage"]["completion_tokens"] = json!(888);
        before_summary["timings"]["generated"] = json!(888);

        let after_detail = mon.snapshot_id(&rec_id(&rec)).unwrap();
        assert_eq!(
            after_detail["tool_calls"],
            json!([
                { "id": "call_1", "name": "search", "arguments": "{\"q\": \"ab\"}" },
                { "id": "call_2", "name": "fetch", "arguments": "{}" },
            ])
        );
        assert_eq!(after_detail["usage"], json!({"completion_tokens": 1}));
        assert_eq!(after_detail["timings"]["generated"], json!(1));
        mon.finish();
    }

    #[test]
    fn concurrent_snapshot_clear_eat_and_call_are_thread_safe() {
        let mon = Arc::new(monitor("test-model"));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let active_ids: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

        // Python wraps each thread body in try/except and appends the exception to `errors`; the
        // Rust counterpart catches the panic and records its message, so a failed assertion in a
        // worker fails the test instead of dying silently.
        fn record(errors: &Arc<Mutex<Vec<String>>>, payload: Box<dyn std::any::Any + Send>) {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "panic".to_string());
            errors.lock().unwrap().push(msg);
        }

        let mut handles = Vec::new();
        for worker_idx in 0..3 {
            let mon = mon.clone();
            let errors_t = errors.clone();
            let active_ids = active_ids.clone();
            handles.push(std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    for i in 0..40 {
                        let rec = mon.begin(
                            "/v1/chat/completions",
                            &json!({"model": "test-model", "stream": true,
                                    "messages": [{"role": "user", "content": format!("w{}-{}", worker_idx, i)}]}),
                        );
                        {
                            let mut ids = active_ids.lock().unwrap();
                            ids.push(rec_id(&rec));
                            if ids.len() > 16 {
                                let trim = ids.len() - 16;
                                ids.drain(..trim);
                            }
                        }
                        for step in 0..25 {
                            mon.eat(
                                &rec,
                                "openai",
                                &json!({"choices": [{"delta": {
                                    "reasoning_content": "\u{601d}",
                                    "content": format!("t{} ", step),
                                    "tool_calls": [
                                        {"index": 0, "id": format!("c_{}_{}", worker_idx, i),
                                         "type": "function",
                                         "function": {"name": "calc", "arguments": format!("{},", step)}},
                                    ],
                                }}]}),
                            );
                        }
                        {
                            let _g = mon.lock();
                            mon.call(
                                &rec,
                                SlotKey::Index(1),
                                Some(&format!("w_{}_{}", worker_idx, i)),
                                Some("done"),
                                &format!("{{\"ok\":true}}"),
                                true,
                            );
                        }
                        mon.finish();
                    }
                }));
                if let Err(payload) = result {
                    record(&errors_t, payload);
                }
            }));
        }
        let reader_handles: Vec<_> = (0..2)
            .map(|_| {
                let mon = mon.clone();
                let stop = stop.clone();
                let errors_t = errors.clone();
                let active_ids = active_ids.clone();
                std::thread::spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            let snap = mon.snapshot();
                            let encoded = serde_json::to_string(&snap).unwrap();
                            assert!(encoded.contains("requests"));
                            for item in snap["requests"].as_array().unwrap() {
                                assert!(!item
                                    .as_object()
                                    .unwrap()
                                    .keys()
                                    .any(|k| k.starts_with('_')));
                            }
                            let ids: Vec<String> = {
                                let ids = active_ids.lock().unwrap();
                                ids.iter().rev().take(4).rev().cloned().collect()
                            };
                            for rid in ids {
                                if let Some(det) = mon.snapshot_id(&rid) {
                                    serde_json::to_string(&det).unwrap();
                                    assert!(!det.as_object().unwrap().keys().any(|k| k.starts_with('_')));
                                    for call in det["tool_calls"].as_array().unwrap() {
                                        let mut keys: Vec<&String> = call.as_object().unwrap().keys().collect();
                                        keys.sort();
                                        assert_eq!(keys, vec!["arguments", "id", "name"]);
                                    }
                                }
                            }
                        }
                    }));
                    if let Err(payload) = result {
                        record(&errors_t, payload);
                    }
                })
            })
            .collect();
        let cleaner = {
            let mon = mon.clone();
            let stop = stop.clone();
            let errors_t = errors.clone();
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        mon.clear();
                    }
                }));
                if let Err(payload) = result {
                    record(&errors_t, payload);
                }
            })
        };
        for h in handles {
            let _ = h.join();
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for h in reader_handles.into_iter().chain(std::iter::once(cleaner)) {
            let _ = h.join();
        }
        assert!(errors.lock().unwrap().is_empty());
    }
}