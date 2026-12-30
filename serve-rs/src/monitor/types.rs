#[allow(unused_imports)]
use super::*;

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
pub(super) const SUMMARY_SKIP: [&str; 6] =
    ["input", "output", "reasoning", "response", "tools", "tool_calls"];

// ---------------------------------------------------------------------------
// Python-flavoured value helpers
// ---------------------------------------------------------------------------

/// Python's `str(v)`.
#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this renders the recorded values.
pub(super) fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Null => "null".to_string(),
        other => other.to_string(),
    }
}

/// Python's truthiness.
pub(super) fn truthy(v: &Value) -> bool {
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
pub(super) fn truncate(value: &str, limit: usize) -> (String, bool) {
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
pub(super) fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

pub(super) fn round1(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

#[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this timestamps the records.
pub(super) fn epoch_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub(super) fn opt_f64(v: Option<f64>) -> Value {
    match v {
        Some(f) => json!(f),
        None => Value::Null,
    }
}

pub(super) fn opt_i64(v: Option<i64>) -> Value {
    match v {
        Some(i) => json!(i),
        None => Value::Null,
    }
}

pub(super) fn opt_str(v: Option<&str>) -> Value {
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
    pub(super) chunks: Vec<String>,
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this tracks the buffer's fill.
    pub(super) length: usize,
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this caps the buffer.
    pub(super) limit: usize,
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
    pub(super) output: TextBuf,
    pub(super) reasoning: TextBuf,
    pub(super) calls: Vec<TextBuf>,
}

impl Bufs {
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this sets up a record's buffers.
    pub(super) fn new(chars: usize, output: &str, reasoning: &str, calls: &[CallEntry]) -> Self {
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
pub(super) fn line(value: &Value, limit: usize) -> String {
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
pub(super) fn schema_type(spec: &Value) -> String {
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
pub(super) fn offered(tools: &Value) -> Vec<Value> {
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
pub(super) fn argument_text(value: &Value) -> String {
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
pub(super) fn slot_key(v: &Value) -> SlotKey {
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
    pub(super) clock: Instant,
    pub(super) cleared: bool,
    /// Python's `_bufs`: None once [`Monitor::finish`] has materialised them.
    pub(super) bufs: Option<Bufs>,
    /// Python's `_slots`: a slot to its index in `tool_calls`.
    #[allow(dead_code)] // staged: the monitor's request-capture recording rides the service wiring; this indexes the recorded tool calls.
    pub(super) slots: IndexMap<SlotKey, usize>,
}

/// A record shared between the monitor's deque and the caller's thread, as Python's dict is.
pub type RecordHandle = Arc<Mutex<Record>>;

