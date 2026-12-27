//! Prometheus text exposition format (0.0.4) for GET /metrics.
//!
//! Mirrors `serve/prometheus.py`. Every metric is named `basalt_*` in Prometheus's own convention
//! (underscores, the unit in the name, `_total` on counters); a dashboard built for another engine's
//! names maps onto them with relabeling rules.
//!
//! This is the PURE layer: [`Histogram`], [`PromStats`], [`Peaks`], [`wants_prometheus`] and
//! [`render_prometheus`]. `prom_entries` / `note_peaks` need the Router (`router.metrics`,
//! `replicas_for`, the turn queue) and land with p4-ops / p4-router-service.
//!
//! Deviations from the Python, all documented at the sites:
//! - [`num`] renders a float with Rust's `Display`, which never switches to scientific notation,
//!   where Python's `repr(float)` does at |x| >= 1e16 or < 1e-4. Both are valid Prometheus samples;
//!   the bucket bounds (>= 0.002) and the latency figures stay in the plain range.
//! - Python's `int(x or 0)` / `float(x or 0.0)` coercions treat a non-numeric JSON value as the
//!   default; the metrics dicts are built from numbers and nulls, so this is not observable.
//! - `basalt_conversation_disk_bytes` is emitted with a 0 when `disk_files` is present but
//!   `disk_bytes` is absent, where Python would raise `KeyError`; the engine always emits both.
//! - Python's `type(x) is int` checks become serde_json's integer-only `as_i64` (a float or a bool
//!   is excluded, matching the Python type check).

use std::sync::Mutex;

use indexmap::IndexMap;
use serde_json::{Map, Value};

pub const CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

pub const TTFT_BUCKETS: [f64; 12] =
    [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0];
pub const E2E_BUCKETS: [f64; 11] =
    [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0];
pub const TPOT_BUCKETS: [f64; 9] =
    [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0];
// arrival to the first read of the prompt: most requests wait no time, a full server makes them wait minutes
pub const QUEUE_BUCKETS: [f64; 16] = [
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];
// why the KV pool answered a request: its prompt could not be backed ("admit", a 400), or a running
// request could not grow while every running request waited for room ("grow", ended with an error,
// its conversation kept)
pub const KV_REFUSALS: [&str; 2] = ["admit", "grow"];
pub const STATES: [&str; 6] =
    ["idle", "reading", "generating", "loading", "asleep", "unloaded"];

/// Bytes in a mebibyte, the unit the engine's `*_mib` figures and the expert RAM budget use.
const MIB_BYTES: i64 = 1 << 20;

// ---------------------------------------------------------------------------
// Histogram
// ---------------------------------------------------------------------------

/// A cumulative Prometheus histogram with fixed upper bounds.
#[derive(Clone, Debug)]
pub struct Histogram {
    buckets: Vec<f64>,
    // len(buckets) + 1: one cumulative count per bound, plus the +Inf total.
    counts: Vec<i64>,
    sum: f64,
    count: i64,
}

impl Histogram {
    pub fn new(buckets: &[f64]) -> Self {
        let mut counts = Vec::with_capacity(buckets.len() + 1);
        counts.resize(buckets.len() + 1, 0);
        Histogram {
            buckets: buckets.to_vec(),
            counts,
            sum: 0.0,
            count: 0,
        }
    }

    pub fn observe(&mut self, value: f64) {
        if !value.is_finite() || value < 0.0 {
            return;
        }
        self.sum += value;
        self.count += 1;
        for (i, &bound) in self.buckets.iter().enumerate() {
            if value <= bound {
                self.counts[i] += 1;
            }
        }
        let last = self.counts.len() - 1;
        self.counts[last] += 1;
    }

    pub fn snapshot(&self) -> HistSnap {
        HistSnap {
            buckets: self.buckets.clone(),
            counts: self.counts.clone(),
            sum: self.sum,
            count: self.count,
        }
    }
}

/// One histogram's figures as rendered: its bounds, its cumulative counts, its sum and its count.
#[derive(Clone, Debug)]
pub struct HistSnap {
    pub buckets: Vec<f64>,
    pub counts: Vec<i64>,
    pub sum: f64,
    pub count: i64,
}

// ---------------------------------------------------------------------------
// PromStats
// ---------------------------------------------------------------------------

/// A finished request's figures, as `PromStats::record` takes them. Python's keyword-only arguments.
#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    pub finish: Option<&'a str>,
    pub ttft_s: Option<f64>,
    pub duration_s: Option<f64>,
    pub decode_ms: Option<f64>,
    pub output_tokens: i64,
    pub drafts_offered: Option<i64>,
    pub drafts_accepted: Option<i64>,
    pub queue_s: Option<f64>,
    pub kv_refused: Option<&'a str>,
}

/// Per-service cumulative counters and latency histograms for Prometheus.
#[derive(Clone, Debug)]
pub struct PromStats {
    pub ttft: Histogram,
    pub e2e: Histogram,
    pub tpot: Histogram,
    pub queue: Histogram,
    kv_refused: IndexMap<String, i64>,
    finished: IndexMap<String, i64>,
    drafts_offered: i64,
    drafts_accepted: i64,
}

impl PromStats {
    pub fn new() -> Self {
        let mut kv_refused = IndexMap::new();
        for reason in KV_REFUSALS {
            kv_refused.insert(reason.to_string(), 0);
        }
        PromStats {
            ttft: Histogram::new(&TTFT_BUCKETS),
            e2e: Histogram::new(&E2E_BUCKETS),
            tpot: Histogram::new(&TPOT_BUCKETS),
            queue: Histogram::new(&QUEUE_BUCKETS),
            kv_refused,
            finished: IndexMap::new(),
            drafts_offered: 0,
            drafts_accepted: 0,
        }
    }

    pub fn record(&mut self, r: Record) {
        // Python's `reason = finish or "unknown"`: a missing or empty finish reason is "unknown".
        let reason = match r.finish {
            Some(s) if !s.is_empty() => s,
            _ => "unknown",
        };
        if let Some(queue_s) = r.queue_s {
            // only a request the engine began to read
            self.queue.observe(queue_s.max(0.0));
        }
        if let Some(k) = r.kv_refused {
            if let Some(slot) = self.kv_refused.get_mut(k) {
                *slot += 1;
            }
        }
        *self.finished.entry(reason.to_string()).or_insert(0) += 1;
        if let Some(ttft_s) = r.ttft_s {
            self.ttft.observe(ttft_s);
        }
        if let Some(duration_s) = r.duration_s {
            self.e2e.observe(duration_s);
        }
        if r.output_tokens > 0 {
            if let Some(decode_ms) = r.decode_ms {
                if decode_ms > 0.0 {
                    self.tpot.observe((decode_ms / 1000.0) / r.output_tokens as f64);
                }
            }
        }
        // Python's `if drafts_offered:` — a missing or zero count is skipped.
        if let Some(n) = r.drafts_offered {
            if n != 0 {
                self.drafts_offered += n;
            }
        }
        if let Some(n) = r.drafts_accepted {
            if n != 0 {
                self.drafts_accepted += n;
            }
        }
    }

    pub fn snapshot(&self) -> PromSnapshot {
        PromSnapshot {
            ttft: self.ttft.snapshot(),
            e2e: self.e2e.snapshot(),
            tpot: self.tpot.snapshot(),
            queue: self.queue.snapshot(),
            kv_refused: self.kv_refused.clone(),
            finished: self.finished.clone(),
            drafts_offered: self.drafts_offered,
            drafts_accepted: self.drafts_accepted,
            // The engine-level facts below are merged in by the router's `prom_snapshot`; a bare
            // PromStats carries none of them.
            preemptions: None,
            expert_lookups: None,
            accept_pos: None,
            conversation_totals: None,
        }
    }
}

impl Default for PromStats {
    fn default() -> Self {
        Self::new()
    }
}

/// Times a running request was preempted (its KV cells moved to RAM to make room) since the engine
/// started.
#[derive(Clone, Copy, Debug)]
pub struct PreemptionFacts {
    pub count: i64,
    pub seconds: f64,
}

/// Conversation-cache restore totals from the engine's RESTORE line.
#[derive(Clone, Copy, Debug, Default)]
pub struct ConvTotals {
    pub restores: i64,
    pub restored_tokens: i64,
    pub restored_ms: f64,
}

/// What [`render_prometheus`] needs from a service: its [`PromStats`] figures plus, when the router
/// has merged them in, the engine's own counters.
#[derive(Clone, Debug)]
pub struct PromSnapshot {
    pub ttft: HistSnap,
    pub e2e: HistSnap,
    pub tpot: HistSnap,
    pub queue: HistSnap,
    pub kv_refused: IndexMap<String, i64>,
    pub finished: IndexMap<String, i64>,
    pub drafts_offered: i64,
    pub drafts_accepted: i64,
    pub preemptions: Option<PreemptionFacts>,
    pub expert_lookups: Option<IndexMap<String, i64>>,
    /// Per 1-based draft position: `[accepted, offered]`.
    pub accept_pos: Option<Vec<[i64; 2]>>,
    pub conversation_totals: Option<ConvTotals>,
}

impl PromSnapshot {
    /// Reads back the JSON prom snapshot the report seams state — `ServiceCore::prom_snapshot`'s
    /// `prom_base_value` figures merged with the console's `prom_totals`, the conversation totals
    /// and the preemption facts — so the text renderer, which reads the typed figures, can serve
    /// what the router's `prom_entries` states. handler.py's renderer reads the same JSON with
    /// `p.get`/`p[...]`; this is the typed half of that contract.
    ///
    /// Graceful degradation mirrors Python: a figure the snapshot does not state reads as its
    /// default — an absent histogram as zero counts, an absent counter block as empty, and the
    /// optional facts (`preemptions`, `expert_lookups`, `accept_pos`, `conversation_totals`) as
    /// `None`, which [`render_prometheus`] skips exactly as Python's `if p.get(...)` skips a
    /// missing key.
    pub fn from_value(value: &Value) -> Self {
        // `hist_value` states one histogram as `[buckets, counts, sum, count]`.
        let hist = |key: &str| -> HistSnap {
            let array = value.get(key).and_then(Value::as_array);
            let floats = |at: usize| -> Vec<f64> {
                array
                    .and_then(|a| a.get(at))
                    .and_then(Value::as_array)
                    .map(|items| items.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default()
            };
            let ints = |at: usize| -> Vec<i64> {
                array
                    .and_then(|a| a.get(at))
                    .and_then(Value::as_array)
                    .map(|items| items.iter().filter_map(Value::as_i64).collect())
                    .unwrap_or_default()
            };
            HistSnap {
                buckets: floats(0),
                counts: ints(1),
                sum: array.and_then(|a| a.get(2)).and_then(Value::as_f64).unwrap_or(0.0),
                count: array
                    .and_then(|a| a.get(3))
                    .and_then(Value::as_i64)
                    .unwrap_or(0),
            }
        };
        // A counter block states as `{"name": count}`; an absent block is empty, as Python's
        // `.get(name, 0)` reads it.
        let counters = |key: &str| -> IndexMap<String, i64> {
            let mut block = IndexMap::new();
            if let Some(object) = value.get(key).and_then(Value::as_object) {
                for (name, count) in object {
                    if let Some(count) = count.as_i64() {
                        block.insert(name.clone(), count);
                    }
                }
            }
            block
        };
        let total = |key: &str| value.get(key).and_then(Value::as_i64).unwrap_or(0);
        let facts = |key: &str, count_key: &str, seconds_key: &str| -> Option<(i64, f64)> {
            let object = value.get(key)?.as_object()?;
            Some((
                object.get(count_key)?.as_i64()?,
                object.get(seconds_key)?.as_f64()?,
            ))
        };
        PromSnapshot {
            ttft: hist("ttft"),
            e2e: hist("e2e"),
            tpot: hist("tpot"),
            queue: hist("queue"),
            kv_refused: counters("kv_refused"),
            finished: counters("finished"),
            drafts_offered: total("drafts_offered"),
            drafts_accepted: total("drafts_accepted"),
            preemptions: facts("preemptions", "count", "seconds")
                .map(|(count, seconds)| PreemptionFacts { count, seconds }),
            expert_lookups: value
                .get("expert_lookups")
                .and_then(Value::as_object)
                .map(|object| {
                    let mut lookups = IndexMap::new();
                    for (name, count) in object {
                        if let Some(count) = count.as_i64() {
                            lookups.insert(name.clone(), count);
                        }
                    }
                    lookups
                }),
            accept_pos: value
                .get("accept_pos")
                .and_then(Value::as_array)
                .map(|rows| {
                    rows.iter()
                        .filter_map(|row| {
                            let row = row.as_array()?;
                            Some([row.first()?.as_i64()?, row.get(1)?.as_i64()?])
                        })
                        .collect()
                }),
            conversation_totals: value
                .get("conversation_totals")
                .and_then(Value::as_object)
                .map(|object| ConvTotals {
                    restores: object.get("restores").and_then(Value::as_i64).unwrap_or(0),
                    restored_tokens: object
                        .get("restored_tokens")
                        .and_then(Value::as_i64)
                        .unwrap_or(0),
                    restored_ms: object
                        .get("restored_ms")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.0),
                }),
        }
    }
}

// ---------------------------------------------------------------------------
// Peaks
// ---------------------------------------------------------------------------

/// High-water marks since the server started, per model: the most each figure has been, as sampled
/// once a second and at every scrape. Never reset (an engine restart keeps them); restart the server
/// to start over.
#[derive(Debug, Default)]
pub struct Peaks {
    values: Mutex<IndexMap<String, IndexMap<String, i64>>>,
}

/// The figure names a model's high-water marks carry, as the engine's own slots report them.
/// A declarative mirror of Python's `Peaks.FIGURES`; the router's peak sampler names them.
#[allow(dead_code)]
pub const PEAK_FIGURES: [&str; 3] = ["running", "waiting", "kv_used_tokens"];

impl Peaks {
    pub fn new() -> Self {
        Self::default()
    }

    /// Raise `model`'s marks to `figures` where they are higher; its marks after.
    pub fn note(&self, model: &str, figures: &[(&str, Option<i64>)]) -> IndexMap<String, i64> {
        let mut values = self.values.lock().unwrap();
        let mine = values.entry(model.to_string()).or_default();
        for (k, v) in figures {
            // Python's `isinstance(v, int)`: a missing figure is skipped.
            if let Some(v) = v {
                if *v > *mine.get(*k).unwrap_or(&-1) {
                    mine.insert(k.to_string(), *v);
                }
            }
        }
        mine.clone()
    }

    /// The model's marks as they stand — a `dict(mine)` read, for the tests' assertions and the
    /// handler's peak rendering.
    pub fn marks_of(&self, model: &str) -> IndexMap<String, i64> {
        self.values.lock().unwrap().get(model).cloned().unwrap_or_default()
    }
}

// ---------------------------------------------------------------------------
// Content negotiation
// ---------------------------------------------------------------------------

/// True when the request asks for Prometheus text format via `?format=prometheus` or an Accept
/// header. Mirrors `wants_prometheus` in `prometheus.py`.
pub fn wants_prometheus(accept: Option<&str>, query_format: Option<&str>) -> bool {
    let qf = query_format.unwrap_or("").to_lowercase();
    if qf == "prometheus" || qf == "prom" || qf == "openmetrics" {
        return true;
    }
    let accept = match accept {
        Some(a) => a,
        None => return false,
    };
    let mut best_prom = -1.0f64;
    let mut best_json = -1.0f64;
    for part in accept.split(',') {
        let items: Vec<&str> = part
            .split(';')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if items.is_empty() {
            continue;
        }
        let mime = items[0].to_lowercase();
        let mut q = 1.0f64;
        for param in &items[1..] {
            if let Some(rest) = param.to_lowercase().strip_prefix("q=") {
                // Python's `float(param[2:])`, a ValueError becoming 0.0. Rust's parser also takes
                // "inf"/"nan", as Python's does; it is stricter about a leading sign on "inf".
                q = rest.trim().parse::<f64>().unwrap_or(0.0);
            }
        }
        if q <= 0.0 {
            continue;
        }
        if mime == "text/plain" || mime == "application/openmetrics-text" {
            best_prom = best_prom.max(q);
        } else if mime == "application/json" {
            best_json = best_json.max(q);
        }
    }
    best_prom > 0.0 && best_prom >= best_json
}

// ---------------------------------------------------------------------------
// The text-format builders
// ---------------------------------------------------------------------------

/// Escapes a label value for the text format: backslash, quote and newline.
fn esc(v: &str) -> String {
    v.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// Renders a label list, or the empty string for none.
fn labels(pairs: &[(String, String)]) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let mut out = String::from("{");
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(k);
        out.push_str("=\"");
        out.push_str(&esc(v));
        out.push_str("\"");
    }
    out.push('}');
    out
}

/// A sample value: an integer or a float, rendered the way Prometheus wants.
#[derive(Clone, Copy, Debug)]
pub enum PromValue {
    Int(i64),
    Float(f64),
}

/// Mirrors `_num` in `prometheus.py`.
///
/// Deviation: Python's `repr(float)` switches to scientific notation at |x| >= 1e16 or < 1e-4, and
/// Rust's `Display` never does; both are valid samples, and the rendered figures stay in the plain
/// range. Python's `isinstance(v, bool)` branch has no Rust counterpart — a bool reaches this as an
/// [`PromValue::Int`], which renders "1"/"0" the same way.
fn num(v: &PromValue) -> String {
    match v {
        PromValue::Int(i) => i.to_string(),
        PromValue::Float(f) => {
            if f.is_nan() {
                "NaN".to_string()
            } else if f.is_infinite() {
                if *f > 0.0 {
                    "+Inf".to_string()
                } else {
                    "-Inf".to_string()
                }
            } else if *f == 0.0 {
                "0".to_string()
            } else {
                format!("{}", f)
            }
        }
    }
}

/// Collects samples by metric family so each `# HELP` / `# TYPE` is emitted exactly once. Mirrors
/// `_Builder` in `prometheus.py`; the family order is the insertion order, as Python's `_order` is.
#[derive(Debug, Default)]
struct Builder {
    families: IndexMap<String, Family>,
}

#[derive(Debug)]
struct Family {
    kind: String,
    help: String,
    lines: Vec<String>,
}

impl Builder {
    fn add(
        &mut self,
        name: &str,
        kind: &str,
        help_text: &str,
        pairs: &[(String, String)],
        value: PromValue,
    ) {
        let family = self.families.entry(name.to_string()).or_insert_with(|| Family {
            kind: kind.to_string(),
            help: help_text.to_string(),
            lines: Vec::new(),
        });
        family
            .lines
            .push(format!("{}{} {}", name, labels(pairs), num(&value)));
    }

    fn add_histogram(
        &mut self,
        name: &str,
        help_text: &str,
        pairs: &[(String, String)],
        snap: &HistSnap,
    ) {
        let family = self
            .families
            .entry(name.to_string())
            .or_insert_with(|| Family {
                kind: "histogram".to_string(),
                help: help_text.to_string(),
                lines: Vec::new(),
            });
        for (i, &bound) in snap.buckets.iter().enumerate() {
            let mut l = pairs.to_vec();
            l.push(("le".to_string(), num(&PromValue::Float(bound))));
            family
                .lines
                .push(format!("{}_bucket{} {}", name, labels(&l), snap.counts[i]));
        }
        let mut l = pairs.to_vec();
        l.push(("le".to_string(), "+Inf".to_string()));
        let inf_count = *snap.counts.last().unwrap_or(&0);
        family
            .lines
            .push(format!("{}_bucket{} {}", name, labels(&l), inf_count));
        family.lines.push(format!(
            "{}_sum{} {}",
            name,
            labels(pairs),
            num(&PromValue::Float(snap.sum))
        ));
        family.lines.push(format!(
            "{}_count{} {}",
            name,
            labels(pairs),
            snap.count
        ));
    }

    fn render(&self) -> String {
        let mut out: Vec<String> = Vec::new();
        for (name, family) in &self.families {
            out.push(format!("# HELP {} {}", name, family.help));
            out.push(format!("# TYPE {} {}", name, family.kind));
            out.extend(family.lines.iter().cloned());
        }
        let mut text = out.join("\n");
        text.push('\n');
        text
    }
}

// ---------------------------------------------------------------------------
// Value readers over a metrics dict
// ---------------------------------------------------------------------------

fn obj<'a>(v: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// The same over a map already in hand.
fn obj_map<'a>(v: &'a Map<String, Value>, key: &str) -> Option<&'a Map<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// Python's `int(m.get(key) or default)`: a missing or null figure is the default, a number is
/// truncated toward zero.
fn int_or(m: &Map<String, Value>, key: &str, default: i64) -> i64 {
    match m.get(key) {
        Some(Value::Number(n)) => n
            .as_i64()
            .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        _ => default,
    }
}

/// Python's `float(m.get(key) or default)`.
fn float_or(m: &Map<String, Value>, key: &str, default: f64) -> f64 {
    match m.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        _ => default,
    }
}

/// Python's `int(x)` over a present figure: a number truncates toward zero, anything else is absent.
fn int_val(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => Some(
            n.as_i64()
                .unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        ),
        _ => None,
    }
}

/// Python's `type(x) is int`: a JSON integer only — a float or a bool does not count.
fn strict_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            n.as_i64().or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()))
        }
        _ => None,
    }
}

/// A figure present and not null, as its own integer.
fn int_field(m: &Map<String, Value>, key: &str) -> Option<PromValue> {
    m.get(key).filter(|v| !v.is_null()).and_then(int_val).map(PromValue::Int)
}

/// The model label list every per-model metric carries.
fn model_labels(model: &str) -> Vec<(String, String)> {
    vec![("model_name".to_string(), model.to_string())]
}

/// `base` with one more label appended.
fn with_label(base: &[(String, String)], k: &str, v: &str) -> Vec<(String, String)> {
    let mut out = base.to_vec();
    out.push((k.to_string(), v.to_string()));
    out
}

// ---------------------------------------------------------------------------
// render_prometheus
// ---------------------------------------------------------------------------

/// Renders one or more `(metrics_dict, prom_stats_snapshot)` pairs in Prometheus 0.0.4 text format.
/// Mirrors `render_prometheus` in `prometheus.py`.
pub fn render_prometheus(entries: &[(Value, PromSnapshot)]) -> String {
    let mut b = Builder::default();
    let mut hw_emitted = false;

    for (m, p) in entries {
        let empty = Map::new();
        let engine = obj(m, "engine").unwrap_or(&empty);
        let live = obj(m, "live").unwrap_or(&empty);
        let slots = obj_map(live, "slots").unwrap_or(&empty);
        let totals = obj(m, "totals").unwrap_or(&empty);
        // Python's `str(engine.get("model") or "default")`: a missing or empty model is "default".
        let model = engine
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("default")
            .to_string();
        let ml = model_labels(&model);

        // ---- requests and tokens: gauges and counters ----
        let running = int_or(slots, "active", 0);
        let waiting = int_or(live, "queued", 0);
        b.add(
            "basalt_requests_running",
            "gauge",
            "Number of requests currently running.",
            &ml,
            PromValue::Int(running),
        );
        b.add(
            "basalt_requests_waiting",
            "gauge",
            "Number of requests waiting to be processed.",
            &ml,
            PromValue::Int(waiting),
        );
        b.add(
            "basalt_request_slots",
            "gauge",
            "Number of requests the model can run at once (its batch slots).",
            &ml,
            PromValue::Int(int_or(slots, "total", 1)),
        );
        if let Some(v) = live.get("preempted").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_requests_preempted",
                    "gauge",
                    "Number of running requests preempted now: their KV cells wait in RAM for room \
                     in the KV pool (counted in basalt_requests_running).",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(pre) = &p.preemptions {
            b.add(
                "basalt_preemptions_total",
                "counter",
                "Times a running request was preempted (its KV cells moved to RAM to make room) \
                 since the engine started.",
                &ml,
                PromValue::Int(pre.count),
            );
            b.add(
                "basalt_preemption_seconds_total",
                "counter",
                "Time requests spent preempted since the engine started, in seconds, summed over \
                 requests.",
                &ml,
                PromValue::Float(pre.seconds),
            );
        }
        for reason in KV_REFUSALS {
            let n = *p.kv_refused.get(reason).unwrap_or(&0);
            b.add(
                "basalt_kv_refused_total",
                "counter",
                "Requests answered with an error because the KV pool had no room: admit (the prompt \
                 could not be backed, a 400) or grow (a running request could not grow).",
                &with_label(&ml, "reason", reason),
                PromValue::Int(n),
            );
        }
        let kv = obj_map(live, "kv").unwrap_or(&empty);
        if let Some(v) = kv.get("used_tokens").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_kv_cache_used_tokens",
                    "gauge",
                    "Tokens of context the running requests hold in the KV cache on the GPUs.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(v) = kv.get("capacity_tokens").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_kv_cache_capacity_tokens",
                    "gauge",
                    "Tokens of context all requests together can hold in the KV cache before one \
                     is refused (the elastic KV's ceiling, which moves with the expert cache).",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        if let Some(peaks) = obj(m, "peaks") {
            for (key, name, what) in [
                (
                    "running",
                    "basalt_requests_running_peak",
                    "basalt_requests_running",
                ),
                (
                    "waiting",
                    "basalt_requests_waiting_peak",
                    "basalt_requests_waiting",
                ),
                (
                    "kv_used_tokens",
                    "basalt_kv_cache_used_tokens_peak",
                    "basalt_kv_cache_used_tokens",
                ),
            ] {
                if let Some(v) = peaks.get(key).filter(|v| !v.is_null()) {
                    if let Some(n) = int_val(v) {
                        b.add(
                            name,
                            "gauge",
                            &format!(
                                "The most {} has been since the server started (sampled each \
                                 second and at each scrape).",
                                what
                            ),
                            &ml,
                            PromValue::Int(n),
                        );
                    }
                }
            }
        }

        let prompt_tok = int_or(totals, "prompt", 0);
        let reused_tok = int_or(totals, "reused", 0);
        let gen_tok = int_or(totals, "written", 0);
        b.add(
            "basalt_prompt_tokens_total",
            "counter",
            "Number of prefill tokens processed.",
            &ml,
            PromValue::Int(prompt_tok),
        );
        b.add(
            "basalt_generation_tokens_total",
            "counter",
            "Number of generation tokens processed.",
            &ml,
            PromValue::Int(gen_tok),
        );
        b.add(
            "basalt_prefix_cache_hit_tokens_total",
            "counter",
            "Number of prefix cache hit tokens.",
            &ml,
            PromValue::Int(reused_tok),
        );
        b.add(
            "basalt_prefix_cache_query_tokens_total",
            "counter",
            "Number of prefix cache queried tokens.",
            &ml,
            PromValue::Int(prompt_tok),
        );

        // Python sorts the finish reasons; the order is the reason's, not the arrival's.
        let mut finished: Vec<(&String, &i64)> = p.finished.iter().collect();
        finished.sort_by_key(|(k, _)| k.as_str());
        for (reason, count) in finished {
            b.add(
                "basalt_requests_finished_total",
                "counter",
                "Count of finished requests by finish reason.",
                &with_label(&ml, "finished_reason", reason),
                PromValue::Int(*count),
            );
        }

        b.add(
            "basalt_draft_tokens_total",
            "counter",
            "Total number of speculative draft tokens proposed.",
            &ml,
            PromValue::Int(p.drafts_offered),
        );
        b.add(
            "basalt_draft_tokens_accepted_total",
            "counter",
            "Total number of speculative draft tokens accepted.",
            &ml,
            PromValue::Int(p.drafts_accepted),
        );

        // ---- latency histograms ----
        b.add_histogram(
            "basalt_time_to_first_token_seconds",
            "Histogram of time to first token in seconds.",
            &ml,
            &p.ttft,
        );
        b.add_histogram(
            "basalt_request_duration_seconds",
            "Histogram of end to end request latency in seconds.",
            &ml,
            &p.e2e,
        );
        b.add_histogram(
            "basalt_time_per_output_token_seconds",
            "Histogram of time per output token in seconds.",
            &ml,
            &p.tpot,
        );
        b.add_histogram(
            "basalt_request_queue_time_seconds",
            "Histogram of time from a request's arrival to the start of its prompt read in seconds.",
            &ml,
            &p.queue,
        );

        // ---- Basalt-specific engine metrics ----
        let cur_state = live
            .get("state")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("idle")
            .to_string();
        for st in STATES {
            let one = i64::from(cur_state == st);
            b.add(
                "basalt_model_state",
                "gauge",
                "Current model state (1 for active state).",
                &with_label(&ml, "state", st),
                PromValue::Int(one),
            );
        }
        b.add(
            "basalt_decode_tokens_per_second",
            "gauge",
            "Current live decode throughput in tokens per second.",
            &ml,
            PromValue::Float(float_or(live, "tok_s", 0.0)),
        );
        b.add(
            "basalt_prefill_tokens_per_second",
            "gauge",
            "Current live prefill throughput in tokens per second.",
            &ml,
            PromValue::Float(float_or(live, "prefill_tok_s_mean", 0.0)),
        );
        b.add(
            "basalt_max_context_tokens",
            "gauge",
            "Configured maximum context length in tokens.",
            &ml,
            PromValue::Int(int_or(engine, "max_context", 0)),
        );
        b.add(
            "basalt_prompt_seconds_total",
            "counter",
            "Total time spent in prompt processing in seconds.",
            &ml,
            PromValue::Float(float_or(totals, "prompt_ms", 0.0) / 1000.0),
        );
        b.add(
            "basalt_decode_seconds_total",
            "counter",
            "Total time spent in token generation in seconds.",
            &ml,
            PromValue::Float(float_or(totals, "decode_ms", 0.0) / 1000.0),
        );
        // The expert spill: a dict of {bytes, experts}, or a bare expert count.
        let mut spill_experts: Option<i64> = None;
        let mut spill_bytes: Option<i64> = None;
        match engine.get("spill") {
            Some(Value::Object(sp)) => {
                spill_bytes = sp.get("bytes").and_then(int_val);
                spill_experts = sp.get("experts").and_then(int_val);
            }
            Some(v) if !v.is_null() => spill_experts = int_val(v),
            _ => {}
        }
        if let Some(n) = spill_experts {
            b.add(
                "basalt_experts_spilled",
                "gauge",
                "Number of routed experts spilled to disk.",
                &ml,
                PromValue::Int(n),
            );
        }
        if let Some(n) = spill_bytes {
            b.add(
                "basalt_experts_spilled_bytes",
                "gauge",
                "Bytes of routed experts spilled to disk.",
                &ml,
                PromValue::Int(n),
            );
        }
        if let Some(v) = engine.get("expert_total").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_experts",
                    "gauge",
                    "Total number of routed experts.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }
        // Python's `type(resident_mib) is int and resident_mib >= 0`.
        if let Some(v) = engine.get("ram_experts_mib") {
            if let Some(n) = strict_int(v).filter(|n| *n >= 0) {
                b.add(
                    "basalt_ram_experts_bytes",
                    "gauge",
                    "Bytes of expert data the model holds in RAM, rounded down to MiB.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        if let Some(v) = engine.get("resident_budget_requested_bytes") {
            if let Some(n) = strict_int(v).filter(|n| *n >= 0) {
                b.add(
                    "basalt_resident_budget_requested_bytes",
                    "gauge",
                    "Explicit expert RAM budget requested at engine startup, in bytes.",
                    &ml,
                    PromValue::Int(n),
                );
            }
        }

        if let Some(lookups) = &p.expert_lookups {
            for tier in ["vram", "peer", "ram", "ssd"] {
                if let Some(v) = lookups.get(tier) {
                    b.add(
                        "basalt_expert_lookups_total",
                        "counter",
                        "Total routed expert lookups served by tier since the engine started.",
                        &with_label(&ml, "tier", tier),
                        PromValue::Int(*v),
                    );
                }
            }
        }

        // Python's `if accept_pos:` — an empty list is skipped.
        if let Some(pos_list) = p.accept_pos.as_ref().filter(|l| !l.is_empty()) {
            for (idx, pair) in pos_list.iter().enumerate() {
                let pos = idx + 1;
                let (acc, off) = (pair[0], pair[1]);
                let pl = with_label(&ml, "position", &pos.to_string());
                b.add(
                    "basalt_draft_position_offered_total",
                    "counter",
                    "Total speculative draft tokens proposed at each 1-based draft position since \
                     the engine started.",
                    &pl,
                    PromValue::Int(off),
                );
                b.add(
                    "basalt_draft_position_accepted_total",
                    "counter",
                    "Total speculative draft tokens accepted at each 1-based draft position since \
                     the engine started.",
                    &pl,
                    PromValue::Int(acc),
                );
            }
        }

        let conv = obj(m, "conversation").unwrap_or(&empty);
        if let Some(v) = int_field(conv, "parked") {
            b.add(
                "basalt_conversation_cache_parked",
                "gauge",
                "Number of conversations currently parked in the conversation cache.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "bytes") {
            b.add(
                "basalt_conversation_cache_bytes",
                "gauge",
                "Bytes currently held in the conversation cache.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "evictions") {
            b.add(
                "basalt_conversation_cache_evictions_total",
                "counter",
                "Conversations evicted from the conversation cache since the engine started.",
                &ml,
                v,
            );
        }
        if let Some(v) = int_field(conv, "refused") {
            b.add(
                "basalt_conversation_parking_refused_total",
                "counter",
                "Conversation-cache parkings refused by RAM admission since the engine started.",
                &ml,
                v,
            );
        }
        // The park path's decisions in the CONV line's own words: `refused=` above stays the
        // RAM-admission total, and these name the gate that decided each one - the two paths that
        // never asked admission among them.
        for decision in [
            "refused_no_telemetry",
            "refused_guard",
            "refused_short",
            "not_stored",
            "yield_short",
        ] {
            if let Some(v) = int_field(conv, decision) {
                b.add(
                    "basalt_conversation_parking_decisions_total",
                    "counter",
                    "Conversation-cache parks by the decision that ended them, in the engine's CONV \
                     words: which admission gate refused, or the path that never asked admission.",
                    &with_label(&ml, "decision", decision),
                    v,
                );
            }
        }
        // The page-lock's own figures, in bytes from the line's MiB: a park whose lock was refused
        // still parked, only slower to bring back, and without these two numbers the difference
        // between the two is invisible.
        if let Some(v) = conv.get("locked_mib").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_conversation_cache_locked_bytes",
                    "gauge",
                    "Bytes of parked K/V the conversation cache holds page-locked right now.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        if let Some(v) = conv.get("lock_skipped_mib").filter(|v| !v.is_null()) {
            if let Some(n) = int_val(v) {
                b.add(
                    "basalt_conversation_cache_lock_skipped_bytes_total",
                    "counter",
                    "Bytes of parked K/V the lock cap or the OS left unlocked since the engine \
                     started.",
                    &ml,
                    PromValue::Int(n.saturating_mul(MIB_BYTES)),
                );
            }
        }
        // The disk tier's own figures: a write or a read that went to disk is not the RAM tier's
        // business, and a counter that mixes the two cannot tell a tier that is working from one
        // that is being refused.
        // Python emits `disk_bytes` beside `disk_files`, raising KeyError if it is absent; the
        // engine always emits both, so a 0 stands in for the missing figure here.
        if let Some(v) = int_field(conv, "disk_files") {
            b.add(
                "basalt_conversation_disk_conversations",
                "gauge",
                "Conversations of this model the disk tier keeps.",
                &ml,
                v,
            );
            let bytes = int_field(conv, "disk_bytes").unwrap_or(PromValue::Int(0));
            b.add(
                "basalt_conversation_disk_bytes",
                "gauge",
                "Bytes of this model's conversation files on disk.",
                &ml,
                bytes,
            );
        }
        for (key, name, help) in [
            (
                "disk_counted",
                "basalt_conversation_disk_counted_bytes",
                "Bytes the disk tier's budget holds, every setting's files included.",
            ),
            (
                "disk_budget",
                "basalt_conversation_disk_budget_bytes",
                "The disk tier's byte budget (--conversation-cache-disk-mib).",
            ),
            (
                "disk_written",
                "basalt_conversation_disk_writes_total",
                "Conversations the disk tier wrote since the engine started.",
            ),
            (
                "disk_written_bytes",
                "basalt_conversation_disk_written_bytes_total",
                "Bytes the disk tier's writes put in its folder since the engine started.",
            ),
            (
                "disk_whole_bytes",
                "basalt_conversation_disk_whole_bytes_total",
                "Bytes those conversations hold, the shared files they reuse counted in full.",
            ),
            (
                "disk_read_bytes",
                "basalt_conversation_disk_read_bytes_total",
                "Bytes read back from the disk tier since the engine started.",
            ),
            (
                "disk_restored",
                "basalt_conversation_disk_restores_total",
                "Conversations the disk tier read back since the engine started.",
            ),
            (
                "disk_evicted",
                "basalt_conversation_disk_evictions_total",
                "Conversations the disk tier evicted for its budget since the engine started.",
            ),
            (
                "disk_dropped",
                "basalt_conversation_disk_dropped_total",
                "Conversation files the disk tier dropped since the engine started.",
            ),
            (
                "disk_streamed",
                "basalt_conversation_disk_streamed_writes_total",
                "Of the disk tier's writes, those written a piece at a time from the session, with \
                 no image of the conversation in RAM.",
            ),
            (
                "disk_streamed_bytes",
                "basalt_conversation_disk_streamed_written_bytes_total",
                "Bytes those streamed writes put in the disk tier's folder.",
            ),
            (
                "disk_kv_in_files",
                "basalt_conversation_disk_kv_in_files_reads_total",
                "Of the disk tier's reads, those whose K/V stayed in its files until the model took \
                 it.",
            ),
        ] {
            if let Some(v) = int_field(conv, key) {
                b.add(name, "counter", help, &ml, v);
            }
        }
        for gate in ["budget", "volume", "queue"] {
            if let Some(v) = int_field(conv, &format!("disk_refused_{}", gate)) {
                b.add(
                    "basalt_conversation_disk_refusals_total",
                    "counter",
                    "Times a disk-tier gate refused a write before it began, by gate: the budget, \
                     the volume's free space, or the write queue.",
                    &with_label(&ml, "gate", gate),
                    v,
                );
            }
        }
        if let Some(ct) = &p.conversation_totals {
            b.add(
                "basalt_conversation_cache_restores_total",
                "counter",
                "Conversation-cache restores since the engine started.",
                &ml,
                PromValue::Int(ct.restores),
            );
            b.add(
                "basalt_conversation_cache_restored_tokens_total",
                "counter",
                "Total tokens restored from the conversation cache since the engine started.",
                &ml,
                PromValue::Int(ct.restored_tokens),
            );
            b.add(
                "basalt_conversation_cache_restore_seconds_total",
                "counter",
                "Total time spent restoring from the conversation cache in seconds since the \
                 engine started.",
                &ml,
                PromValue::Float(ct.restored_ms / 1000.0),
            );
        }

        if let Some(gaps) = obj(m, "gaps") {
            if let Some(counts) = obj_map(gaps, "counts") {
                for (cause, count) in counts {
                    if let Some(n) = int_val(count) {
                        b.add(
                            "basalt_decode_gaps_over_bar_total",
                            "counter",
                            "Decode gaps over the bar by cause since the engine started.",
                            &with_label(&ml, "cause", cause),
                            PromValue::Int(n),
                        );
                    }
                }
            }
            if let Some(slots) = obj_map(gaps, "slots") {
                for (slot, gap) in slots {
                    if let Some(g) = gap.as_f64() {
                        b.add(
                            "basalt_decode_gap_last_ms",
                            "gauge",
                            "The slot's last decode gap in milliseconds.",
                            &with_label(&ml, "slot", slot),
                            PromValue::Float(g),
                        );
                    }
                }
            }
            b.add(
                "basalt_decode_gap_max_ms",
                "gauge",
                "The largest decode gap over the bar since the engine started, in milliseconds.",
                &ml,
                PromValue::Float(float_or(gaps, "gap_max_ms", 0.0)),
            );
            b.add(
                "basalt_engine_decode_busy_seconds_total",
                "counter",
                "Engine time inside the model's decode calls, in seconds: the decode windows only \
                 (no prompt reads, no first window of a request, no waits or writes). With \
                 basalt_engine_decode_tokens_total it gives the decode rate of the windows.",
                &ml,
                PromValue::Float(float_or(gaps, "decode_busy_s", 0.0)),
            );
            b.add(
                "basalt_engine_decode_tokens_total",
                "counter",
                "Tokens from the windows counted in basalt_engine_decode_busy_seconds_total.",
                &ml,
                PromValue::Int(int_or(gaps, "decode_tokens", 0)),
            );
        }

        // ---- Per-model GPU memory breakdown and expert slots ----
        let hw = obj(m, "hardware").unwrap_or(&empty);
        let hw_static_gpus: Vec<Value> = obj(m, "hardware_static")
            .and_then(|hs| hs.get("gpus"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let gpus: Vec<Value> = hw
            .get("gpus")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (i, g) in gpus.iter().enumerate() {
            let gname = gpu_name(g, &hw_static_gpus, i);
            let mgl = with_label(&with_label(&ml, "gpu", &i.to_string()), "name", &gname);
            // A GPU's figures live in its object; a GPU that is not one carries none.
            if let Some(gobj) = g.as_object() {
                if let Some(v) = int_field(gobj, "expert_slots") {
                    b.add(
                        "basalt_gpu_expert_slots",
                        "gauge",
                        "Number of routed expert slots currently held on the GPU.",
                        &mgl,
                        v,
                    );
                }
                if let Some(vp) = obj_map(gobj, "vram_parts") {
                    for part in ["experts", "kv", "other"] {
                        if let Some(v) = int_field(vp, part) {
                            b.add(
                                "basalt_gpu_memory_part_bytes",
                                "gauge",
                                "GPU memory breakdown in bytes by part.",
                                &with_label(&mgl, "part", part),
                                v,
                            );
                        }
                    }
                }
            }
        }

        // ---- Host / GPU hardware metrics (emitted once per scrape) ----
        if !hw_emitted {
            for (i, g) in gpus.iter().enumerate() {
                let gname = gpu_name(g, &hw_static_gpus, i);
                let gl: Vec<(String, String)> = vec![
                    ("gpu".to_string(), i.to_string()),
                    ("name".to_string(), gname.clone()),
                ];
                if let Some(gobj) = g.as_object() {
                    if let Some(v) = int_field(gobj, "mem_used") {
                        b.add(
                            "basalt_gpu_memory_used_bytes",
                            "gauge",
                            "GPU memory used in bytes.",
                            &gl,
                            v,
                        );
                    }
                    if let Some(v) = int_field(gobj, "mem_used_peak") {
                        b.add(
                            "basalt_gpu_memory_used_bytes_peak",
                            "gauge",
                            "The most GPU memory used since the server started in bytes (sampled \
                             each second).",
                            &gl,
                            v,
                        );
                    }
                    if let Some(v) = int_field(gobj, "mem_total") {
                        b.add(
                            "basalt_gpu_memory_total_bytes",
                            "gauge",
                            "GPU memory total in bytes.",
                            &gl,
                            v,
                        );
                    }
                }
                if let Some(v) = g.get("util").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_utilization_ratio",
                        "gauge",
                        "GPU utilization ratio (0 to 1).",
                        &gl,
                        PromValue::Float(v / 100.0),
                    );
                }
                if let Some(v) = g.get("temp").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_temperature_celsius",
                        "gauge",
                        "GPU temperature in Celsius.",
                        &gl,
                        PromValue::Float(v),
                    );
                }
                if let Some(v) = g.get("power").filter(|v| !v.is_null()).and_then(|v| v.as_f64()) {
                    b.add(
                        "basalt_gpu_power_watts",
                        "gauge",
                        "GPU power draw in Watts.",
                        &gl,
                        PromValue::Float(v),
                    );
                }
            }
            if let Some(v) = int_field(hw, "ram_used") {
                b.add(
                    "basalt_ram_used_bytes",
                    "gauge",
                    "Host RAM used in bytes.",
                    &[],
                    v,
                );
            }
            if let Some(v) = int_field(hw, "ram_total") {
                b.add(
                    "basalt_ram_total_bytes",
                    "gauge",
                    "Host RAM total in bytes.",
                    &[],
                    v,
                );
            }
            hw_emitted = true;
        }
    }

    // Host RAM breakdown (emitted once per scrape, preferring a loaded model's ram_parts)
    let mut ram_parts: Option<&Map<String, Value>> = None;
    for (m, _) in entries {
        if let Some(rp) = obj(m, "hardware").and_then(|hw| obj_map(hw, "ram_parts")) {
            let better = match ram_parts {
                None => true,
                Some(prev) => int_or(rp, "experts", 0) > int_or(prev, "experts", 0),
            };
            if better {
                ram_parts = Some(rp);
            }
        }
    }
    if let Some(rp) = ram_parts {
        for part in ["experts", "page_cache", "other"] {
            if let Some(v) = int_field(rp, part) {
                b.add(
                    "basalt_ram_part_bytes",
                    "gauge",
                    "Host RAM breakdown in bytes by part.",
                    &[("part".to_string(), part.to_string())],
                    v,
                );
            }
        }
    }

    // the router's queue limits (max-queue, queue-timeout), server-wide: in every entry alike,
    // emitted once
    let limits = entries
        .iter()
        .find_map(|(m, _)| obj(m, "queue_limits"));
    if let Some(limits) = limits {
        // Python indexes `limits["refused"][reason]` directly; a 0 stands in for a missing gate.
        let refused = obj_map(limits, "refused");
        for reason in ["full", "timeout"] {
            let n = refused
                .and_then(|r| r.get(reason))
                .and_then(int_val)
                .unwrap_or(0);
            b.add(
                "basalt_queue_refused_total",
                "counter",
                "Requests the queue limits answered: full (429) or timeout (503).",
                &[("reason".to_string(), reason.to_string())],
                PromValue::Int(n),
            );
        }
    }
    b.render()
}

/// A GPU's name for its label: its own, else the statically known one at the same index, else
/// `gpu<i>`. Mirrors the fallback chain in `render_prometheus`.
fn gpu_name(g: &Value, hw_static: &[Value], i: usize) -> String {
    g.get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            hw_static
                .get(i)?
                .get("name")?
                .as_str()
                .filter(|s| !s.is_empty())
        })
        .map(|s| s.to_string())
        .unwrap_or_else(|| format!("gpu{}", i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use regex::Regex;
    use serde_json::json;

    // The Python suite's own validity check, ported from test_prometheus.py's `assert_valid_prometheus`.
    fn sample_re() -> &'static Regex {
        static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        RE.get_or_init(|| {
            Regex::new(
                r#"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*"(?:,[a-zA-Z_][a-zA-Z0-9_]*="(?:[^"\\]|\\.)*")*\})? [-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|Inf|NaN)$"#,
            )
            .unwrap()
        })
    }

    fn assert_valid_prometheus(text: &str) {
        assert!(text.ends_with('\n'));
        let mut seen_help: Vec<String> = Vec::new();
        let mut seen_type: Vec<String> = Vec::new();
        let mut cur: Option<String> = None;
        for line in text.lines() {
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("# HELP ") {
                // Python's `line.split(" ", 3)[2]`: the metric name is the first token after
                // "# HELP ".
                let name = rest.split(' ').next().unwrap_or("").to_string();
                assert!(!seen_help.contains(&name), "duplicate # HELP for {}", name);
                seen_help.push(name.clone());
                cur = Some(name);
            } else if let Some(rest) = line.strip_prefix("# TYPE ") {
                let parts: Vec<&str> = rest.split(' ').collect();
                // Python asserts len(parts) == 4 after splitting "# TYPE name kind" — here `rest`
                // is "name kind", so two parts.
                assert_eq!(parts.len(), 2, "{}", line);
                let (name, kind) = (parts[0], parts[1]);
                assert!(!seen_type.iter().any(|t| t == name), "duplicate # TYPE for {}", name);
                assert!(
                    ["counter", "gauge", "histogram", "summary", "untyped"].contains(&kind),
                    "{}",
                    line
                );
                seen_type.push(name.to_string());
            } else {
                assert!(sample_re().is_match(line), "invalid sample line: {}", line);
                assert!(cur.is_some());
            }
        }
        let mut h = seen_help.clone();
        let mut t = seen_type.clone();
        h.sort();
        t.sort();
        assert_eq!(h, t);
    }

    fn count_lines(text: &str, prefix: &str) -> usize {
        text.lines().filter(|l| l.starts_with(prefix)).count()
    }

    // -- ContentNegotiation --------------------------------------------------

    #[test]
    fn the_exposition_content_type() {
        // The wire value the handler answers GET /metrics with (test_prometheus.py asserts it too).
        assert_eq!(CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8");
    }

    #[test]
    fn query_format_overrides_accept() {
        assert!(wants_prometheus(Some("application/json"), Some("prometheus")));
        assert!(wants_prometheus(None, Some("prometheus")));
        assert!(wants_prometheus(None, Some("openmetrics")));
    }

    #[test]
    fn accept_header_negotiation() {
        // Standard Prometheus scraper header
        let prom_accept = "application/openmetrics-text;version=1.0.0;escaping=allow-utf-8;q=0.6,\
                           application/openmetrics-text;version=0.0.1;q=0.5,\
                           text/plain;version=0.0.4;q=0.4,*/*;q=0.2";
        assert!(wants_prometheus(Some(prom_accept), None));
        assert!(wants_prometheus(Some("text/plain; version=0.0.4"), None));
        assert!(wants_prometheus(Some("text/plain"), None));
        // Browsers / stats page / JSON clients keep JSON
        assert!(!wants_prometheus(None, None));
        assert!(!wants_prometheus(Some("*/*"), None));
        assert!(!wants_prometheus(Some("application/json"), None));
        assert!(!wants_prometheus(Some("application/json, text/plain;q=0.5"), None));
    }

    // -- UnitPrometheus ------------------------------------------------------

    #[test]
    fn histogram_monotonic_and_inf() {
        let mut h = Histogram::new(&[0.1, 0.5, 1.0]);
        h.observe(0.05);
        h.observe(0.5);
        h.observe(2.0);
        h.observe(-1.0); // ignored
        h.observe(f64::NAN); // ignored
        let snap = h.snapshot();
        assert_eq!(snap.count, 3);
        assert_eq!(snap.counts, vec![1, 2, 2, 3]);
        assert!((snap.sum - 2.55).abs() < 1e-9);
    }

    #[test]
    fn label_escaping() {
        let p = PromStats::new().snapshot();
        let m = json!({
            "engine": {"model": "a\"b\\c\nd", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
        });
        let text = render_prometheus(&[(m, p)]);
        assert_valid_prometheus(&text);
        assert!(text.contains(r#"model_name="a\"b\\c\nd""#));
    }

    #[test]
    fn the_refused_parking_counter() {
        let p = PromStats::new().snapshot();
        let mut m = json!({
            "engine": {"model": "M", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
            "conversation": {"parked": 0, "bytes": 0, "evictions": 0, "refused": 942},
        });
        let text = render_prometheus(&[(m.clone(), p.clone())]);
        assert_valid_prometheus(&text);
        assert!(text.contains("basalt_conversation_parking_refused_total{model_name=\"M\"} 942"));
        m.as_object_mut().unwrap().remove("conversation");
        assert!(!render_prometheus(&[(m, p)]).contains("parking_refused"));
    }

    #[test]
    fn the_lock_figures_and_park_decisions() {
        // the keys are the engine's own: parse the CONV line protocol.cpp emits and export what it carries
        let facts = crate::engine_lines::conversation_facts(
            "CONV parked=1 bytes=2 evictions=3 refused=3 locked_mib=4 lock_skipped_mib=3 \
             refused_no_telemetry=0 refused_guard=0 refused_short=2 not_stored=1 yield_short=0",
        );
        let conv: Map<String, Value> = facts.into_iter().collect();
        let p = PromStats::new().snapshot();
        let mut m = json!({
            "engine": {"model": "M", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
        });
        m.as_object_mut().unwrap().insert("conversation".into(), Value::Object(conv.clone()));
        let text = render_prometheus(&[(m.clone(), p.clone())]);
        assert_valid_prometheus(&text);
        assert!(text.contains("basalt_conversation_cache_locked_bytes{model_name=\"M\"} 4194304"));
        assert!(text.contains("basalt_conversation_cache_lock_skipped_bytes_total{model_name=\"M\"} 3145728"));
        assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"refused_short\"} 2"));
        assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"not_stored\"} 1"));
        assert!(text.contains("basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"yield_short\"} 0"));
        assert_eq!(
            count_lines(&text, "basalt_conversation_parking_decisions_total{"),
            5
        );
        // an engine that says nothing about the lock or the gates: none of these lines
        let quiet: Map<String, Value> = conv
            .into_iter()
            .filter(|(k, _)| {
                !k.ends_with("_mib")
                    && !k.starts_with("refused_no")
                    && !k.starts_with("refused_guard")
                    && !k.starts_with("refused_short")
                    && !k.starts_with("not_stored")
                    && !k.starts_with("yield_short")
            })
            .collect();
        m.as_object_mut().unwrap().insert("conversation".into(), Value::Object(quiet));
        let text = render_prometheus(&[(m, p)]);
        assert!(!text.contains("conversation_cache_locked"));
        assert!(!text.contains("lock_skipped"));
        assert!(!text.contains("parking_decisions"));
    }

    #[test]
    fn the_disk_tier_figures() {
        let p = PromStats::new().snapshot();
        let conv = json!({
            "parked": 0, "bytes": 0, "evictions": 0, "refused": 0,
            "disk_files": 7, "disk_bytes": 3082856832_i64, "disk_counted": 16647847936_i64,
            "disk_budget": 68719476736_i64,
            "disk_written": 11, "disk_written_bytes": 24117248000_i64,
            "disk_whole_bytes": 26018865152_i64,
            "disk_read_bytes": 4692988416_i64, "disk_restored": 9, "disk_evicted": 2,
            "disk_dropped": 1,
            "disk_streamed": 6, "disk_streamed_bytes": 17179869184_i64, "disk_kv_in_files": 5,
            "disk_refused_budget": 0, "disk_refused_volume": 3, "disk_refused_queue": 0,
        });
        let m = json!({
            "engine": {"model": "M", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
            "conversation": conv,
        });
        let text = render_prometheus(&[(m.clone(), p.clone())]);
        assert_valid_prometheus(&text);
        assert!(text.contains("basalt_conversation_disk_conversations{model_name=\"M\"} 7"));
        assert!(text.contains("basalt_conversation_disk_bytes{model_name=\"M\"} 3082856832"));
        assert!(text.contains("basalt_conversation_disk_counted_bytes{model_name=\"M\"} 16647847936"));
        assert!(text.contains("basalt_conversation_disk_budget_bytes{model_name=\"M\"} 68719476736"));
        assert!(text.contains("basalt_conversation_disk_writes_total{model_name=\"M\"} 11"));
        assert!(text.contains("basalt_conversation_disk_written_bytes_total{model_name=\"M\"} 24117248000"));
        assert!(text.contains("basalt_conversation_disk_streamed_writes_total{model_name=\"M\"} 6"));
        assert!(text.contains("basalt_conversation_disk_streamed_written_bytes_total{model_name=\"M\"} 17179869184"));
        assert!(text.contains("basalt_conversation_disk_kv_in_files_reads_total{model_name=\"M\"} 5"));
        assert!(text.contains("basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"volume\"} 3"));
        assert!(text.contains("basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"budget\"} 0"));
        assert_eq!(count_lines(&text, "basalt_conversation_disk_refusals_total{"), 3);
        // no disk tier: none of these lines
        let mut quiet = m.clone();
        quiet["conversation"]
            .as_object_mut()
            .unwrap()
            .retain(|k, _| !k.starts_with("disk_"));
        assert!(!render_prometheus(&[(quiet, p)]).contains("basalt_conversation_disk"));
    }

    #[test]
    fn the_decode_gap_metrics() {
        let p = PromStats::new().snapshot();
        let mut m = json!({
            "engine": {"model": "M", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {},
            "gaps": {"v": 1, "enabled": true, "bar_ms": 50.0,
                     "counts": {"window_gpu": 3, "cpu_offload": 1, "kv": 7, "emit": 0, "idle": 2,
                                "command": 0, "other": 0},
                     "gap_max_ms": 12.5,
                     "last": [{"slot": 2, "card": null, "t": 999.0, "gap_ms": 60.0,
                               "cause": "window_gpu", "site": "decode_window"}],
                     "slots": {"0": 12.5, "2": 9.0}, "decode_busy_s": 3.25, "decode_tokens": 812,
                     "engine_start": 996.0},
        });
        let text = render_prometheus(&[(m.clone(), p.clone())]);
        assert_valid_prometheus(&text);
        assert!(text.contains("basalt_decode_gaps_over_bar_total{model_name=\"M\",cause=\"window_gpu\"} 3"));
        assert!(text.contains("basalt_decode_gaps_over_bar_total{model_name=\"M\",cause=\"other\"} 0"));
        assert_eq!(count_lines(&text, "basalt_decode_gaps_over_bar_total{"), 7);
        assert!(text.contains("basalt_decode_gap_last_ms{model_name=\"M\",slot=\"0\"} 12.5"));
        assert!(text.contains("basalt_decode_gap_last_ms{model_name=\"M\",slot=\"2\"} 9"));
        assert!(text.contains("basalt_decode_gap_max_ms{model_name=\"M\"} 12.5"));
        assert!(text.contains("basalt_engine_decode_busy_seconds_total{model_name=\"M\"} 3.25"));
        assert!(text.contains("basalt_engine_decode_tokens_total{model_name=\"M\"} 812"));
        m.as_object_mut().unwrap().remove("gaps");
        assert!(!render_prometheus(&[(m.clone(), p.clone())]).contains("decode_gap"));
        m.as_object_mut().unwrap().insert("gaps".into(), Value::Null);
        assert!(!render_prometheus(&[(m, p)]).contains("engine_decode"));
    }

    #[test]
    fn large_counters_keep_subsecond_precision() {
        let mut stats = PromStats::new();
        stats.e2e.observe(100000.0);
        stats.e2e.observe(0.125);
        let m = json!({
            "engine": {"model": "TestModel", "max_context": 4096},
            "live": {"state": "idle"},
            "totals": {"prompt_ms": 1_000_000_250.0, "decode_ms": 1_234_567_890.0},
        });
        let text = render_prometheus(&[(m, stats.snapshot())]);
        assert_valid_prometheus(&text);
        assert!(text.contains("basalt_prompt_seconds_total{model_name=\"TestModel\"} 1000000.25"));
        assert!(text.contains("basalt_decode_seconds_total{model_name=\"TestModel\"} 1234567.89"));
        assert!(text.contains("basalt_request_duration_seconds_sum{model_name=\"TestModel\"} 100000.125"));
        assert!(text.contains("le=\"1\""));
        assert!(text.contains("le=\"0.01\""));
    }

    // -- PromStats::record and Peaks -----------------------------------------
    // The Python suite exercises these through the handler; these pin the same semantics at the
    // unit: the finish-reason fallback, the tpot computation, the draft truthiness and the
    // high-water monotonicity.

    #[test]
    fn record_falls_back_to_unknown_and_computes_tpot() {
        let mut stats = PromStats::new();
        stats.record(Record {
            finish: None,
            ttft_s: Some(0.5),
            duration_s: Some(1.5),
            decode_ms: Some(1000.0),
            output_tokens: 10,
            drafts_offered: Some(4),
            drafts_accepted: Some(0), // a zero count is skipped
            queue_s: Some(-1.0),      // clamped to 0
            kv_refused: Some("admit"),
        });
        let snap = stats.snapshot();
        assert_eq!(snap.finished.get("unknown"), Some(&1));
        assert_eq!(snap.kv_refused.get("admit"), Some(&1));
        assert_eq!(snap.kv_refused.get("grow"), Some(&0));
        assert_eq!(snap.drafts_offered, 4);
        assert_eq!(snap.drafts_accepted, 0);
        // tpot = (1000 ms / 1000) / 10 tokens = 0.1 s per token
        assert_eq!(snap.tpot.count, 1);
        assert!((snap.tpot.sum - 0.1).abs() < 1e-9);
        assert_eq!(snap.queue.count, 1);
        assert!((snap.queue.sum - 0.0).abs() < 1e-9);
    }

    #[test]
    fn peaks_keep_the_high_water_mark() {
        let peaks = Peaks::new();
        let first = peaks.note("M", &[("running", Some(3)), ("waiting", Some(1)), ("kv_used_tokens", None)]);
        assert_eq!(first.get("running"), Some(&3));
        assert_eq!(first.get("waiting"), Some(&1));
        assert!(!first.contains_key("kv_used_tokens")); // a missing figure is skipped
        let second = peaks.note("M", &[("running", Some(2)), ("waiting", Some(5))]);
        assert_eq!(second.get("running"), Some(&3)); // 2 does not lower the mark
        assert_eq!(second.get("waiting"), Some(&5));
        // another model starts fresh
        let other = peaks.note("N", &[("running", Some(9))]);
        assert_eq!(other.get("running"), Some(&9));
    }

    /// The JSON bridge: `PromSnapshot::from_value` reads back the snapshot the report seams state
    /// — `hist_value`'s `[buckets, counts, sum, count]` arrays, the counter blocks, and the
    /// optional facts — and a figure the snapshot does not state reads as its default, exactly as
    /// handler.py's `p.get` reads a missing key.
    #[test]
    fn from_value_reads_the_json_snapshot_back() {
        let value = json!({
            "ttft": [[0.01, 0.025], [1, 3], 0.5, 3],
            "e2e": [[1.0], [2], 2.0, 2],
            "tpot": [[0.05], [1], 0.05, 1],
            "queue": [[0.1], [4], 0.4, 4],
            "kv_refused": { "admit": 1, "grow": 2 },
            "finished": { "stop": 5 },
            "drafts_offered": 10,
            "drafts_accepted": 4,
            "expert_lookups": { "vram": 1, "peer": 2, "ram": 3, "ssd": 4 },
            "accept_pos": [[3, 5], [1, 2]],
            "preemptions": { "count": 7, "seconds": 1.5 },
            "conversation_totals": { "restores": 2, "restored_tokens": 100, "restored_ms": 25.0 },
        });
        let snapshot = PromSnapshot::from_value(&value);
        assert_eq!(snapshot.ttft.buckets, vec![0.01, 0.025]);
        assert_eq!(snapshot.ttft.counts, vec![1, 3]);
        assert!((snapshot.ttft.sum - 0.5).abs() < f64::EPSILON);
        assert_eq!(snapshot.ttft.count, 3);
        assert_eq!(snapshot.queue.count, 4);
        assert_eq!(snapshot.kv_refused.get("admit"), Some(&1));
        assert_eq!(snapshot.kv_refused.get("grow"), Some(&2));
        assert_eq!(snapshot.finished.get("stop"), Some(&5));
        assert_eq!(snapshot.drafts_offered, 10);
        assert_eq!(snapshot.drafts_accepted, 4);
        assert_eq!(
            snapshot.expert_lookups.as_ref().unwrap().get("vram"),
            Some(&1)
        );
        assert_eq!(snapshot.accept_pos, Some(vec![[3, 5], [1, 2]]));
        let preemptions = snapshot.preemptions.unwrap();
        assert_eq!(preemptions.count, 7);
        assert!((preemptions.seconds - 1.5).abs() < f64::EPSILON);
        let totals = snapshot.conversation_totals.unwrap();
        assert_eq!(totals.restores, 2);
        assert_eq!(totals.restored_tokens, 100);
        assert!((totals.restored_ms - 25.0).abs() < f64::EPSILON);

        // A snapshot that states nothing reads as the defaults, as Python's `p.get` does.
        let bare = PromSnapshot::from_value(&json!({}));
        assert_eq!(bare.ttft.count, 0);
        assert!(bare.ttft.buckets.is_empty());
        assert!(bare.kv_refused.is_empty());
        assert!(bare.finished.is_empty());
        assert_eq!(bare.drafts_offered, 0);
        assert!(bare.preemptions.is_none());
        assert!(bare.expert_lookups.is_none());
        assert!(bare.accept_pos.is_none());
        assert!(bare.conversation_totals.is_none());
    }

    /// The bridge feeds the renderer: the text exposition states the figures the JSON snapshot
    /// carries — the KV refusal counters per reason, as test_kv_metrics.py reads them.
    #[test]
    fn the_bridge_renders_the_figures_the_json_snapshot_states() {
        let value = json!({
            "ttft": [[0.05], [1], 0.05, 1],
            "e2e": [[1.0], [1], 1.0, 1],
            "tpot": [[0.05], [1], 0.05, 1],
            "queue": [[0.1], [0], 0.0, 0],
            "kv_refused": { "admit": 1, "grow": 2 },
            "finished": { "stop": 1 },
            "drafts_offered": 0,
            "drafts_accepted": 0,
        });
        let report = json!({
            "engine": { "model": "M" },
            "live": { "state": "idle", "queued": 0, "slots": { "total": 1, "active": 0 } },
        });
        let text = render_prometheus(&[(report, PromSnapshot::from_value(&value))]);
        assert!(text.contains("basalt_kv_refused_total{model_name=\"M\",reason=\"admit\"} 1"));
        assert!(text.contains("basalt_kv_refused_total{model_name=\"M\",reason=\"grow\"} 2"));
        assert!(text.contains("basalt_requests_running{model_name=\"M\"} 0"));
    }
}