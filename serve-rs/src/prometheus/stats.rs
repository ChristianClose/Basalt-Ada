#[allow(unused_imports)]
use super::*;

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
pub(super) const MIB_BYTES: i64 = 1 << 20;

// ---------------------------------------------------------------------------
// Histogram
// ---------------------------------------------------------------------------

/// A cumulative Prometheus histogram with fixed upper bounds.
#[derive(Clone, Debug)]
pub struct Histogram {
    pub(super) buckets: Vec<f64>,
    // len(buckets) + 1: one cumulative count per bound, plus the +Inf total.
    pub(super) counts: Vec<i64>,
    pub(super) sum: f64,
    pub(super) count: i64,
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
    pub(super) kv_refused: IndexMap<String, i64>,
    pub(super) finished: IndexMap<String, i64>,
    pub(super) drafts_offered: i64,
    pub(super) drafts_accepted: i64,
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
    pub(super) values: Mutex<IndexMap<String, IndexMap<String, i64>>>,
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

