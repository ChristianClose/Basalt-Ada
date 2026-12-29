//! The engine's console lines and what /slots and /metrics show of them: `serve/engine/console.py`
//! -> this module.
//!
//! The engine prints three line families once the server asks with STATS:
//! - `XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <acc>/<off>,...` — the
//!   counts of the slot's current or last request run, from its start.
//! - `XMAP <kind> <total> <homes> <routed>,...` — the map's cells: one home digit per cell and its
//!   lookups since the last XMAP line.
//! - `XGAP v=1 enabled=... bar_ms=... ...` — the decode-gap warnings.
//!
//! Ported: the three line parsers (`parse_xslot`/`parse_xmap`/`parse_xgap`), `ConsoleLines`
//! (`feed`, `slot`, `expert_map`, `prom_totals`, `gaps`) with its named constants (LINES, HISTORY,
//! RATE_SPAN_S, STALE_S, RATE_MAP_S, DECAY, COUNTS, GAP_COUNTS, MAP_KINDS), the fact parsers
//! (`norm_bus`, `parse_cards`, `parse_peer_slots`, `parse_l3`), `engine_facts` and `hardware_view`.
//! Mirror tests: `serve/tests/test_console_lines.py` (`Lines` + `Hardware` classes) and the
//! console-figures block of `serve/tests/test_prometheus.py`.
//!
//! REMAINS: nothing from console.py. The production engine feeds a `ConsoleLines` through the
//! `EngineFacts::console` seam (the production `impl` lands with p4-engine-control); `engine_run.rs`
//! already routes the CONSOLE_LINES prefixes to `Route::Console` and defers the `feed` call to this
//! module.
//!
//! Deviations from Python, all at the definition sites below:
//! - `time.time()` becomes a `now: f64` parameter of `feed`/`slot`/`expert_map` (the codebase
//!   convention: `rate_of`, `run_state` take the clock). `prom_totals`/`gaps` need no clock: they
//!   read the stored receive time, exactly as Python's do.
//! - Python's `int(x)`/`float(x)`/`str.isdigit` on the fact words: this port parses ASCII digits
//!   (with an optional sign) and rejects everything else. The facts are ASCII; Python's
//!   Unicode-digit and `inf`/`nan` corners are not reachable from the engine's lines.
//! - A console `accept` pair that is not exactly two fields: Python parses it and raises on the
//!   unpack in `_slot`; this port rejects the line at parse time (the engine's protocol emits
//!   exactly two).
//! - Insertion-ordered dicts and `deque(maxlen=N)` map to `indexmap::IndexMap` (serde_json's
//!   `preserve_order`) and a `VecDeque` trimmed by hand, so the JSON key order and the evictions
//!   match Python's.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use indexmap::IndexMap;
use serde_json::{json, Map, Value};

use crate::service_core::py_round;

// ---------------------------------------------------------------------------
// The constants (console.py, verbatim names and values).
// ---------------------------------------------------------------------------

/// The line families `feed` accepts (console.py's `LINES`).
pub const LINES: [&str; 3] = ["XSLOT ", "XMAP ", "XGAP "];
/// Seconds of tokens per window kept per slot (console.py's `HISTORY`).
pub const HISTORY: usize = 60;
/// The lookup rates are over the lines of the last this-many seconds (`RATE_SPAN_S`).
pub const RATE_SPAN_S: f64 = 2.0;
/// No line for this long: no window runs (a prompt read, or idle), the rates are 0 (`STALE_S`).
pub const STALE_S: f64 = 2.5;
/// The expert map's lookups-a-second are over about this many seconds of XMAP lines (`RATE_MAP_S`).
pub const RATE_MAP_S: f64 = 1.0;
/// A sampled expert's recent lookups fade by this much a second (`DECAY`).
pub const DECAY: f64 = 0.85;

/// The six per-slot counters, in wire order (console.py's `COUNTS`).
pub const COUNTS: [&str; 6] = ["windows", "tokens", "hits", "lookups", "offloaded", "files"];

/// The seven decode-gap causes, in wire order (console.py's `GAP_COUNTS`).
pub const GAP_COUNTS: [&str; 7] = ["window_gpu", "cpu_offload", "kv", "emit", "idle", "command", "other"];

/// The XMAP kinds (console.py's `MAP_KINDS`).
pub const MAP_KINDS: [&str; 2] = ["experts", "weights"];

/// The runs a slot keeps (console.py's `deque(maxlen=16)`).
const RUNS_CAP: usize = 16;
/// The per-second buckets a slot keeps (console.py's `deque(maxlen=HISTORY * 3)`).
const PER_S_CAP: usize = HISTORY * 3;

// ---------------------------------------------------------------------------
// Python's int()/float() semantics on the fact words.
// ---------------------------------------------------------------------------

/// Python's `int(word)`: ASCII digits with an optional leading sign, nothing else.
fn parse_py_int(word: &str) -> Option<i64> {
    let (neg, digits) = match word.as_bytes().first() {
        Some(b'+') => (false, &word[1..]),
        Some(b'-') => (true, &word[1..]),
        _ => (false, word),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let v: i64 = digits.parse().ok()?;
    Some(if neg { -v } else { v })
}

/// Python's `float(word)`: the same ASCII shape, with a fractional part and an exponent.
fn parse_py_float(word: &str) -> Option<f64> {
    let bytes = word.as_bytes();
    let mut i = 0;
    if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
        digits += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let mut exp = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
            exp += 1;
        }
        if exp == 0 {
            return None;
        }
    }
    if i != bytes.len() {
        return None;
    }
    word.parse::<f64>().ok()
}

/// Python's `round(x)` with no places: the nearest integer, ties to even.
fn py_round_int(x: f64) -> i64 {
    py_round(x, 0).round() as i64
}

// ---------------------------------------------------------------------------
// The per-slot counters.
// ---------------------------------------------------------------------------

/// The six `COUNTS` of one slot frame (console.py's counts dict, minus its `accept`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub windows: i64,
    pub tokens: i64,
    pub hits: i64,
    pub lookups: i64,
    pub offloaded: i64,
    pub files: i64,
}

impl Counts {
    /// The counter under a `COUNTS` name.
    fn get(&self, name: &str) -> i64 {
        match name {
            "windows" => self.windows,
            "tokens" => self.tokens,
            "hits" => self.hits,
            "lookups" => self.lookups,
            "offloaded" => self.offloaded,
            "files" => self.files,
            _ => 0,
        }
    }

    /// Python's `{k: max(0, c[k] - prev[k]) for k in COUNTS}`.
    fn delta(c: &Counts, prev: &Counts) -> Counts {
        Counts {
            windows: (c.windows - prev.windows).max(0),
            tokens: (c.tokens - prev.tokens).max(0),
            hits: (c.hits - prev.hits).max(0),
            lookups: (c.lookups - prev.lookups).max(0),
            offloaded: (c.offloaded - prev.offloaded).max(0),
            files: (c.files - prev.files).max(0),
        }
    }

    /// The six counters as a JSON object (`COUNTS` order).
    #[allow(dead_code)] // staged: the engine console's slot view serialises the counts with this.
    fn to_json(&self) -> Value {
        let mut m = Map::new();
        for name in COUNTS {
            m.insert(name.to_string(), json!(self.get(name)));
        }
        Value::Object(m)
    }
}

/// One engine run of one slot: its counts and its `accept` pairs (console.py's slot dict).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotRun {
    pub counts: Counts,
    /// The `(accepted, offered)` pairs per draft position, in wire order.
    pub accept: Vec<(i64, i64)>,
}

// ---------------------------------------------------------------------------
// The line parsers (console.py's parse_xslot / parse_xmap / parse_xgap).
// ---------------------------------------------------------------------------

/// `XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <accept>` -> (slot, run).
/// Python's `parse_xslot`: a malformed line is None, never an error; `accept` is `[]` for `-`.
pub fn parse_xslot(line: &str) -> Option<(i64, SlotRun)> {
    let f: Vec<&str> = line.split_whitespace().collect();
    if f.len() < 9 || f[0] != "XSLOT" {
        return None;
    }
    let slot = parse_py_int(f[1])?;
    let mut c = [0i64; 6];
    for (v, w) in c.iter_mut().zip(f[2..8].iter()) {
        *v = parse_py_int(w)?;
    }
    let accept = if f[8] == "-" {
        Vec::new()
    } else {
        let mut accept = Vec::new();
        for pair in f[8].split(',') {
            let mut it = pair.split('/');
            let a = parse_py_int(it.next()?)?;
            let o = parse_py_int(it.next()?)?;
            accept.push((a, o));
        }
        accept
    };
    Some((
        slot,
        SlotRun {
            counts: Counts {
                windows: c[0],
                tokens: c[1],
                hits: c[2],
                lookups: c[3],
                offloaded: c[4],
                files: c[5],
            },
            accept,
        },
    ))
}

/// `XMAP <kind> <total> <homes> <routed>` -> (kind, total, homes, routed), or None. Python's
/// `parse_xmap`: an unknown kind is None, a home count that does not match the routed count is
/// None, and a malformed word is None. `homes` is one digit per cell (Python's `[int(c) for c in
/// f[3]]`); `total` is the cell count the engine states.
pub fn parse_xmap(line: &str) -> Option<(&'static str, i64, Vec<i64>, Vec<i64>)> {
    let f: Vec<&str> = line.split_whitespace().collect();
    if f.len() < 5 || f[0] != "XMAP" {
        return None;
    }
    let kind = MAP_KINDS.iter().copied().find(|k| *k == f[1])?;
    let mut homes = Vec::with_capacity(f[3].len());
    for ch in f[3].chars() {
        let d = ch.to_digit(10)?;
        homes.push(d as i64);
    }
    let mut routed = Vec::new();
    for w in f[4].split(',') {
        routed.push(parse_py_int(w)?);
    }
    let total = parse_py_int(f[2])?;
    if homes.len() != routed.len() {
        return None;
    }
    Some((kind, total, homes, routed))
}

/// One `last=<slot>:<t_ms>:<gap_ms>:<cause>:<site>` entry (console.py's `parse_xgap`). The `site`
/// is kept whole even when it holds a `:` (Python's `e.split(":", 4)`).
#[derive(Debug, Clone, PartialEq)]
pub struct GapLast {
    pub slot: i64,
    pub t_ms: i64,
    pub gap_ms: f64,
    pub cause: String,
    pub site: String,
}

/// The parsed fields of one XGAP line (console.py's `parse_xgap` return), the times still the
/// engine's steady ms.
#[derive(Debug, Clone, PartialEq)]
pub struct GapFacts {
    pub v: i64,
    pub enabled: bool,
    pub bar_ms: f64,
    pub now_ms: i64,
    pub start_ms: i64,
    pub counts: IndexMap<String, i64>,
    pub gap_max_ms: f64,
    pub decode_busy_s: f64,
    pub decode_tokens: i64,
    pub last: Vec<GapLast>,
    pub slots: IndexMap<String, f64>,
}

/// `XGAP v=1 enabled=... ...` -> its fields, or None when it is not one, a field does not parse, a
/// known counts name is repeated or missing. Python's `parse_xgap`: an unknown key or an unknown
/// counts name is ignored (a newer engine's addition); `v` must be 1.
pub fn parse_xgap(line: &str) -> Option<GapFacts> {
    let f: Vec<&str> = line.split_whitespace().collect();
    if f.is_empty() || f[0] != "XGAP" {
        return None;
    }
    let mut w: IndexMap<String, &str> = IndexMap::new();
    for word in &f[1..] {
        // Python: `key, sep, value = word.partition("=")` then `if not sep: return None` —
        // a word with no `=` yields an empty sep, so `split_once`'s None is the same case.
        let Some((key, value)) = word.split_once('=') else {
            return None;
        };
        w.insert(key.to_string(), value);
    }
    // Python: `int(w["v"]) != 1` — a later version is parsed differently.
    if parse_py_int(w.get("v")?)? != 1 {
        return None;
    }
    let mut cp: IndexMap<String, i64> = IndexMap::new();
    for p in w.get("counts")?.split(',') {
        // Python: `name, sep, value = p.partition(":")` then `if not sep: return None`.
        let Some((name, value)) = p.split_once(':') else {
            return None;
        };
        if !GAP_COUNTS.contains(&name) {
            continue; // an unknown cause: a newer engine's addition, ignored
        }
        if cp.contains_key(name) {
            return None; // a known cause repeated: reject the line
        }
        cp.insert(name.to_string(), parse_py_int(value)?);
    }
    if cp.len() != GAP_COUNTS.len() {
        return None; // a known cause missing: reject the line
    }
    let last_word = w.get("last")?;
    let last = if *last_word == "-" {
        Vec::new()
    } else {
        let mut last = Vec::new();
        for e in last_word.split(';') {
            let p: Vec<&str> = e.splitn(5, ':').collect();
            if p.len() < 5 {
                return None;
            }
            last.push(GapLast {
                slot: parse_py_int(p[0])?,
                t_ms: parse_py_int(p[1])?,
                gap_ms: parse_py_float(p[2])?,
                cause: p[3].to_string(),
                site: p[4].to_string(),
            });
        }
        last
    };
    let slots_word = w.get("slots")?;
    let slots = if *slots_word == "-" {
        IndexMap::new()
    } else {
        let mut slots: IndexMap<String, f64> = IndexMap::new();
        for e in slots_word.split(',') {
            let p: Vec<&str> = e.split(':').collect();
            if p.len() < 2 {
                return None;
            }
            slots.insert(p[0].to_string(), parse_py_float(p[1])?);
        }
        slots
    };
    Some(GapFacts {
        v: 1,
        enabled: *w.get("enabled")? == "1",
        bar_ms: parse_py_float(w.get("bar_ms")?)?,
        now_ms: parse_py_int(w.get("now_ms")?)?,
        start_ms: parse_py_int(w.get("start_ms")?)?,
        counts: cp,
        gap_max_ms: parse_py_float(w.get("gap_max_ms")?)?,
        decode_busy_s: parse_py_float(w.get("decode_busy_s")?)?,
        decode_tokens: parse_py_int(w.get("decode_tokens")?)?,
        last,
        slots,
    })
}

// ---------------------------------------------------------------------------
// The console lines themselves (console.py's ConsoleLines).
// ---------------------------------------------------------------------------

/// The XMAP state (console.py's `self.map`).
#[derive(Debug, Clone)]
struct MapState {
    t: f64,
    kind: String,
    total: i64,
    homes: Vec<i64>,
    /// `(now, dt, routed)` per line, newest last (Python's `deque(maxlen=16)`).
    lines: VecDeque<(f64, f64, Vec<i64>)>,
    /// The faded recent lookups per cell.
    recent: Vec<f64>,
}

/// The cumulative expert lookup tiers (console.py's `self._expert_totals`).
#[derive(Debug, Clone, Copy, Default)]
struct ExpertTotals {
    vram: i64,
    peer: i64,
    ram: i64,
    ssd: i64,
}

/// The `ConsoleLines` state (console.py's `__init__`).
#[derive(Debug, Default)]
struct Inner {
    /// The latest XSLOT counts of each slot (Python's `self.slots`).
    slots: HashMap<i64, SlotRun>,
    /// slot -> `(start time, its latest counts)` per engine run (Python's `self.runs`).
    runs: HashMap<i64, VecDeque<(f64, SlotRun)>>,
    /// slot -> `(time, d counts)` (Python's `self.deltas`).
    deltas: HashMap<i64, VecDeque<(f64, Counts)>>,
    /// slot -> `(second, d tokens, d windows)` (Python's `self.per_s`).
    per_s: HashMap<i64, VecDeque<(i64, i64, i64)>>,
    /// The latest XMAP (Python's `self.map`).
    map: Option<MapState>,
    /// The latest XGAP and the time it was received (Python's `self.gap`).
    gap: Option<(GapFacts, f64)>,
    /// The cumulative expert lookup tiers (Python's `self._expert_totals`).
    expert_totals: ExpertTotals,
    /// Whether any XSLOT line carried expert lookups (Python's `self._has_expert_lookups`).
    has_expert_lookups: bool,
    /// `[accepted, offered]` per 0-based draft position (Python's `self._accept_pos`).
    accept_pos: Vec<[i64; 2]>,
}

/// Python's `serve/engine/console.py` `ConsoleLines`: the latest XSLOT counts of each slot, the
/// recent deltas behind their rates, the expert map and the latest XGAP.
///
/// The clock is a parameter of `feed`/`slot`/`expert_map` (Python's `self.clock`); `prom_totals`
/// and `gaps` read the stored receive time, exactly as Python's do.
#[derive(Debug, Default)]
pub struct ConsoleLines {
    inner: Mutex<Inner>,
}

impl ConsoleLines {
    pub fn new() -> Self {
        Self::default()
    }

    /// Take an XSLOT, XMAP or XGAP line; `false` for any other line (console.py's `feed`). `now` is
    /// the receive time. A line of one of the families that does not parse is dropped, not fatal.
    pub fn feed(&self, line: &str, now: f64) -> bool {
        if !LINES.iter().any(|p| line.starts_with(p)) {
            return false;
        }
        if line.starts_with("XSLOT ") {
            if let Some((b, run)) = parse_xslot(line) {
                self.note_slot(b, run, now);
            }
        } else if line.starts_with("XMAP ") {
            if let Some((kind, total, homes, routed)) = parse_xmap(line) {
                self.note_map(kind, total, homes, routed, now);
            }
        } else if let Some(gap) = parse_xgap(line) {
            self.inner.lock().unwrap().gap = Some((gap, now));
        }
        true
    }

    /// console.py's `_slot`: fold one XSLOT frame into the slot's runs, deltas and per-second
    /// buckets, and the cumulative expert totals.
    fn note_slot(&self, b: i64, c: SlotRun, now: f64) {
        let mut inner = self.inner.lock().unwrap();
        let prev = inner.slots.get(&b).cloned();
        // an engine run starts from zero: its first line counts from there
        let runs = inner.runs.entry(b).or_default();
        let new_run = match &prev {
            None => true,
            Some(p) => {
                c.counts.windows < p.counts.windows
                    || COUNTS.iter().any(|k| c.counts.get(k) < p.counts.get(k))
            }
        };
        let prev_acc: Vec<(i64, i64)> = if new_run {
            Vec::new()
        } else {
            prev.as_ref().unwrap().accept.clone()
        };
        let prev_counts = if new_run {
            Counts::default()
        } else {
            prev.as_ref().unwrap().counts
        };
        if new_run {
            runs.push_back((now, c.clone()));
            while runs.len() > RUNS_CAP {
                runs.pop_front();
            }
        } else if let Some(last) = runs.back_mut() {
            last.1 = c.clone();
        }
        let d = Counts::delta(&c.counts, &prev_counts);
        if d.lookups + d.offloaded > 0 {
            inner.has_expert_lookups = true;
            let miss = (d.lookups - d.hits).max(0);
            let ssd = d.files.min(miss);
            inner.expert_totals.vram += d.hits;
            inner.expert_totals.peer += d.offloaded;
            inner.expert_totals.ssd += ssd;
            inner.expert_totals.ram += (miss - ssd).max(0);
        }
        // The per-position draft acceptance, as deltas against the previous frame's.
        let have = inner.accept_pos.len();
        if c.accept.len() > have {
            inner
                .accept_pos
                .extend(std::iter::repeat([0i64, 0]).take(c.accept.len() - have));
        }
        for (j, &(a, o)) in c.accept.iter().enumerate() {
            let (pa, po) = prev_acc.get(j).copied().unwrap_or((0, 0));
            inner.accept_pos[j][0] += (a - pa).max(0);
            inner.accept_pos[j][1] += (o - po).max(0);
        }
        inner.slots.insert(b, c);
        let deltas = inner.deltas.entry(b).or_default();
        deltas.push_back((now, d));
        while deltas.len() > RUNS_CAP {
            deltas.pop_front();
        }
        if d.windows > 0 {
            let q = inner.per_s.entry(b).or_default();
            let sec = now as i64;
            let mut merged = false;
            if let Some(last) = q.back_mut() {
                if last.0 == sec {
                    last.1 += d.tokens;
                    last.2 += d.windows;
                    merged = true;
                }
            }
            if !merged {
                q.push_back((sec, d.tokens, d.windows));
                while q.len() > PER_S_CAP {
                    q.pop_front();
                }
            }
        }
    }

    /// console.py's `_map`: fold one XMAP line into the expert map, fading the recent lookups by
    /// `DECAY ** dt` since the last line.
    fn note_map(&self, kind: &str, total: i64, homes: Vec<i64>, routed: Vec<i64>, now: f64) {
        let mut inner = self.inner.lock().unwrap();
        let (dt, mut recent, mut lines) = match &inner.map {
            None => (1.0, vec![0.0; routed.len()], VecDeque::new()),
            Some(m) if m.recent.len() != routed.len() => (1.0, vec![0.0; routed.len()], VecDeque::new()),
            Some(m) => {
                let dt = (now - m.t).clamp(0.05, 5.0);
                let k = DECAY.powf(dt);
                let recent: Vec<f64> = m.recent.iter().map(|r| r * k).collect();
                (dt, recent, m.lines.clone())
            }
        };
        lines.push_back((now, dt, routed.clone()));
        while lines.len() > RUNS_CAP {
            lines.pop_front();
        }
        for (r, n) in recent.iter_mut().zip(routed.iter()) {
            *r += *n as f64;
        }
        inner.map = Some(MapState {
            t: now,
            kind: kind.to_string(),
            total,
            homes,
            lines,
            recent,
        });
    }

    /// Slot `b`'s console fields (console.py's `slot`): acceptance by draft position and its own
    /// expert split over the request that started at `since` (a request may take several engine
    /// runs: theirs added up; `None`: the last run), tokens per window a second and the lookup
    /// rates; each null when the engine sent nothing for it.
    pub fn slot(&self, b: i64, since: Option<f64>, now: f64) -> Value {
        let (runs, deltas, per_s) = {
            let inner = self.inner.lock().unwrap();
            (
                inner.runs.get(&b).cloned().unwrap_or_default(),
                inner.deltas.get(&b).cloned().unwrap_or_default(),
                inner.per_s.get(&b).cloned().unwrap_or_default(),
            )
        };
        // a request with no run of its own yet (still waiting or reading) has no figures: not the
        // slot's last request's
        let mine: Vec<SlotRun> = match since {
            Some(s) => runs.iter().filter(|(t, _)| *t >= s).map(|(_, r)| r.clone()).collect(),
            None => runs.back().map(|(_, r)| vec![r.clone()]).unwrap_or_default(),
        };
        if mine.is_empty() {
            return json!({"accept_pos": null, "accept_hist": null, "hit": null});
        }
        let mut c = Counts::default();
        for r in &mine {
            c.windows += r.counts.windows;
            c.tokens += r.counts.tokens;
            c.hits += r.counts.hits;
            c.lookups += r.counts.lookups;
            c.offloaded += r.counts.offloaded;
            c.files += r.counts.files;
        }
        // The accept pairs summed across the runs, per draft position.
        let n = mine.iter().map(|r| r.accept.len()).max().unwrap_or(0);
        let mut accept_sum: Vec<(i64, i64)> = Vec::with_capacity(n);
        for j in 0..n {
            let (mut a, mut o) = (0i64, 0i64);
            for r in &mine {
                if j < r.accept.len() {
                    a += r.accept[j].0;
                    o += r.accept[j].1;
                }
            }
            accept_sum.push((a, o));
        }
        let accept_pos = {
            let vals: Vec<Value> = accept_sum
                .iter()
                .filter(|(_, o)| *o > 0)
                .map(|(a, o)| json!(py_round(*a as f64 / *o as f64, 3)))
                .collect();
            if vals.is_empty() {
                json!(null)
            } else {
                json!(vals)
            }
        };
        // tokens per window a second, over the last HISTORY seconds
        let mut by_sec: HashMap<i64, f64> = HashMap::new();
        for (s, t, w) in per_s.iter() {
            if *w > 0 {
                by_sec.insert(*s, *t as f64 / *w as f64);
            }
        }
        let last = now as i64;
        let hist: Vec<Value> = ((last - HISTORY as i64 + 1)..=last)
            .map(|s| match by_sec.get(&s) {
                None => json!(null),
                Some(v) => json!(py_round(*v, 2)),
            })
            .collect();
        let accept_hist = if hist.iter().any(|v| !v.is_null()) {
            json!(hist)
        } else {
            json!(null)
        };
        let hit = hit_of(&c, &deltas, now);
        let mut out = Map::new();
        out.insert("accept_pos".to_string(), accept_pos);
        out.insert("accept_hist".to_string(), accept_hist);
        out.insert("hit".to_string(), hit);
        if !accept_sum.is_empty() {
            // the drafts a window offers count at each position they reach: their sum is all of them
            out.insert(
                "drafts_accepted".to_string(),
                json!(accept_sum.iter().map(|(a, _)| *a).sum::<i64>()),
            );
            out.insert(
                "drafts_offered".to_string(),
                json!(accept_sum.iter().map(|(_, o)| *o).sum::<i64>()),
            );
        }
        Value::Object(out)
    }

    /// The map's sample (console.py's `expert_map`): each expert's home, its lookups a second
    /// lately and a count of its recent lookups that fades by `DECAY` a second; null before the
    /// first XMAP line.
    pub fn expert_map(&self, now: f64) -> Value {
        let m = self.inner.lock().unwrap().map.clone();
        let Some(m) = m else {
            return json!(null);
        };
        let age = (now - m.t).max(0.0);
        let k = DECAY.powf(age);
        // lookups a second over the lines of about the last second: a line sent early (a request's
        // start or end) covers only a moment, and alone would read as no lookups for most experts
        let mut span = 0.0f64;
        let mut sums = vec![0i64; m.recent.len()];
        if age <= STALE_S {
            for (_, dt, routed) in m.lines.iter().rev() {
                if span >= RATE_MAP_S {
                    break;
                }
                span += dt;
                for (s, &n) in sums.iter_mut().zip(routed.iter()) {
                    *s += n;
                }
            }
        }
        let routed_json: Vec<Value> = sums
            .iter()
            .map(|&n| {
                if span > 0.0 {
                    json!(py_round(n as f64 / span, 2))
                } else {
                    json!(0)
                }
            })
            .collect();
        let recent_json: Vec<Value> = m.recent.iter().map(|&r| json!(py_round(r * k, 2))).collect();
        let mut out = Map::new();
        out.insert("kind".to_string(), json!(m.kind));
        out.insert("total".to_string(), json!(m.total));
        out.insert("window_s".to_string(), json!(1));
        out.insert("tier".to_string(), json!(m.homes));
        out.insert("routed".to_string(), json!(routed_json));
        out.insert("recent".to_string(), json!(recent_json));
        Value::Object(out)
    }

    /// Cumulative expert lookup tiers and per-position draft acceptance since the engine started
    /// (console.py's `prom_totals`).
    pub fn prom_totals(&self) -> Value {
        let inner = self.inner.lock().unwrap();
        let expert_lookups = if inner.has_expert_lookups {
            let mut m = Map::new();
            m.insert("vram".to_string(), json!(inner.expert_totals.vram));
            m.insert("peer".to_string(), json!(inner.expert_totals.peer));
            m.insert("ram".to_string(), json!(inner.expert_totals.ram));
            m.insert("ssd".to_string(), json!(inner.expert_totals.ssd));
            json!(m)
        } else {
            json!(null)
        };
        let accept_pos = if inner.accept_pos.is_empty() {
            json!(null)
        } else {
            json!(inner
                .accept_pos
                .iter()
                .map(|[a, o]| json!([a, o]))
                .collect::<Vec<Value>>())
        };
        let mut out = Map::new();
        out.insert("expert_lookups".to_string(), expert_lookups);
        out.insert("accept_pos".to_string(), accept_pos);
        Value::Object(out)
    }

    /// The decode-gap warnings of the latest XGAP, its steady-clock times placed on the server's
    /// clock with the receive time `r` as `epoch(t_ms) = r - (now_ms - t_ms) / 1000`; `card` is
    /// null: this engine does not say which card a slot runs on. Null before the first XGAP line
    /// (console.py's `gaps`).
    pub fn gaps(&self) -> Value {
        let gap = self.inner.lock().unwrap().gap.clone();
        let Some((h, r)) = gap else {
            return json!(null);
        };
        let epoch = |t_ms: i64| r - (h.now_ms as f64 - t_ms as f64) / 1000.0;
        let mut out = Map::new();
        out.insert("v".to_string(), json!(h.v));
        out.insert("enabled".to_string(), json!(h.enabled));
        out.insert("bar_ms".to_string(), json!(h.bar_ms));
        out.insert("counts".to_string(), json!(h.counts));
        out.insert("gap_max_ms".to_string(), json!(h.gap_max_ms));
        out.insert(
            "last".to_string(),
            json!(h
                .last
                .iter()
                .map(|g| {
                    let mut m = Map::new();
                    m.insert("slot".to_string(), json!(g.slot));
                    m.insert("card".to_string(), json!(null));
                    m.insert("t".to_string(), json!(py_round(epoch(g.t_ms), 3)));
                    m.insert("gap_ms".to_string(), json!(g.gap_ms));
                    m.insert("cause".to_string(), json!(g.cause));
                    m.insert("site".to_string(), json!(g.site));
                    Value::Object(m)
                })
                .collect::<Vec<Value>>()),
        );
        out.insert("slots".to_string(), json!(h.slots));
        out.insert("decode_busy_s".to_string(), json!(h.decode_busy_s));
        out.insert("decode_tokens".to_string(), json!(h.decode_tokens));
        out.insert("engine_start".to_string(), json!(epoch(h.start_ms)));
        Value::Object(out)
    }
}

/// console.py's `_hit` (a staticmethod): the slot's expert split and the lookup rates over the last
/// `RATE_SPAN_S` seconds of its delta history, or null when no window routed anything.
fn hit_of(c: &Counts, deltas: &VecDeque<(f64, Counts)>, now: f64) -> Value {
    let routed = c.lookups + c.offloaded;
    if routed <= 0 {
        return json!(null); // a dense model, or no window yet
    }
    let cpu = c.lookups - c.hits;
    let mut out = Map::new();
    out.insert("vram".to_string(), json!(py_round(c.hits as f64 / routed as f64, 3)));
    out.insert("peer".to_string(), json!(py_round(c.offloaded as f64 / routed as f64, 3)));
    out.insert("cpu".to_string(), json!(py_round(cpu as f64 / routed as f64, 3)));
    out.insert("lookups_s".to_string(), json!(null));
    out.insert("peer_s".to_string(), json!(null));
    out.insert("ram_s".to_string(), json!(null));
    let recent: Vec<&(f64, Counts)> = deltas.iter().filter(|(t, _)| now - *t <= RATE_SPAN_S).collect();
    // Python: `if deltas and now - deltas[-1][0] > STALE_S: ... elif len(recent) >= 2: ...`
    let stale = deltas.back().map(|(t, _)| now - *t > STALE_S).unwrap_or(false);
    if stale {
        // the slot's windows stopped
        out.insert("lookups_s".to_string(), json!(0));
        out.insert("peer_s".to_string(), json!(0));
        out.insert("ram_s".to_string(), json!(0));
    } else if recent.len() >= 2 {
        let span = recent.last().unwrap().0 - recent.first().unwrap().0;
        if span > 0.0 {
            let mut d_hits = 0i64;
            let mut d_lookups = 0i64;
            let mut d_off = 0i64;
            for (_, d) in recent.iter().skip(1) {
                d_hits += d.hits;
                d_lookups += d.lookups;
                d_off += d.offloaded;
            }
            out.insert("lookups_s".to_string(), json!(py_round_int((d_lookups + d_off) as f64 / span)));
            out.insert("peer_s".to_string(), json!(py_round_int(d_off as f64 / span)));
            out.insert("ram_s".to_string(), json!(py_round_int((d_lookups - d_hits) as f64 / span)));
        }
    }
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// The engine facts (console.py's norm_bus / parse_cards / parse_peer_slots /
// parse_l3 / engine_facts / hardware_view).
// ---------------------------------------------------------------------------

/// A PCI address as domain:bus:device.function in plain hex, so NVML's and CUDA's spellings compare
/// equal (console.py's `norm_bus`). Anything that is not `<hex>:<hex>:<hex>.<0-7>` normalises to "".
pub fn norm_bus(bus: &str) -> String {
    // Python: `re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])", str(bus or "").strip())`
    let s = bus.trim();
    let mut it = s.split(':');
    let (Some(dom), Some(b), Some(dev)) = (it.next(), it.next(), it.next()) else {
        return String::new();
    };
    if it.next().is_some() {
        return String::new();
    }
    let Some((func, function)) = dev.split_once('.') else {
        return String::new();
    };
    let hex_ok = |x: &str| !x.is_empty() && x.chars().all(|c| c.is_ascii_hexdigit());
    if !hex_ok(dom) || !hex_ok(b) || !hex_ok(func) {
        return String::new();
    }
    // The function is a single digit 0-7 (Python's `([0-7])`).
    let mut fc = function.chars();
    let ok = match (fc.next(), fc.next()) {
        (Some(c), None) => c.is_ascii_digit() && c <= '7',
        _ => false,
    };
    if !ok {
        return String::new();
    }
    let d = i64::from_str_radix(dom, 16).unwrap_or(0);
    let bb = i64::from_str_radix(b, 16).unwrap_or(0);
    let f = i64::from_str_radix(func, 16).unwrap_or(0);
    format!("{}:{}:{}.{}", d, bb, f, function)
}

/// One card's facts (console.py's `parse_cards` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct CardFacts {
    pub expert_slots: i64,
    pub h2d_gbps: Option<f64>,
    /// The expert bytes (`int(f[3]) << 20`).
    pub experts: i64,
    /// The KV bytes (`int(f[4]) << 20`), null when the engine does not say.
    pub kv: Option<i64>,
    /// The peer placement folded onto this card by `engine_facts` (console.py's `peer_slots`).
    pub peer_slots: Option<PeerSlots>,
}

/// The peer tiers' slot state and cumulative promotion-refill skips at the request boundary
/// (console.py's `parse_peer_slots` entry).
#[derive(Debug, Clone, PartialEq)]
pub struct PeerSlots {
    pub allocated: i64,
    pub mapped: i64,
    pub in_flight: i64,
    pub loaned: i64,
    pub unaccounted: i64,
    /// The five skip reasons, in wire order (`no_source_mapping`, `source_in_flight`,
    /// `destination_mapped`, `missing_host_copy`, `destination_in_flight`).
    pub skipped_refills: IndexMap<String, i64>,
}

impl PeerSlots {
    /// The JSON the page's hardware view carries (console.py's `parse_peer_slots` entry shape).
    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("allocated".to_string(), json!(self.allocated));
        m.insert("mapped".to_string(), json!(self.mapped));
        m.insert("in_flight".to_string(), json!(self.in_flight));
        m.insert("loaned".to_string(), json!(self.loaned));
        m.insert("unaccounted".to_string(), json!(self.unaccounted));
        m.insert("skipped_refills".to_string(), json!(self.skipped_refills));
        Value::Object(m)
    }
}

/// The skip reasons, in wire order (console.py's `parse_peer_slots`).
const REFILL_REASONS: [&str; 5] = [
    "no_source_mapping",
    "source_in_flight",
    "destination_mapped",
    "missing_host_copy",
    "destination_in_flight",
];

/// INFO `cards=<bus>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->>;...` as
/// `{bus: CardFacts}` (console.py's `parse_cards`; experts and kv in bytes; kv null when the engine
/// does not say). A malformed entry is skipped.
pub fn parse_cards(words: &str) -> IndexMap<String, CardFacts> {
    let mut out = IndexMap::new();
    for part in words.split(';') {
        let f: Vec<&str> = part.split('/').collect();
        if f.len() != 5 {
            continue;
        }
        let expert_slots = match parse_py_int(f[1]) {
            Some(v) => v,
            None => continue,
        };
        let h2d_gbps = if f[2] == "-" {
            None
        } else {
            match parse_py_float(f[2]) {
                Some(v) => Some(v),
                None => continue,
            }
        };
        let experts = match parse_py_int(f[3]) {
            Some(v) => v,
            None => continue,
        };
        let kv = if f[4] == "-" {
            None
        } else {
            match parse_py_int(f[4]) {
                Some(v) => Some(v << 20),
                None => continue,
            }
        };
        out.insert(
            norm_bus(f[0]),
            CardFacts {
                expert_slots,
                h2d_gbps,
                experts: experts << 20,
                kv,
                peer_slots: None,
            },
        );
    }
    out
}

/// The peer tiers' slot state and cumulative promotion-refill skips (console.py's
/// `parse_peer_slots`): `<bus>/<allocated>/<mapped>/<in_flight>/<loaned>/<5 skip counts>/<unaccounted>;...`.
/// An entry whose first nine words are not decimal digits, or whose last is not (an optional `-`
/// prefix aside), is skipped.
pub fn parse_peer_slots(words: &str) -> IndexMap<String, PeerSlots> {
    let mut out = IndexMap::new();
    for part in words.split(';') {
        let fields: Vec<&str> = part.split('/').collect();
        if fields.is_empty() {
            continue;
        }
        let bus = fields[0];
        let rest = &fields[1..];
        if bus.is_empty() || rest.len() != 10 {
            continue;
        }
        // Python: `all(v.isdecimal() for v in fields[:-1])` and
        // `fields[-1].removeprefix("-").isdecimal()`.
        if !rest[..9]
            .iter()
            .all(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
        {
            continue;
        }
        let last = rest[9].strip_prefix('-').unwrap_or(rest[9]);
        if last.is_empty() || !last.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let values: Option<Vec<i64>> = rest.iter().map(|v| parse_py_int(v)).collect();
        let Some(values) = values else { continue };
        let mut skipped = IndexMap::new();
        for (name, &v) in REFILL_REASONS.iter().zip(&values[4..9]) {
            skipped.insert(name.to_string(), v);
        }
        out.insert(
            norm_bus(bus),
            PeerSlots {
                allocated: values[0],
                mapped: values[1],
                in_flight: values[2],
                loaned: values[3],
                unaccounted: values[9],
                skipped_refills: skipped,
            },
        );
    }
    out
}

/// INFO `cpu_l3=0-7,16-23;8-15,24-31` as the logical processors of each L3 cache (console.py's
/// `parse_l3`).
pub fn parse_l3(words: &str) -> Vec<Vec<i64>> {
    let mut groups = Vec::new();
    for part in words.split(';') {
        let mut g = Vec::new();
        for r in part.split(',') {
            let (lo, hi) = match r.split_once('-') {
                Some((lo, hi)) => (lo, Some(hi)),
                None => (r, None),
            };
            let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
            if !digits(lo) {
                continue;
            }
            if let Some(h) = hi {
                if !digits(h) {
                    continue;
                }
            }
            let lo_v: i64 = lo.parse().unwrap_or(0);
            let hi_v: i64 = match hi {
                Some(h) if !h.is_empty() => h.parse().unwrap_or(lo_v),
                _ => lo_v,
            };
            g.extend(lo_v..=hi_v);
        }
        if !g.is_empty() {
            groups.push(g);
        }
    }
    groups
}

/// Takes the per-card and CPU words out of the engine's INFO facts; with cards, the engine's expert
/// slots are their sum, the one count every view shows (console.py's `engine_facts`). `info` is
/// mutated exactly as Python's does: `cards`, `peer_slots` and `cpu_l3` are popped, and `expert_slots`
/// is derived from the card table when the engine reported one.
pub fn engine_facts(
    info: &mut Map<String, Value>,
) -> (IndexMap<String, CardFacts>, Vec<Vec<i64>>) {
    let word = |info: &mut Map<String, Value>, key: &str| {
        info.remove(key).map(|v| match v {
            Value::String(s) => s,
            other => other.to_string(),
        })
    };
    let mut cards = parse_cards(&word(info, "cards").unwrap_or_default());
    for (bus, slots) in parse_peer_slots(&word(info, "peer_slots").unwrap_or_default()) {
        if let Some(card) = cards.get_mut(&bus) {
            card.peer_slots = Some(slots);
        }
    }
    let l3 = parse_l3(&word(info, "cpu_l3").unwrap_or_default());
    if !cards.is_empty() {
        let total: i64 = cards.values().map(|c| c.expert_slots).sum();
        info.insert("expert_slots".to_string(), json!(total));
    }
    (cards, l3)
}

/// An int fact from the info block (Python's `int(info.get(name) or 0)`).
pub(crate) fn fact_int(info: &Map<String, Value>, name: &str) -> i64 {
    match info.get(name) {
        None => 0,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0),
        Some(Value::String(s)) => {
            if s.is_empty() {
                0
            } else {
                parse_py_int(s).unwrap_or(0)
            }
        }
        Some(Value::Bool(b)) => i64::from(*b),
        _ => 0,
    }
}

/// A bool fact from the info block (Python's truthiness check on `info.get(name)`).
#[allow(dead_code)] // staged: the engine console reads boolean facts from the info block with this.
pub(crate) fn fact_bool(info: &Map<String, Value>, name: &str) -> bool {
    match info.get(name) {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_i64().unwrap_or(0) != 0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(Value::Null) => false,
    }
}

/// The sampler's reading with what needs the engine (console.py's `hardware_view`): each card's
/// experts, measured link and VRAM split, the load of each L3 group of processors (a CCD), and used
/// RAM split into the engine's expert tier and the rest. `now` is the telemetry's `now` block (copied,
/// never mutated in place); `static_` the `static` block (its `gpus` map index to bus); `info` the
/// engine's facts (read for `ram_experts_mib`).
pub fn hardware_view(
    now: &Value,
    static_: &Value,
    info: &Map<String, Value>,
    cards: &IndexMap<String, CardFacts>,
    l3: &[Vec<i64>],
) -> Value {
    let mut hw = now.as_object().cloned().unwrap_or_default();
    // The index -> normalised bus map from the static block's gpus.
    let mut bus_map: HashMap<i64, String> = HashMap::new();
    if let Some(gpus) = static_.get("gpus").and_then(|g| g.as_array()) {
        for g in gpus {
            if let (Some(idx), Some(bus)) = (g.get("index").and_then(|v| v.as_i64()), g.get("bus")) {
                bus_map.insert(idx, norm_bus(bus.as_str().unwrap_or("")));
            }
        }
    }
    // Each GPU reading gains the card's figures.
    let mut gpus_out = Vec::new();
    if let Some(gpus) = hw.get("gpus").and_then(|g| g.as_array()).cloned() {
        for g in gpus {
            let mut gpu = g.as_object().cloned().unwrap_or_default();
            let card = g
                .get("index")
                .and_then(|v| v.as_i64())
                .and_then(|idx| bus_map.get(&idx))
                .and_then(|bus| cards.get(bus));
            let used = g.get("mem_used").and_then(|v| v.as_i64());
            let mut parts: Option<Value> = None;
            if let (Some(c), Some(used)) = (card, used) {
                let kv = c.kv.unwrap_or(0);
                let mut pm = Map::new();
                pm.insert("experts".to_string(), json!(c.experts));
                pm.insert("kv".to_string(), match c.kv {
                    None => json!(null),
                    Some(v) => json!(v),
                });
                pm.insert("other".to_string(), json!((used - c.experts - kv).max(0)));
                parts = Some(Value::Object(pm));
            }
            gpu.insert(
                "expert_slots".to_string(),
                match card {
                    Some(c) => json!(c.expert_slots),
                    None => json!(null),
                },
            );
            gpu.insert(
                "h2d_gbps".to_string(),
                match card.and_then(|c| c.h2d_gbps) {
                    Some(v) => json!(v),
                    None => json!(null),
                },
            );
            gpu.insert("vram_parts".to_string(), parts.unwrap_or(json!(null)));
            if let Some(ps) = card.and_then(|c| c.peer_slots.as_ref()) {
                gpu.insert("peer_slots".to_string(), ps.to_json());
            }
            gpus_out.push(Value::Object(gpu));
        }
    }
    hw.insert("gpus".to_string(), json!(gpus_out));
    // The load of each L3 group of processors (a CCD).
    let cores = hw.remove("cpu_cores");
    hw.insert("cpu_ccd".to_string(), json!(null));
    if let Some(cores_arr) = cores.and_then(|c| c.as_array().cloned()) {
        if !cores_arr.is_empty() && l3.len() > 1 {
            let mut ccd = Vec::new();
            for group in l3 {
                let vals: Vec<f64> = group
                    .iter()
                    .filter_map(|&i| {
                        let idx = i as usize;
                        if idx < cores_arr.len() {
                            cores_arr.get(idx).and_then(|v| v.as_f64())
                        } else {
                            None
                        }
                    })
                    .collect();
                if vals.is_empty() {
                    ccd.push(json!(null));
                } else {
                    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                    ccd.push(json!(py_round(mean, 1)));
                }
            }
            hw.insert("cpu_ccd".to_string(), json!(ccd));
        }
    }
    // Used RAM split into the engine's expert tier and the rest.
    let cached = hw.remove("ram_cached");
    let used = hw.get("ram_used").and_then(|v| v.as_i64());
    hw.insert("ram_parts".to_string(), json!(null));
    if let (Some(cached_v), Some(used_v)) = (cached.and_then(|c| c.as_i64()), used) {
        let experts = used_v.min(fact_int(info, "ram_experts_mib") << 20);
        let mut pm = Map::new();
        pm.insert("experts".to_string(), json!(experts));
        pm.insert("page_cache".to_string(), json!(cached_v));
        pm.insert("other".to_string(), json!(used_v - experts));
        hw.insert("ram_parts".to_string(), Value::Object(pm));
    }
    Value::Object(hw)
}

// ---------------------------------------------------------------------------
// Mirror tests: serve/tests/test_console_lines.py (`Lines` + `Hardware`).
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// The XGAP line the Python tests use (test_console_lines.py's `XGAP`).
    const XGAP: &str = "XGAP v=1 enabled=1 bar_ms=50 now_ms=5000 start_ms=1000 counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0 gap_max_ms=12.5 decode_busy_s=3.250 decode_tokens=812 last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window slots=0:12.5,2:9.0";

    fn close(a: f64, b: f64, places: u32) -> bool {
        (a - b).abs() < 10f64.powi(-(places as i32)) / 2.0
    }

    // ---- test_parse (Lines.test_parse) ----

    #[test]
    fn parse_reads_the_slot_and_map_lines() {
        assert_eq!(
            parse_xslot("XSLOT 2 10 25 80 100 20 3 9/10,5/9,1/4").unwrap(),
            (
                2,
                SlotRun {
                    counts: Counts {
                        windows: 10,
                        tokens: 25,
                        hits: 80,
                        lookups: 100,
                        offloaded: 20,
                        files: 3,
                    },
                    accept: vec![(9, 10), (5, 9), (1, 4)],
                }
            )
        );
        assert_eq!(parse_xslot("XSLOT 0 3 3 0 0 0 0 -").unwrap().1.accept, vec![]);
        assert!(parse_xslot("XSLOT 0 x").is_none());
        assert_eq!(
            parse_xmap("XMAP experts 20480 0123 4,0,1,2").unwrap(),
            ("experts", 20480, vec![0, 1, 2, 3], vec![4, 0, 1, 2])
        );
        assert!(parse_xmap("XMAP experts 20480 012 4,0").is_none(), "home/routed length mismatch");
        assert_eq!(
            parse_xmap("XMAP weights 900 0012 0,0,0,0").unwrap(),
            ("weights", 900, vec![0, 0, 1, 2], vec![0, 0, 0, 0])
        );
        assert!(parse_xmap("XMAP 20480 0123 4,0,1,2").is_none(), "no kind");
    }

    // ---- Lines.test_a_slots_acceptance_split_and_rates ----

    #[test]
    fn a_slots_acceptance_split_and_rates() {
        let c = ConsoleLines::new();
        assert!(!c.feed("T 5", 1000.0), "not one of the families");
        assert_eq!(
            c.slot(0, None, 1000.0),
            json!({"accept_pos": null, "accept_hist": null, "hit": null})
        );
        c.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8", 1000.0);
        c.feed("XSLOT 0 20 60 120 180 20 0 16/20,8/16", 1001.0);
        let v = c.slot(0, None, 1001.0);
        assert_eq!(v["accept_pos"], json!([0.8, 0.5]));
        assert_eq!(
            v["hit"],
            json!({"vram": 0.6, "peer": 0.1, "cpu": 0.3, "lookups_s": 100, "peer_s": 10, "ram_s": 30})
        );
        assert_eq!(v["accept_hist"].as_array().unwrap().last().unwrap(), &json!(3.0), "30 tokens over 10 windows this second");
        assert_eq!(v["accept_hist"].as_array().unwrap().len(), HISTORY);
        // its windows stopped: no rate
        let v = c.slot(0, None, 1006.0);
        assert_eq!(v["hit"]["lookups_s"], json!(0));
        assert_eq!(v["hit"]["ram_s"], json!(0));
        assert_eq!(v["hit"]["vram"], json!(0.6), "the request's split stays");
    }

    // ---- Lines.test_a_new_request_counts_from_zero ----

    #[test]
    fn a_new_request_counts_from_zero() {
        let c = ConsoleLines::new();
        c.feed("XSLOT 1 50 100 10 10 0 0 -", 1000.0);
        c.feed("XSLOT 1 0 0 0 0 0 0 -", 1001.0); // the next request's start
        c.feed("XSLOT 1 4 12 0 0 0 0 8/8", 1002.0);
        let v = c.slot(1, None, 1002.0);
        assert_eq!(v["accept_hist"].as_array().unwrap().last().unwrap(), &json!(3.0));
        assert_eq!(v["accept_pos"], json!([1.0]));
        assert!(v["hit"].is_null(), "no lookups: a dense model");
    }

    // ---- Lines.test_a_request_in_several_engine_runs_adds_them_up ----

    #[test]
    fn a_request_in_several_engine_runs_adds_them_up() {
        let c = ConsoleLines::new();
        c.feed("XSLOT 0 9 9 9 10 0 0 4/8", 1000.0); // the previous request
        let started = 1010.0;
        c.feed("XSLOT 0 0 0 0 0 0 0 -", 1010.1);
        c.feed("XSLOT 0 10 30 60 90 10 0 8/10,4/8", 1010.1); // its first run
        c.feed("XSLOT 0 0 0 0 0 0 0 -", 1010.6); // the next pass, a run of its own
        c.feed("XSLOT 0 5 10 30 40 0 0 2/4", 1010.6);
        let v = c.slot(0, Some(started), 1010.6);
        assert_eq!(v["accept_pos"], json!([py_round(10.0 / 14.0, 3), 0.5]));
        assert_eq!(v["hit"]["vram"], json!(py_round(90.0 / 140.0, 3)));
        assert_eq!(v["hit"]["cpu"], json!(py_round(40.0 / 140.0, 3)));
        assert_eq!(v["drafts_accepted"], json!(14), "every run's drafts");
        assert_eq!(v["drafts_offered"], json!(22));
        assert_eq!(c.slot(0, None, 1010.6)["accept_pos"], json!([0.5]), "no start given: the last run");
        // still reading: no run of its own since `clk.t - 1`
        assert_eq!(
            c.slot(0, Some(1015.6 - 1.0), 1015.6),
            json!({"accept_pos": null, "accept_hist": null, "hit": null})
        );
    }

    // ---- Lines.test_the_expert_map_fades ----

    #[test]
    fn the_expert_map_fades() {
        let c = ConsoleLines::new();
        assert!(c.expert_map(1000.0).is_null());
        c.feed("XMAP experts 8 0123 2,0,0,4", 1000.0);
        let m = c.expert_map(1000.0);
        assert_eq!(m["kind"], json!("experts"));
        assert_eq!(m["total"], json!(8));
        assert_eq!(m["tier"], json!([0, 1, 2, 3]));
        assert_eq!(m["routed"], json!([2.0, 0.0, 0.0, 4.0]), "Python's 0 == 0.0; the wire form is a float");
        assert_eq!(m["recent"], json!([2.0, 0.0, 0.0, 4.0]));
        c.feed("XMAP experts 8 0123 1,0,0,0", 1000.5);
        let m = c.expert_map(1000.5);
        assert_eq!(m["routed"], json!([2.0, 0.0, 0.0, 2.67]), "a second over this line and the one before");
        assert!(close(m["recent"][0].as_f64().unwrap(), 2.0 * DECAY.powf(0.5) + 1.0, 2));
        // nothing since: no lookups now, faded
        let m = c.expert_map(1010.5);
        assert_eq!(m["routed"], json!([0, 0, 0, 0]));
        assert!(m["recent"][3].as_f64().unwrap() < 1.0);
    }

    // ---- Lines.test_expert_map_is_thread_safe_under_concurrent_xmap_feeds ----

    #[test]
    fn the_expert_map_is_thread_safe_under_concurrent_xmap_feeds() {
        let c = Arc::new(ConsoleLines::new());
        c.feed("XMAP experts 8 0123 1,2,3,4", 1000.0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let writer = {
            let c = c.clone();
            let stop = stop.clone();
            std::thread::spawn(move || {
                for i in 0..1000 {
                    c.feed(&format!("XMAP experts 8 0123 {},1,2,3", i % 5), 1000.0 + i as f64 * 0.001);
                }
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
            })
        };
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let c = c.clone();
                let stop = stop.clone();
                let errors = errors.clone();
                std::thread::spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                        let m = c.expert_map(1000.5);
                        if !m.is_null() && m["total"] != json!(8) {
                            errors.lock().unwrap().push(format!("total {}", m["total"]));
                        }
                    }
                })
            })
            .collect();
        writer.join().unwrap();
        for r in readers {
            r.join().unwrap();
        }
        assert!(errors.lock().unwrap().is_empty());
    }

    // ---- Lines.test_xgap_parsing ----

    #[test]
    fn xgap_parsing() {
        let h = parse_xgap(XGAP).unwrap();
        assert_eq!((h.v, h.enabled, h.bar_ms, h.now_ms, h.start_ms), (1, true, 50.0, 5000, 1000));
        assert_eq!(
            h.counts,
            [("window_gpu", 3), ("cpu_offload", 0), ("kv", 7), ("emit", 1), ("idle", 2), ("command", 0), ("other", 0)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect::<IndexMap<_, _>>()
        );
        assert_eq!((h.gap_max_ms, h.decode_busy_s, h.decode_tokens), (12.5, 3.25, 812));
        assert_eq!(
            h.last,
            vec![
                GapLast {
                    slot: 2,
                    t_ms: 4900,
                    gap_ms: 60.0,
                    cause: "window_gpu".into(),
                    site: "decode_window".into()
                },
                GapLast {
                    slot: 0,
                    t_ms: 4000,
                    gap_ms: 51.5,
                    cause: "emit".into(),
                    site: "batch_window".into()
                }
            ]
        );
        assert_eq!(
            h.slots,
            [("0", 12.5), ("2", 9.0)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect::<IndexMap<_, _>>()
        );
        let empty = parse_xgap(
            &XGAP
                .replace(
                    "last=2:4900:60.0:window_gpu:decode_window;0:4000:51.5:emit:batch_window",
                    "last=-",
                )
                .replace("slots=0:12.5,2:9.0", "slots=-"),
        )
        .unwrap();
        assert_eq!((empty.enabled, empty.last.is_empty(), empty.slots.is_empty()), (true, true, true));
        assert!(parse_xgap("XSLOT 0 1 1 0 0 0 0 -").is_none());
        assert!(parse_xgap(&XGAP.replace("now_ms=5000", "now_ms=5x00")).is_none());
        assert!(parse_xgap(&XGAP.replace("v=1", "v=2")).is_none(), "a later version is not this format");
    }

    // ---- Lines.test_the_xgap_parser_names_the_counts_and_keeps_sites_whole ----

    #[test]
    fn the_xgap_parser_names_the_counts_and_keeps_sites_whole() {
        let shuffled = XGAP.replace(
            "counts=window_gpu:3,cpu_offload:0,kv:7,emit:1,idle:2,command:0,other:0",
            "counts=other:0,command:0,idle:2,emit:1,kv:7,cpu_offload:0,window_gpu:3",
        );
        assert_eq!(parse_xgap(&shuffled).unwrap().counts, parse_xgap(XGAP).unwrap().counts);
        assert!(
            parse_xgap(&XGAP.replace("window_gpu:3", "gpu_window:3")).is_none(),
            "a known name gone: missing"
        );
        let future = XGAP.replace("other:0", "other:0,future_cause:3");
        assert_eq!(parse_xgap(&future).unwrap().counts, parse_xgap(XGAP).unwrap().counts, "a newer engine's cause: ignored");
        assert_eq!(parse_xgap(&format!("{} newkey=1", XGAP)).unwrap().now_ms, 5000, "a newer engine's key: ignored");
        assert!(parse_xgap(&XGAP.replace("other:0", "other:0,other:1")).is_none(), "a known name repeated");
        assert_eq!(
            parse_xgap(&XGAP.replace("decode_window", "a:b")).unwrap().last[0].site,
            "a:b"
        );
    }

    // ---- Lines.test_the_gaps_place_the_engine_clock_on_the_receive_time ----

    #[test]
    fn the_gaps_place_the_engine_clock_on_the_receive_time() {
        let c = ConsoleLines::new();
        assert!(c.gaps().is_null());
        assert!(c.feed(XGAP, 1000.0));
        assert_eq!(
            c.gaps(),
            json!({
                "v": 1, "enabled": true, "bar_ms": 50.0,
                "counts": {"window_gpu": 3, "cpu_offload": 0, "kv": 7, "emit": 1, "idle": 2, "command": 0, "other": 0},
                "gap_max_ms": 12.5,
                "last": [{"slot": 2, "card": null, "t": 999.9, "gap_ms": 60.0, "cause": "window_gpu", "site": "decode_window"},
                         {"slot": 0, "card": null, "t": 999.0, "gap_ms": 51.5, "cause": "emit", "site": "batch_window"}],
                "slots": {"0": 12.5, "2": 9.0}, "decode_busy_s": 3.25, "decode_tokens": 812, "engine_start": 996.0
            })
        );
    }

    // ---- Hardware.test_peer_slots_follow_the_card_bus ----

    #[test]
    fn peer_slots_follow_the_card_bus() {
        let mut info: Map<String, Value> = serde_json::from_value(json!({
            "cards": "0000:01:00.0/2/-/1/0;0000:08:00.0/4/-/2/0",
            "peer_slots": "00000000:08:00.0/4/3/1/0/1/2/3/4/5/0;bad/3;0000:01:00.0/2/x/0/0/0/0/0/0/0/0"
        }))
        .unwrap();
        let (cards, l3) = engine_facts(&mut info);
        let current = json!({"gpus": [{"index": 1}, {"index": 0}]});
        let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "0000:08:00.0"}]});
        let hw = hardware_view(&current, &static_, &info, &cards, &l3);
        let gpus = hw["gpus"].as_array().unwrap();
        // gpus[0] is index 1 (the peer card), gpus[1] is index 0 (the main card).
        let (peer, main) = (&gpus[0], &gpus[1]);
        assert!(main.get("peer_slots").is_none());
        assert_eq!(
            peer["peer_slots"],
            json!({"allocated": 4, "mapped": 3, "in_flight": 1, "loaned": 0, "unaccounted": 0,
                   "skipped_refills": {"no_source_mapping": 1, "source_in_flight": 2, "destination_mapped": 3,
                                       "missing_host_copy": 4, "destination_in_flight": 5}})
        );
    }

    // ---- Hardware.test_a_kv_floor_shows_in_the_kv_part ----

    #[test]
    fn a_kv_floor_shows_in_the_kv_part() {
        let mut info: Map<String, Value> =
            serde_json::from_value(json!({"cards": "0000:01:00.0/6348/-/6348/20480;0000:08:00.0/9000/-/28000/0"}))
                .unwrap();
        let (cards, l3) = engine_facts(&mut info);
        let mem0 = (30.8f64 * (1u64 << 30) as f64) as i64;
        let now = json!({"gpus": [{"index": 0, "mem_used": mem0}, {"index": 1, "mem_used": 29i64 << 30}]});
        let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "0000:08:00.0"}]});
        let hw = hardware_view(&now, &static_, &Map::new(), &cards, &l3);
        let gpus = hw["gpus"].as_array().unwrap();
        let (main, peer) = (&gpus[0], &gpus[1]);
        assert_eq!(main["vram_parts"]["kv"], json!(20i64 << 30));
        assert_eq!(main["vram_parts"]["other"], json!(mem0 - (6348i64 << 20) - (20i64 << 30)));
        assert_eq!(peer["vram_parts"]["kv"], json!(0));
    }

    // ---- Hardware.test_cards_and_groups ----

    #[test]
    fn cards_and_groups() {
        let cards = parse_cards("0000:01:00.0/9052/52.1/23869/512;0000:08:00.0/5497/-/14500/0;bad/1/2");
        assert_eq!(cards.len(), 2);
        let c = cards.get("0:1:0.0").unwrap();
        assert_eq!(c.expert_slots, 9052);
        assert_eq!(c.h2d_gbps, Some(52.1));
        assert_eq!(c.experts, 23869i64 << 20);
        assert_eq!(c.kv, Some(512i64 << 20));
        let c = cards.get("0:8:0.0").unwrap();
        assert_eq!(c.h2d_gbps, None);
        assert_eq!(c.kv, Some(0));
        assert_eq!(parse_l3("0-2,8;3-4"), vec![vec![0, 1, 2, 8], vec![3, 4]]);

        let mut info: Map<String, Value> = serde_json::from_value(json!({
            "cards": "0000:01:00.0/9052/52.1/20480/-;0000:08:00.0/5497/-/10240/0",
            "cpu_l3": "0-1;2-3",
            "expert_slots": 388
        }))
        .unwrap();
        let (cards, l3) = engine_facts(&mut info);
        assert_eq!(info, serde_json::from_value::<Map<String, Value>>(json!({"expert_slots": 14549})).unwrap(), "every card's experts, one count");
        let now = json!({
            "gpus": [{"index": 0, "mem_used": 30i64 << 30}, {"index": 1, "mem_used": 12i64 << 30}],
            "cpu_cores": [10.0, 30.0, 50.0, 50.0], "ram_used": 100i64 << 30, "ram_cached": 20i64 << 30
        });
        let static_ = json!({"gpus": [{"index": 0, "bus": "0000:01:00.0"}, {"index": 1, "bus": "00000000:08:00.0"}]});
        let info2: Map<String, Value> =
            serde_json::from_value(json!({"ram_experts_mib": 60i64 << 10})).unwrap();
        let hw = hardware_view(&now, &static_, &info2, &cards, &l3);
        let gpus = hw["gpus"].as_array().unwrap();
        assert_eq!(
            [
                (gpus[0]["expert_slots"].as_i64().unwrap(), gpus[0]["h2d_gbps"].as_f64().unwrap()),
                (gpus[1]["expert_slots"].as_i64().unwrap(), gpus[1]["h2d_gbps"].as_f64().unwrap_or(-1.0)),
            ],
            [(9052, 52.1), (5497, -1.0)]
        );
        assert_eq!(
            vec![gpus[0]["vram_parts"].clone(), gpus[1]["vram_parts"].clone()],
            vec![
                json!({"experts": 20i64 << 30, "kv": null, "other": 10i64 << 30}),
                json!({"experts": 10i64 << 30, "kv": 0, "other": 2i64 << 30}),
            ]
        );
        assert_eq!(hw["cpu_ccd"], json!([20.0, 50.0]));
        assert_eq!(hw["ram_parts"], json!({"experts": 60i64 << 30, "page_cache": 20i64 << 30, "other": 40i64 << 30}));
        assert!(hw.get("cpu_cores").is_none());
        let bare = hardware_view(
            &json!({"gpus": [{"index": 0}], "ram_used": 1, "ram_cached": null}),
            &json!({}),
            &Map::new(),
            &IndexMap::new(),
            &[],
        );
        assert_eq!(
            (
                bare["cpu_ccd"].is_null(),
                bare["ram_parts"].is_null(),
                bare["gpus"][0]["expert_slots"].is_null()
            ),
            (true, true, true)
        );
    }
}