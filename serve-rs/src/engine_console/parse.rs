#[allow(unused_imports)]
use super::*;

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
pub(super) const RUNS_CAP: usize = 16;
/// The per-second buckets a slot keeps (console.py's `deque(maxlen=HISTORY * 3)`).
pub(super) const PER_S_CAP: usize = HISTORY * 3;

// ---------------------------------------------------------------------------
// Python's int()/float() semantics on the fact words.
// ---------------------------------------------------------------------------

/// Python's `int(word)`: ASCII digits with an optional leading sign, nothing else.
pub(super) fn parse_py_int(word: &str) -> Option<i64> {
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
pub(super) fn parse_py_float(word: &str) -> Option<f64> {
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
pub(super) fn py_round_int(x: f64) -> i64 {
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
    pub(super) fn get(&self, name: &str) -> i64 {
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
    pub(super) fn delta(c: &Counts, prev: &Counts) -> Counts {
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
    pub(super) fn to_json(&self) -> Value {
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
