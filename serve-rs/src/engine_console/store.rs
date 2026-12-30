#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The console lines themselves (console.py's ConsoleLines).
// ---------------------------------------------------------------------------

/// The XMAP state (console.py's `self.map`).
#[derive(Debug, Clone)]
pub(super) struct MapState {
    pub(super) t: f64,
    pub(super) kind: String,
    pub(super) total: i64,
    pub(super) homes: Vec<i64>,
    /// `(now, dt, routed)` per line, newest last (Python's `deque(maxlen=16)`).
    pub(super) lines: VecDeque<(f64, f64, Vec<i64>)>,
    /// The faded recent lookups per cell.
    pub(super) recent: Vec<f64>,
}

/// The cumulative expert lookup tiers (console.py's `self._expert_totals`).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ExpertTotals {
    pub(super) vram: i64,
    pub(super) peer: i64,
    pub(super) ram: i64,
    pub(super) ssd: i64,
}

/// The `ConsoleLines` state (console.py's `__init__`).
#[derive(Debug, Default)]
pub(super) struct Inner {
    /// The latest XSLOT counts of each slot (Python's `self.slots`).
    pub(super) slots: HashMap<i64, SlotRun>,
    /// slot -> `(start time, its latest counts)` per engine run (Python's `self.runs`).
    pub(super) runs: HashMap<i64, VecDeque<(f64, SlotRun)>>,
    /// slot -> `(time, d counts)` (Python's `self.deltas`).
    pub(super) deltas: HashMap<i64, VecDeque<(f64, Counts)>>,
    /// slot -> `(second, d tokens, d windows)` (Python's `self.per_s`).
    pub(super) per_s: HashMap<i64, VecDeque<(i64, i64, i64)>>,
    /// The latest XMAP (Python's `self.map`).
    pub(super) map: Option<MapState>,
    /// The latest XGAP and the time it was received (Python's `self.gap`).
    pub(super) gap: Option<(GapFacts, f64)>,
    /// The cumulative expert lookup tiers (Python's `self._expert_totals`).
    pub(super) expert_totals: ExpertTotals,
    /// Whether any XSLOT line carried expert lookups (Python's `self._has_expert_lookups`).
    pub(super) has_expert_lookups: bool,
    /// `[accepted, offered]` per 0-based draft position (Python's `self._accept_pos`).
    pub(super) accept_pos: Vec<[i64; 2]>,
}

/// Python's `serve/engine/console.py` `ConsoleLines`: the latest XSLOT counts of each slot, the
/// recent deltas behind their rates, the expert map and the latest XGAP.
///
/// The clock is a parameter of `feed`/`slot`/`expert_map` (Python's `self.clock`); `prom_totals`
/// and `gaps` read the stored receive time, exactly as Python's do.
#[derive(Debug, Default)]
pub struct ConsoleLines {
    pub(super) inner: Mutex<Inner>,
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
    pub(super) fn note_slot(&self, b: i64, c: SlotRun, now: f64) {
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
    pub(super) fn note_map(&self, kind: &str, total: i64, homes: Vec<i64>, routed: Vec<i64>, now: f64) {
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
pub(super) fn hit_of(c: &Counts, deltas: &VecDeque<(f64, Counts)>, now: f64) -> Value {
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
