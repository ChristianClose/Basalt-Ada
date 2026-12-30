#[allow(unused_imports)]
use super::*;

/// A part's name in a console line. Python's `LoadBars.key`.
pub(super) fn key_of(gpus: &[i64], target: &str) -> String {
    if let Some(rest) = target.strip_prefix("cuda") {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
            if let Ok(ord) = rest.parse::<usize>() {
                if ord < gpus.len() {
                    return format!("cuda{}", gpus[ord]);
                }
            }
        }
    }
    target.to_string()
}

/// A row's name. Python's `LoadBars.label`.
pub(super) fn label_of(b: &Bars, target: &str, staged: bool) -> String {
    let name = if target == WEIGHTS { LABEL } else { target };
    if target != WEIGHTS || b.into.is_empty() || !staged {
        return name.to_string();
    }
    let head = format!(
        "{name}: {}",
        ljust(&key_of(&b.gpus, &b.into), b.into_pad)
    );
    if b.shares.is_empty() {
        return head;
    }
    let width = b
        .shares
        .values()
        .map(|sh| part(sh.total, sh.total).chars().count())
        .max()
        .unwrap_or(0);
    let shown = match b.shares.get(&b.into) {
        Some(sh) => part(sh.done, sh.total),
        None => String::new(),
    };
    format!("{head} {}", rjust(&shown, width))
}

/// The plan's split of `done` bytes by destination. Python's `LoadBars.split`.
pub(super) fn split_of(b: &Bars, done: i64) -> String {
    let parts: Vec<(&str, i64)> = b
        .shares
        .iter()
        .map(|(t, sh)| (t.as_str(), sh.total))
        .collect();
    if parts.is_empty() {
        return String::new();
    }
    let tenths: Vec<f64> = parts.iter().map(|(_, bytes)| *bytes as f64 / GIB * 10.0).collect();
    let mut units: Vec<i64> = tenths.iter().map(|x| x.floor() as i64).collect();
    if parts.iter().map(|(_, bytes)| *bytes).sum::<i64>() == done {
        // largest remainders take the tenths the floors left
        let left = py_round(done as f64 / GIB * 10.0) as i64 - units.iter().sum::<i64>();
        let take = left.max(0) as usize;
        let mut order: Vec<usize> = (0..parts.len()).collect();
        // Python's stable sort by `units[i] - tenths[i]`; Rust's sort_by is stable too.
        order.sort_by(|&x, &y| {
            (units[x] as f64 - tenths[x])
                .partial_cmp(&(units[y] as f64 - tenths[y]))
                .unwrap_or(Ordering::Equal)
        });
        for &i in order.iter().take(take) {
            units[i] += 1;
        }
    } else {
        // a miscounted start: each part as it is
        units = tenths.iter().map(|x| py_round(*x) as i64).collect();
    }
    parts
        .iter()
        .zip(units.iter())
        .map(|((t, _), u)| format!("{}={:.1}GiB", key_of(&b.gpus, t), *u as f64 / 10.0))
        .collect::<Vec<_>>()
        .join(" ")
}

/// s of no new line that ends this row's stretch of movement: at least STILL, and for a row the
/// engine reads out less often than that, STALL times its own line interval. Python's
/// `LoadBars._still_for`.
pub(super) fn still_for(t: &Row) -> f64 {
    match t.cadence {
        None | Some(0.0) => STILL,
        Some(c) => STILL.max(STALL * c),
    }
}

/// Record the row's bytes as read at `now`; `before` is what it held until this line. Python's
/// `LoadBars._sample`.
pub(super) fn sample(t: &mut Row, before: i64, now: f64) {
    if t.have == before {
        return;
    }
    let gap = match t.moved {
        Some(moved) => now - moved,
        None => 0.0,
    };
    t.moved = Some(now);
    let drought = t.cadence.is_some() && gap > still_for(t); // the row stood still between reads
    if gap >= MIN_SPAN {
        // a real line interval: the row's cadence is a decaying maximum, so clusters can
        // neither seed nor collapse it
        t.cadence = Some(match t.cadence {
            Some(c) if c != 0.0 => (CADENCE_KEEP * c).max(gap),
            _ => gap,
        });
    }
    if t.phase.is_none() {
        // the row's first bytes: its rate counts from here
        t.phase = Some((now, t.have));
        t.moves.clear();
    } else if drought {
        // moving again after standing still: the stretch is new, but the window keeps its
        // last reads, so no row shows blank
        t.phase = Some((now, t.have));
    }
    t.moves.push_back((now, t.have));
    let win = WINDOW.max(t.cadence.unwrap_or(0.0)); // a slow row's window spans at least its last interval
    while t.moves.len() > 2 && t.moves[1].0 <= now - win {
        t.moves.pop_front();
    }
}

/// The row's MB/s suffix, `""` while it stands still unfinished. Python's `LoadBars._rate`.
pub(super) fn rate_of(t: &Row, now: f64) -> String {
    let have = t.have;
    let moved = match t.moved {
        Some(m) => m,
        None => return String::new(),
    };
    let (since, base): (f64, i64) = if t.plan > 0 && have >= t.plan {
        match t.phase {
            Some(p) => p, // complete: its whole stretch's rate
            None => match moving_rate(t, have, moved) {
                // Python's condition also requires a phase; without one it falls through
                // to the moving branch
                Some(v) if now - moved <= still_for(t) => v,
                _ => return String::new(),
            },
        }
    } else if now - moved <= still_for(t) {
        match moving_rate(t, have, moved) {
            Some(v) => v,
            None => return String::new(),
        }
    } else {
        return String::new();
    };
    let span = moved - since;
    if span < MIN_SPAN || have <= base {
        return String::new();
    }
    format!("  {:.0} MB/s", (have - base) as f64 / 1e6 / span)
}

/// The rate of a row that is still moving: the latest >= WINDOW s, as long as its reads spread
/// over an honest span; else the stretch's mean. Python's `LoadBars._rate`, moving branch.
pub(super) fn moving_rate(t: &Row, have: i64, moved: f64) -> Option<(f64, i64)> {
    // Python reads moves[0]; a row with `moved` set always has one (sample appends every read).
    let first = *t.moves.front()?;
    if moved - first.0 >= MIN_SPAN && first.1 < have {
        Some(first)
    } else if let Some(phase) = t.phase {
        if moved > phase.0 {
            Some(phase)
        } else {
            None
        }
    } else {
        None
    }
}

/// A busy heartbeat's fallback: the mean over the stretch since that beat last read this row out.
/// Never the first beat: there is no earlier read. Python's `LoadBars._beat_rate`.
pub(super) fn beat_rate(have: i64, now: f64, since: f64, base: i64) -> String {
    if now <= since || have <= base {
        return String::new();
    }
    format!("  {:.0} MB/s", (have - base) as f64 / 1e6 / (now - since))
}

/// The bytes placed of the weights row so far. Python's `LoadBars.done`.
pub(super) fn done_of(b: &Bars) -> i64 {
    b.rows.get(WEIGHTS).map(|r| r.have).unwrap_or(0)
}

/// The bar: `=` for the part placed, `>` at its head, spaces after it. Python's
/// `LoadBars._bar`.
pub(super) fn bar(done: i64, total: i64, width: usize) -> String {
    let f = if total > 0 {
        (done as f64 / total as f64).min(1.0)
    } else {
        0.0
    };
    let n = (f * width as f64) as usize; // Python's int() truncates
    let mut s = "=".repeat(n);
    if n < width {
        s.push('>');
    }
    s.push_str(&" ".repeat(width.saturating_sub(n + 1)));
    s
}

/// A built row: (target, text). Python's `_rows` return items.
pub(super) type BuiltRow = (String, String);

/// (target, row) per started row, oldest start first, with bars `bar` wide. `beat` (the previous
/// busy heartbeat's time and per-row bytes) rates a row too young for its own window; a tty redraw
/// passes no beat and keeps the row's own rules alone. Python's `LoadBars._rows`.
pub(super) fn rows_of(b: &Bars, bar_width: usize, beat: Option<(f64, &[(String, i64)])>) -> Vec<BuiltRow> {
    let now = b.clock.monotonic();
    let mut started: Vec<String> = b
        .rows
        .iter()
        .filter(|(_, r)| r.start.is_some())
        .map(|(t, _)| t.clone())
        .collect();
    // Python's stable sort by the start counter.
    started.sort_by_key(|t| b.rows[t].start.unwrap());
    let mut built: Vec<(String, String, i64, i64, String)> = Vec::new();
    for target in &started {
        let (have, plan, rate) = {
            let row = b.rows.get(target).expect("started row");
            let have = row.have;
            let plan = if target == WEIGHTS && b.total != 0 {
                b.total
            } else {
                row.plan
            };
            let mut rate = rate_of(row, now);
            if rate.is_empty() {
                if let Some((beat_t, beat_seen)) = beat {
                    let base = beat_seen
                        .iter()
                        .find(|(k, _)| k == target)
                        .map(|(_, v)| *v)
                        .unwrap_or(have);
                    rate = beat_rate(have, now, beat_t, base);
                }
            }
            (have, plan, rate)
        };
        let label = format!("[server] {}", label_of(b, target, b.tty));
        built.push((target.clone(), label, have, plan, rate));
    }
    let pad = built.iter().map(|(_, label, _, _, _)| label.chars().count()).max().unwrap_or(0);
    built
        .into_iter()
        .map(|(target, label, have, plan, rate)| {
            let label = ljust(&label, pad);
            let text = if plan <= 0 {
                // no total yet: a count, not a bar
                format!("{label}  {:>5.1} GiB{rate}", have as f64 / GIB)
            } else {
                let plan = plan.max(have);
                format!(
                    "{label} [{}] {:>5.1}/{:.1} GiB{rate}",
                    bar(have, plan, bar_width),
                    have as f64 / GIB,
                    plan as f64 / GIB
                )
            };
            (target, text)
        })
        .collect()
}

/// The rows within the terminal width: shorter bars first, then without the rate, then cut. A
/// wrapped row would take two lines and the erase, which counts rows, would leave its first half
/// behind. Python's `LoadBars._fitted`.
pub(super) fn fitted(b: &mut Bars) -> Vec<String> {
    let rows: Vec<String> = rows_of(b, WIDTH, None).into_iter().map(|(_, text)| text).collect();
    let width = match b.out.columns() {
        Some(c) => c.saturating_sub(1),
        None => 0,
    };
    if width == 0 || rows.iter().all(|r| r.chars().count() <= width) {
        // no size known, or it fits
        return rows;
    }
    let longest = rows.iter().map(|r| r.chars().count()).max().unwrap_or(0);
    let bar_width = WIDTH.saturating_sub(longest.saturating_sub(width)).max(8);
    let rows: Vec<String> = rows_of(b, bar_width, None).into_iter().map(|(_, text)| text).collect();
    rows.into_iter()
        .map(|r| {
            if r.chars().count() <= width {
                r
            } else {
                // Python's re.sub(r"  \d+ MB/s$", "", r)[:width]
                let stripped = RATE_SUFFIX.replace_all(&r, "").into_owned();
                stripped.chars().take(width).collect()
            }
        })
        .collect()
}

/// The rate suffix a too-long row loses. Python's `_fitted`'s `r"  \d+ MB/s$"`.
pub(super) static RATE_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"  \d+ MB/s$").unwrap());

pub(super) fn erase(b: &mut Bars) {
    if b.drawn > 0 {
        b.out.write(&"\x1b[1A\x1b[2K".repeat(b.drawn));
        b.drawn = 0;
    }
}

pub(super) fn draw(b: &mut Bars) {
    if b.tty {
        let rows = fitted(b);
        for r in &rows {
            b.out.write(&format!("\x1b[2K{r}\n"));
        }
        b.drawn = rows.len();
        b.shown = rows;
    }
    b.out.flush();
}

/// A line printed above the bars, with the lock held. Python's `say` body.
pub(super) fn say_locked(b: &mut Bars, text: &str) {
    erase(b);
    b.out.write(&format!("{text}\n"));
    draw(b);
}

/// The load so far. Python's `LoadBars.progress`.
pub(super) fn progress_of(b: &Bars) -> (Option<i64>, f64) {
    let done = done_of(b);
    let want = if b.total != 0 {
        b.total
    } else {
        b.rows.get(WEIGHTS).map(|r| r.plan).unwrap_or(0)
    };
    let pct = if want > 0 {
        // Python's int(100 * done / want) truncates; the values are positive
        Some(((100 * done) / want).min(99))
    } else {
        None
    };
    // Python's round(x, 1): the .1f formatting rounds the same way (half to even)
    let gib = format!("{:.1}", done as f64 / GIB).parse::<f64>().unwrap_or(0.0);
    (pct, gib)
}

/// One line per device: all the session state backed there. Python's `LoadBars.kv_lines`.
pub(super) fn kv_lines_of(b: &Bars) -> Vec<String> {
    // Python's dict.fromkeys over the kv targets, then the floor keys, then the room keys:
    // first-seen order, no duplicates.
    let mut targets: Vec<String> = Vec::new();
    for (t, _, _, _) in &b.kv {
        if !targets.contains(t) {
            targets.push(t.clone());
        }
    }
    for t in b.kv_floor.keys() {
        if !targets.contains(t) {
            targets.push(t.clone());
        }
    }
    for t in b.kv_room.keys() {
        if !targets.contains(t) {
            targets.push(t.clone());
        }
    }
    let mut out = Vec::new();
    for target in targets {
        let mine: Vec<&(String, i64, i64, String)> =
            b.kv.iter().filter(|x| x.0 == target).collect();
        let total: i64 = mine.iter().map(|x| x.1).sum();
        let solo: Vec<i64> = mine.iter().filter(|x| x.3.is_empty()).map(|x| x.2).collect();
        let slots: Vec<i64> = mine.iter().filter(|x| x.3 == "slot").map(|x| x.2).collect();
        let draft: i64 = mine.iter().filter(|x| x.3 == "draft").map(|x| x.1).sum();
        let name = key_of(&b.gpus, &target);
        let held = b.kv_floor.get(&target).copied();
        let room = b.kv_room.get(&target).copied();
        if room.is_some() || held.is_some() {
            let (more, tokens) = room.unwrap_or((0, 0));
            let mut tags: Vec<String> = Vec::new();
            let head;
            if let Some(held) = held {
                let ceiling = (total + more).max(held);
                head = format!(
                    "held {:.1}/{:.1}GiB {name}",
                    held as f64 / GIB,
                    ceiling as f64 / GIB
                );
                if format!("{:.1}", ceiling as f64 / GIB) != format!("{:.1}", held as f64 / GIB) {
                    tags.push("elastic".to_string());
                }
            } else {
                head = format!(
                    "{:.1}/{:.1}GiB {name}",
                    total as f64 / GIB,
                    (total + more) as f64 / GIB
                );
                tags.push("elastic".to_string());
            }
            if !slots.is_empty() {
                let solo_tag = match solo.first() {
                    Some(s) => format!("solo={s} "),
                    None => String::new(),
                };
                tags.push(format!("{solo_tag}slots={}", slots.len()));
            }
            if room.is_some() {
                tags.push(format!("ceiling={tokens}"));
            }
            let joined = if tags.is_empty() {
                String::new()
            } else {
                format!(" {}", tags.join(" "))
            };
            out.push(tagged("kv", &format!("{head}{joined}")));
            continue;
        }
        let head = format!("{:.1}GiB {name}", total as f64 / GIB);
        if slots.is_empty() && draft == 0 {
            let toks: String = solo.iter().map(|t| format!(" tokens={t}")).collect();
            out.push(tagged("kv", &format!("{head}{toks}")));
            continue;
        }
        let mut parts: Vec<String> = solo.iter().map(|t| format!("solo={t}")).collect();
        // slots of one size read as `slots=2x262144`: Python's dict.fromkeys over the slot sizes
        let mut seen_sizes: Vec<i64> = Vec::new();
        for &s in &slots {
            if !seen_sizes.contains(&s) {
                seen_sizes.push(s);
            }
        }
        for s in seen_sizes {
            parts.push(format!("slots={}x{s}", slots.iter().filter(|&&x| x == s).count()));
        }
        if draft != 0 {
            parts.push(format!("draft={:.1}GiB", draft as f64 / GIB));
        }
        out.push(tagged("kv", &format!("{head} {}", parts.join(" "))));
    }
    out
}

