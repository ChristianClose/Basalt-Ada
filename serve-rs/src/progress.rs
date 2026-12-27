//! The engine's `basalt load:` lines, the load's progress bar, and the level parsers the start
//! narrator reads.
//!
//! Mirrors `serve/engine/progress.py`: the `load_*` parsers that turn the engine's `basalt load: ...`
//! log lines into the plan and the progress counts, the `engine_*` parsers that pull a warning /
//! error / RAM-floor message out of an engine log line (they lean on `loglevel`'s `engine_line`),
//! and `LoadBars` — the load's progress bar: one row, "loading model weights", over every byte the
//! engine placed against the one total it announced, labelled on a terminal with where the engine
//! places now and that part's own bytes so far.
//!
//! `narrate_start` (the log-file narrator over a thread) and `server_line` (the `_active`
//! global) are ported; the engine start-up (p4-engine-run) wires `narrate_start` in.
#![allow(dead_code)] // TODO(p4-engine-run): the engine start-up (p4-engine-run) wires narrate_start in.

use std::cmp::Ordering;
use std::fs::File;
use std::io::{IsTerminal, Read, Seek, SeekFrom, Write};
use std::os::raw::c_int;
use std::os::raw::c_ulong;
use std::path::Path;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::Duration;
use std::time::Instant;

use indexmap::IndexMap;
use regex::Regex;

use crate::console::tagged;
use crate::loglevel::{engine_line, unstamp, ERR, WARN};

/// Every model byte placed: the one bar's part name. Python's `LoadBars.WEIGHTS`.
pub const WEIGHTS: &str = "weights";

/// A part of the start's total, as the engine names it: a destination (`cuda0`, `ram`) or words
/// (`n-gram table`). Python's `_PART`.
const PART: &str = r"[A-Za-z][A-Za-z0-9_-]*(?: [A-Za-z][A-Za-z0-9_-]*)*";

/// The `basalt load: stages <target>, ...` line. Python's `_STAGES`.
static STAGES: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: stages ({PART}(?:, {PART})*)$")).unwrap());

/// The `basalt load: share <target> <done> <total>` line. Python's `_SHARE`.
static SHARE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: share ({PART}) (\d+) (\d+)$")).unwrap());

/// The `basalt load: into <target>` line. Python's `_INTO`.
static INTO: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(&format!(r"^basalt load: into ({PART})$")).unwrap());

/// A line's whitespace runs collapsed to single spaces. Python's `" ".join(line.split())`.
fn normalize(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// True when `s` is non-empty and all ASCII digits (Python's `str.isdigit` for these fields).
fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// `(target, done, total)` from an engine `basalt load: weights <done> <total>` line, else None.
/// Python's `load_progress`.
pub fn load_progress(line: &str) -> Option<(&str, i64, i64)> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() != 5 || parts[0] != "basalt" || parts[1] != "load:" || parts[2] != WEIGHTS {
        return None;
    }
    Some((parts[2], parts[3].parse().ok()?, parts[4].parse().ok()?))
}

/// `(target, bytes, tokens, kind)` from an engine `basalt load: kv [slot|draft ]<target> <bytes>
/// <tokens>` line (kind `""` for the solo session), else None. Python's `load_kv`.
pub fn load_kv(line: &str) -> Option<(&str, i64, i64, &str)> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 3 || parts[0] != "basalt" || parts[1] != "load:" || parts[2] != "kv" {
        return None;
    }
    let mut rest: Vec<&str> = parts[3..].to_vec();
    let kind = if !rest.is_empty() && (rest[0] == "slot" || rest[0] == "draft") {
        rest.remove(0)
    } else {
        ""
    };
    if rest.len() == 3 && is_digits(rest[1]) && is_digits(rest[2]) {
        Some((rest[0], rest[1].parse().ok()?, rest[2].parse().ok()?, kind))
    } else {
        None
    }
}

/// Whether an engine line is `basalt load: planning`: the start is deciding where everything goes.
/// Python's `load_planning`.
pub fn load_planning(line: &str) -> bool {
    line.split_whitespace().eq(["basalt", "load:", "planning"])
}

/// The targets of an engine `basalt load: stages <target>, ...` line, in order, else None. Python's
/// `load_stages`.
pub fn load_stages(line: &str) -> Option<Vec<String>> {
    let normalized = normalize(line);
    let caps = STAGES.captures(&normalized)?;
    Some(caps[1].split(", ").map(|s| s.to_string()).collect())
}

/// `(target, done, total)` from an engine `basalt load: share <target> <done> <total>` line, else
/// None. Python's `load_share`.
pub fn load_share(line: &str) -> Option<(String, i64, i64)> {
    let normalized = normalize(line);
    let caps = SHARE.captures(&normalized)?;
    Some((caps[1].to_string(), caps[2].parse().ok()?, caps[3].parse().ok()?))
}

/// Where the engine places now from a `basalt load: into <target>` line (one of the stages), else
/// None. Python's `load_into`.
pub fn load_into(line: &str) -> Option<String> {
    let normalized = normalize(line);
    let caps = INTO.captures(&normalized)?;
    Some(caps[1].to_string())
}

/// The bytes of the whole start from an engine `basalt load: total <bytes>` line, else None. Python's
/// `load_total`.
pub fn load_total(line: &str) -> Option<i64> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() == 4
        && parts[0] == "basalt"
        && parts[1] == "load:"
        && parts[2] == "total"
        && is_digits(parts[3])
    {
        parts[3].parse().ok()
    } else {
        None
    }
}

/// The text of an engine warning line, else None. Python's `engine_warning`.
pub fn engine_warning(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.level == WARN {
        let t = e.text.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

/// The text after `RAM floor ` of an engine `basalt generate: RAM floor ...` line, else None. Python's
/// `engine_ram_floor`.
pub fn engine_ram_floor(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.tag == "basalt generate" {
        if let Some(rest) = e.text.strip_prefix("RAM floor ") {
            let t = rest.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

/// The text of an engine error line, else None. Python's `engine_error`.
pub fn engine_error(line: &str) -> Option<String> {
    let e = engine_line(line)?;
    if e.level == ERR {
        let t = e.text.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    None
}

/// The draft-head failure the start hint speaks of. Python's `DRAFT_HEAD_FAIL`.
const DRAFT_HEAD_FAIL: &str = "the draft head does not fit";
/// The advice the start hint gives when the engine said nothing itself. Python's `DRAFT_HEAD_HINT`.
const DRAFT_HEAD_HINT: &str = "free VRAM, or run without the drafter (--spec 0)";

/// The bytes of `log` from `offset` to the end, lossily decoded; None when it cannot be read. Python's
/// `open(log, "rb"); f.seek(offset); f.read()`.
fn read_from(log: &str, offset: i64) -> Option<String> {
    let mut f = File::open(log).ok()?;
    if f.seek(SeekFrom::Start(offset.max(0) as u64)).is_err() {
        return None;
    }
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

/// Advice when the start failed because the MTP draft head did not fit the free VRAM; `""` for other
/// failures. Python's `start_failure_hint`.
pub fn start_failure_hint(log: Option<&str>, offset: i64) -> String {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return String::new(),
    };
    let text = match read_from(log, offset) {
        Some(t) => t,
        None => return String::new(),
    };
    if !text.contains(DRAFT_HEAD_FAIL) {
        return String::new();
    }
    let said: Vec<String> = text
        .lines()
        .filter_map(|x| {
            let e = engine_line(x.trim())?;
            if e.tag == "basalt mtp" && (e.text.contains("draft head over") || e.text.contains("hint:")) {
                Some(e.text)
            } else {
                None
            }
        })
        .collect();
    let joined = if said.is_empty() {
        format!("Hint: {DRAFT_HEAD_HINT}")
    } else {
        said.join(" ")
    };
    format!(". mtp: {DRAFT_HEAD_FAIL}. {joined}")
}

/// The last meaningful log line of this start, without its prefix; `""` when none. Python's
/// `start_last_line`.
pub fn start_last_line(log: Option<&str>, offset: i64) -> String {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return String::new(),
    };
    let mut f = match File::open(log) {
        Ok(f) => f,
        Err(_) => return String::new(),
    };
    let size = match f.seek(SeekFrom::End(0)) {
        Ok(s) => s as i64,
        Err(_) => return String::new(),
    };
    let start = offset.max(size.saturating_sub(64 * 1024)); // skip earlier starts' lines
    if f.seek(SeekFrom::Start(start.max(0) as u64)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    if f.read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&buf).into_owned();
    let mut lines: Vec<&str> = text.lines().collect();
    if start > offset && !lines.is_empty() {
        lines.remove(0); // not a line cut in half
    }
    for line in lines.iter().rev() {
        let x = unstamp(line.trim()).to_string();
        if x.is_empty() {
            continue;
        }
        match engine_line(&x) {
            None => return x,
            Some(e) if e.level != WARN => return e.text,
            _ => {} // a warning line is not the meaningful last line
        }
    }
    String::new()
}

/// The engine's error lines this start wrote to its log. Python's `start_errors`.
pub fn start_errors(log: Option<&str>, offset: i64) -> Vec<String> {
    let log = match log {
        Some(l) if !l.is_empty() => l,
        _ => return vec![],
    };
    let text = match read_from(log, offset) {
        Some(t) => t,
        None => return vec![],
    };
    text.lines().filter_map(|x| engine_error(unstamp(x.trim()))).collect()
}

// ---------------------------------------------------------------------------
// LoadBars: the load's progress bar (Python's `LoadBars`).
// ---------------------------------------------------------------------------

/// The bar's width. Python's `LoadBars.WIDTH`.
pub const WIDTH: usize = 24;
/// The weights' row label. Python's `LoadBars.LABEL`.
const LABEL: &str = "loading model weights";
/// s without new bytes: the stretch of movement ended. Python's `LoadBars.STILL`.
const STILL: f64 = 1.0;
/// s floor of the window a moving row's rate covers. Python's `LoadBars.WINDOW`.
const WINDOW: f64 = 1.0;
/// s: a shorter span gives no rate. Python's `LoadBars.MIN_SPAN`.
const MIN_SPAN: f64 = 0.5;
/// x the row's line interval: past it the row stood still. Python's `LoadBars.STALL`.
const STALL: f64 = 2.0;
/// Decay of the row's line interval: a maximum that forgets, so clustered lines never collapse the
/// row's spacing. Python's `LoadBars.CADENCE_KEEP`.
const CADENCE_KEEP: f64 = 0.9;
/// The bytes of a GiB.
const GIB: f64 = (1i64 << 30) as f64;

/// Python's `round()`: half to even. Rust's `f64::round` is half away from zero.
fn py_round(x: f64) -> f64 {
    let f = x.floor();
    let diff = x - f;
    if diff > 0.5 {
        f + 1.0
    } else if diff < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// Python's `str.ljust`: the string padded to `width` characters.
fn ljust(s: &str, width: usize) -> String {
    let mut out = s.to_string();
    for _ in s.chars().count()..width {
        out.push(' ');
    }
    out
}

/// Python's `str.rjust`: the string padded to `width` characters.
fn rjust(s: &str, width: usize) -> String {
    let mut out = String::new();
    for _ in s.chars().count()..width {
        out.push(' ');
    }
    out.push_str(s);
    out
}

/// `done / total` in GiB to a tenth, the way `_part` prints it. Python's `LoadBars._part`.
fn part(done: i64, total: i64) -> String {
    format!("{:.1}/{:.1}", done as f64 / GIB, total as f64 / GIB)
}

/// The stream the bars draw on: Python's `out` (a file-like with isatty/write/flush). Python's
/// `os.get_terminal_size(out.fileno())` becomes [`Out::columns`]; None mirrors its failure
/// (AttributeError/OSError/ValueError), which Python reads as width 0.
pub trait Out: Send {
    /// Python's `out.isatty()`.
    fn isatty(&self) -> bool {
        false
    }
    /// Python's `out.write(text)` (the caller appends the newline).
    fn write(&mut self, text: &str);
    /// Python's `out.flush()`.
    fn flush(&mut self) {}
    /// The terminal width in columns, where Python's `os.get_terminal_size` would answer.
    fn columns(&self) -> Option<usize> {
        None
    }
}

/// The clock behind the bars: Python's `time` module. The narrator's drought test replaces it
/// wholesale (`mock.patch.object(progress, "time", clock)`), so the times are a seam, not a fact.
pub trait Clock: Send + Sync {
    /// Python's `time.time()`: the seconds of the wall clock.
    fn now(&self) -> f64;
    /// Python's `time.monotonic()`. Only differences of it are read, so its epoch may differ.
    fn monotonic(&self) -> f64;
}

/// The real clock.
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0)
    }
    fn monotonic(&self) -> f64 {
        BOOT.elapsed().as_secs_f64()
    }
}

/// The epoch of [`SystemClock::monotonic`]: when the process first read it. Python's
/// `time.monotonic()` counts from boot; only differences are read, so the offset is immaterial.
static BOOT: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);

/// One destination's share of the engine's plan. Python's `shares` dict entries.
#[derive(Clone, Copy, Default)]
struct Share {
    done: i64,
    total: i64,
    reported: bool,
}

/// One row's state. Python's `rows` dict entries: moves: (time, bytes) read while moving, the
/// window the rate covers; phase: where the row's current stretch of movement began; moved: when
/// its bytes last changed; cadence: the row's line interval (a maximum that forgets: clustered
/// reads never collapse it), so its own read-out spacing decides when it stopped.
#[derive(Clone, Default)]
struct Row {
    have: i64,
    plan: i64,
    start: Option<u64>,
    moves: Vec<(f64, i64)>,
    phase: Option<(f64, i64)>,
    moved: Option<f64>,
    cadence: Option<f64>,
}

/// The bars' state, guarded by one lock: the narrator and a thread printing a server line share
/// the screen (Python's `threading.RLock`).
struct Bars {
    out: Box<dyn Out>,
    /// CUDA ordinal -> nvidia-smi number.
    gpus: Vec<i64>,
    tty: bool,
    /// Announced total bytes (0: none).
    total: i64,
    /// Where the engine places now: `cuda<N>`, `ram` or none.
    into: String,
    /// The longest stage: the label's width.
    into_pad: usize,
    /// Destination -> share: the plan's split, in announcement order.
    shares: IndexMap<String, Share>,
    /// Target -> row, in first-read order.
    rows: IndexMap<String, Row>,
    /// Bytes each row showed at the previous busy heartbeat.
    beat_seen: Vec<(String, i64)>,
    /// When the previous busy heartbeat fired.
    beat_t: Option<f64>,
    /// Rows begun.
    started: u64,
    t0: Option<f64>,
    /// Lines of bars on screen.
    drawn: usize,
    /// The rows on screen.
    shown: Vec<String>,
    /// (target, bytes, tokens, kind): backed, not loaded.
    kv: Vec<(String, i64, i64, String)>,
    /// Target: (more bytes, tokens), where the state grows.
    kv_room: IndexMap<String, (i64, i64)>,
    /// Target: bytes a KV floor holds there from the start.
    kv_floor: IndexMap<String, i64>,
    clock: Arc<dyn Clock>,
}

/// The load's progress bar. Python's `LoadBars`.
pub struct LoadBars {
    inner: Mutex<Bars>,
}

impl LoadBars {
    /// Python's `LoadBars(out, gpus)`: `out` defaults to the process stdout there; the caller
    /// names the stream here.
    pub fn new(out: Box<dyn Out>, gpus: Vec<i64>) -> Self {
        Self::with_clock(out, gpus, Arc::new(SystemClock))
    }

    /// The bars on an injected clock (the narrator's drought test replaces Python's `time`).
    pub fn with_clock(out: Box<dyn Out>, gpus: Vec<i64>, clock: Arc<dyn Clock>) -> Self {
        let tty = out.isatty();
        Self {
            inner: Mutex::new(Bars {
                out,
                gpus,
                tty,
                total: 0,
                into: String::new(),
                into_pad: 0,
                shares: IndexMap::new(),
                rows: IndexMap::new(),
                beat_seen: Vec::new(),
                beat_t: None,
                started: 0,
                t0: None,
                drawn: 0,
                shown: Vec::new(),
                kv: Vec::new(),
                kv_room: IndexMap::new(),
                kv_floor: IndexMap::new(),
                clock,
            }),
        }
    }

    fn bars(&self) -> MutexGuard<'_, Bars> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A part's name in a console line: `cuda<N>` as nvidia-smi numbers it, any other as the
    /// engine names it. Python's `key`.
    ///
    /// Deviation: Python's `str.isdigit` admits non-ASCII digits (`cuda١`), of which `int()` then
    /// fails on some; the ASCII check keeps the name where Python would raise.
    pub fn key(&self, target: &str) -> String {
        key_of(&self.bars().gpus, target)
    }

    /// A row's name: the weights' row says where the engine places now and that destination's own
    /// part so far (`staged`, on a terminal), as v0.4.1's stages read. Python's `label`.
    pub fn label(&self, target: &str, staged: bool) -> String {
        let b = self.bars();
        label_of(&b, target, staged)
    }

    /// `done` of `total` bytes of the engine's plan land in `target` (`basalt load: share`): the
    /// label's part on a terminal; off one, a line once its last byte lands. Python's `set_share`.
    pub fn set_share(&self, target: &str, done: i64, total: i64) {
        let mut b = self.bars();
        if b.t0.is_none() {
            b.t0 = Some(b.clock.now());
        }
        let reported_now;
        {
            let sh = b
                .shares
                .entry(target.to_string())
                .or_insert_with(|| Share { done: 0, total, reported: false });
            sh.total = total;
            sh.done = done.min(total);
            reported_now = total > 0 && sh.done >= total && !sh.reported;
            if reported_now {
                sh.reported = true;
            }
        }
        b.into_pad = b.into_pad.max(key_of(&b.gpus, target).chars().count());
        if reported_now {
            if !b.tty {
                let elapsed = b.t0.map(|t0| b.clock.now() - t0).unwrap_or(0.0);
                let text = tagged(
                    "placed",
                    &format!(
                        "{} {:.1}GiB {:.1}s",
                        key_of(&b.gpus, target),
                        total as f64 / GIB,
                        elapsed
                    ),
                );
                say_locked(&mut b, &text);
            }
        }
        if b.tty && b.drawn > 0 && target == b.into {
            erase(&mut b);
            draw(&mut b);
        }
    }

    /// The plan's split of `done` bytes by destination: `cuda0=12.5GiB ram=64.3GiB`, each part
    /// rounded to a tenth so the parts add up to the total as printed; `""` when the engine
    /// announced none. Python's `split`.
    pub fn split(&self, done: i64) -> String {
        let b = self.bars();
        split_of(&b, done)
    }

    /// Where the engine will place, in order (`basalt load: stages <target>...`): the label is as
    /// wide as the longest. Python's `set_stages`.
    pub fn set_stages(&self, targets: &[String]) {
        let mut b = self.bars();
        let mut pad = b.into_pad;
        for t in targets {
            pad = pad.max(key_of(&b.gpus, t).chars().count());
        }
        b.into_pad = pad;
    }

    /// The engine places into `target` from now on (`basalt load: into <target>`): the weights'
    /// row takes it as its label on a terminal. Off one nothing prints: the destination's own line
    /// comes when its last byte lands. Python's `set_into`.
    pub fn set_into(&self, target: &str) {
        let mut b = self.bars();
        b.into = target.to_string();
        b.into_pad = b.into_pad.max(key_of(&b.gpus, target).chars().count());
        if b.tty && b.drawn > 0 {
            erase(&mut b);
            draw(&mut b);
        }
    }

    /// The bytes the whole start places. Python's `set_total`.
    pub fn set_total(&self, total: i64) {
        self.bars().total = total;
    }

    /// `done` of `total` bytes of `target` (the weights: every byte of the start). Python's
    /// `update`.
    pub fn update(&self, target: &str, done: i64, total: i64) {
        let mut b = self.bars();
        let bars: &mut Bars = &mut b;
        if bars.t0.is_none() {
            bars.t0 = Some(bars.clock.now());
        }
        {
            let row = bars.rows.entry(target.to_string()).or_default();
            let before = row.have;
            if row.start.is_none() {
                row.start = Some(bars.started);
                bars.started += 1;
            }
            row.have = if total != 0 { done.min(total) } else { done };
            row.plan = total;
            if target == WEIGHTS {
                bars.total = total; // the engine's latest announcement
            }
            let now = bars.clock.monotonic();
            sample(row, before, now);
        }
        erase(bars);
        draw(bars);
    }

    /// The engine is up: replace the bars with the result line. Python's `finish`.
    pub fn finish(&self) {
        let mut b = self.bars();
        erase(&mut b);
        let done = done_of(&b);
        let want = if b.total != 0 {
            b.total
        } else {
            b.rows.get(WEIGHTS).map(|r| r.plan).unwrap_or(0)
        };
        if done > 0 && done >= want {
            // a failed start is reported elsewhere
            let split = split_of(&b, done);
            let elapsed = b.t0.map(|t0| b.clock.now() - t0).unwrap_or(0.0);
            let text = tagged(
                "loaded",
                &format!(
                    "{:.1}GiB {:.1}s{}",
                    done as f64 / GIB,
                    elapsed,
                    if split.is_empty() {
                        String::new()
                    } else {
                        format!("  {split}")
                    }
                ),
            );
            b.out.write(&format!("{text}\n"));
        }
        for line in kv_lines_of(&b) {
            b.out.write(&format!("{line}\n"));
        }
        b.kv.clear();
        b.kv_room.clear();
        b.kv_floor.clear();
        b.rows.clear();
        b.shares.clear();
        b.out.flush();
    }

    /// A line printed above the bars. Python's `say`.
    pub fn say(&self, text: &str) {
        let mut b = self.bars();
        say_locked(&mut b, text);
    }

    /// The load so far: `(percent, GiB placed)`, of the one total the engine announced; percent is
    /// None when no total is known. Python's `progress`.
    pub fn progress(&self) -> (Option<i64>, f64) {
        let b = self.bars();
        progress_of(&b)
    }

    /// The rows on screen, as text. Python's `lines`.
    pub fn lines(&self) -> Vec<String> {
        let b = self.bars();
        rows_of(&b, WIDTH, None).into_iter().map(|(_, text)| text).collect()
    }

    /// Rows for the heartbeat off a terminal: only the rows whose bytes moved since the previous
    /// call; the first call shows every row. A moved row is never read out blank: one too young
    /// for its own window carries the mean over the beat that prints it (see `beat_rate`). Python's
    /// `moved_lines`.
    pub fn moved_lines(&self) -> Vec<String> {
        let mut b = self.bars();
        let previous = std::mem::take(&mut b.beat_seen);
        let beat_t = b.beat_t;
        b.beat_t = Some(b.clock.monotonic());
        let beat = beat_t.map(|t| (t, previous.clone()));
        let rows = rows_of(&b, WIDTH, beat.as_ref().map(|(t, seen)| (*t, seen.as_slice())));
        let have: Vec<(String, i64)> = b
            .rows
            .iter()
            .map(|(t, r)| (t.clone(), r.have))
            .collect();
        let out: Vec<String> = rows
            .iter()
            .filter(|(target, _)| {
                let was = previous.iter().find(|(x, _)| x == target).map(|(_, v)| *v);
                let is = have.iter().find(|(x, _)| x == target).map(|(_, v)| *v);
                was != is
            })
            .map(|(_, text)| text.clone())
            .collect();
        b.beat_seen = have;
        out
    }

    /// Redraw the bars when time alone changed them (a rate that ended). Python's `refresh`.
    pub fn refresh(&self) {
        let mut b = self.bars();
        if b.tty && b.drawn > 0 {
            let fitted = fitted(&mut b);
            if fitted != b.shown {
                erase(&mut b);
                draw(&mut b);
            }
        }
    }

    /// Python's `set_kv`.
    pub fn set_kv(&self, target: &str, nbytes: i64, tokens: i64, kind: &str) {
        self.bars()
            .kv
            .push((target.to_string(), nbytes, tokens, kind.to_string()));
    }

    /// The engine's word at READY for a state that grows: the VRAM it can still take on the
    /// device, and the tokens its sessions hold together then. Python's `set_kv_room`.
    pub fn set_kv_room(&self, target: &str, nbytes: i64, tokens: i64) {
        self.bars().kv_room.insert(target.to_string(), (nbytes, tokens));
    }

    /// The engine's word at READY for a KV floor (`--kv-pool`): the bytes the floor holds on the
    /// device from the start. Python's `set_kv_floor`.
    pub fn set_kv_floor(&self, target: &str, nbytes: i64) {
        self.bars().kv_floor.insert(target.to_string(), nbytes);
    }

    /// One line per device: all the session state backed there (solo, batch slots, draft K/V).
    /// Python's `kv_lines`.
    pub fn kv_lines(&self) -> Vec<String> {
        let b = self.bars();
        kv_lines_of(&b)
    }

    /// The bytes placed of the weights row so far. Python's `done`.
    pub fn done(&self) -> i64 {
        done_of(&self.bars())
    }

    /// Whether the bars draw on a terminal. Python's `bars.tty`.
    pub fn is_tty(&self) -> bool {
        self.bars().tty
    }
}

/// A part's name in a console line. Python's `LoadBars.key`.
fn key_of(gpus: &[i64], target: &str) -> String {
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
fn label_of(b: &Bars, target: &str, staged: bool) -> String {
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
fn split_of(b: &Bars, done: i64) -> String {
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
fn still_for(t: &Row) -> f64 {
    match t.cadence {
        None | Some(0.0) => STILL,
        Some(c) => STILL.max(STALL * c),
    }
}

/// Record the row's bytes as read at `now`; `before` is what it held until this line. Python's
/// `LoadBars._sample`.
fn sample(t: &mut Row, before: i64, now: f64) {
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
    t.moves.push((now, t.have));
    let win = WINDOW.max(t.cadence.unwrap_or(0.0)); // a slow row's window spans at least its last interval
    while t.moves.len() > 2 && t.moves[1].0 <= now - win {
        t.moves.remove(0);
    }
}

/// The row's MB/s suffix, `""` while it stands still unfinished. Python's `LoadBars._rate`.
fn rate_of(t: &Row, now: f64) -> String {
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
fn moving_rate(t: &Row, have: i64, moved: f64) -> Option<(f64, i64)> {
    // Python reads moves[0]; a row with `moved` set always has one (sample appends every read).
    let first = *t.moves.first()?;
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
fn beat_rate(have: i64, now: f64, since: f64, base: i64) -> String {
    if now <= since || have <= base {
        return String::new();
    }
    format!("  {:.0} MB/s", (have - base) as f64 / 1e6 / (now - since))
}

/// The bytes placed of the weights row so far. Python's `LoadBars.done`.
fn done_of(b: &Bars) -> i64 {
    b.rows.get(WEIGHTS).map(|r| r.have).unwrap_or(0)
}

/// The bar: `=` for the part placed, `>` at its head, spaces after it. Python's
/// `LoadBars._bar`.
fn bar(done: i64, total: i64, width: usize) -> String {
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
type BuiltRow = (String, String);

/// (target, row) per started row, oldest start first, with bars `bar` wide. `beat` (the previous
/// busy heartbeat's time and per-row bytes) rates a row too young for its own window; a tty redraw
/// passes no beat and keeps the row's own rules alone. Python's `LoadBars._rows`.
fn rows_of(b: &Bars, bar_width: usize, beat: Option<(f64, &[(String, i64)])>) -> Vec<BuiltRow> {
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
fn fitted(b: &mut Bars) -> Vec<String> {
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
static RATE_SUFFIX: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"  \d+ MB/s$").unwrap());

fn erase(b: &mut Bars) {
    if b.drawn > 0 {
        b.out.write(&"\x1b[1A\x1b[2K".repeat(b.drawn));
        b.drawn = 0;
    }
}

fn draw(b: &mut Bars) {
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
fn say_locked(b: &mut Bars, text: &str) {
    erase(b);
    b.out.write(&format!("{text}\n"));
    draw(b);
}

/// The load so far. Python's `LoadBars.progress`.
fn progress_of(b: &Bars) -> (Option<i64>, f64) {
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
fn kv_lines_of(b: &Bars) -> Vec<String> {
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

// ---------------------------------------------------------------------------
// The narrator: server_line and narrate_start (Python's `_active`, `server_line`,
// `narrate_start`).
// ---------------------------------------------------------------------------

/// The bars on screen during a start. Python's `_active`.
static ACTIVE: Mutex<Option<Arc<LoadBars>>> = Mutex::new(None);

/// Print a `[server]` line; while load bars are on screen it goes above them, so they are
/// redrawn in place. Python's `server_line`.
pub fn server_line(text: &str) {
    match active() {
        Some(bars) => bars.say(text),
        None => {
            println!("{text}");
            let _ = std::io::stdout().flush();
        }
    }
}

/// The bars on screen, if any. Python's `_active`.
fn active() -> Option<Arc<LoadBars>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The bars on screen during a start. Python's `progress._active =`.
pub fn set_active(bars: Option<Arc<LoadBars>>) {
    *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()) = bars;
}

/// The start's done signal: Python's `threading.Event` the narrator waits on. The seam the
/// drought test's fake replaces (there `done.wait` advances its own clock).
pub trait DoneEvent: Send + Sync {
    /// Python's `done.wait(timeout)`: True once the start is done, waiting at most `timeout`.
    fn wait(&self, timeout: Duration) -> bool;
}

/// A [`DoneEvent`] over a flag and a condvar: Python's `threading.Event` itself.
pub struct ThreadEvent {
    flag: Mutex<bool>,
    cv: Condvar,
}

impl ThreadEvent {
    pub fn new() -> Arc<Self> {
        Arc::new(ThreadEvent {
            flag: Mutex::new(false),
            cv: Condvar::new(),
        })
    }

    /// The start is done. Python's `done.set()`.
    pub fn set(&self) {
        {
            let mut guard = self.flag.lock().unwrap_or_else(|e| e.into_inner());
            *guard = true;
        }
        self.cv.notify_all();
    }
}

impl DoneEvent for ThreadEvent {
    fn wait(&self, timeout: Duration) -> bool {
        let mut guard = self.flag.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while !*guard {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            guard = self
                .cv
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        *guard
    }
}

/// The process stdout: Python's `out=None` default for the bars (`sys.stdout`).
pub struct StdoutOut;

/// The terminal size the `TIOCGWINSZ` ioctl fills.
#[repr(C)]
struct Winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, arg: *mut Winsize) -> c_int;
}

/// `TIOCGWINSZ` of the Linux ioctl: the terminal size of a file descriptor.
const TIOCGWINSZ: c_ulong = 0x5413;

impl Out for StdoutOut {
    fn isatty(&self) -> bool {
        std::io::stdout().is_terminal()
    }
    fn write(&mut self, text: &str) {
        let _ = std::io::stdout().write_all(text.as_bytes());
    }
    fn flush(&mut self) {
        let _ = std::io::stdout().flush();
    }
    fn columns(&self) -> Option<usize> {
        // Python's `os.get_terminal_size(out.fileno())` on stdout; its failure (a pipe, a file)
        // reads as width 0 there, as None here.
        let mut ws = Winsize {
            ws_row: 0,
            ws_col: 0,
            ws_xpixel: 0,
            ws_ypixel: 0,
        };
        // SAFETY: the kernel fills `ws`; fd 1 is the process stdout.
        let rc = unsafe { ioctl(1, TIOCGWINSZ, &mut ws) };
        if rc == 0 && ws.ws_col > 0 {
            Some(ws.ws_col as usize)
        } else {
            None
        }
    }
}

/// s the narrator waits on the done signal between log reads. Python's `done.wait(0.05)`.
const POLL_S: f64 = 0.05;
/// s: the idle "starting" heartbeat and the busy row prints, by default. Python's `narrate_start`'s
/// `heartbeat=20.0`.
const HEARTBEAT_S: f64 = 20.0;

/// Show load progress and warnings from the engine log, with a heartbeat while idle: Python's
/// `narrate_start`. Its keyword arguments are the builder's methods; [`Narrator::run`] is the
/// thread body.
pub struct Narrator {
    log_path: PathBuf,
    offset: i64,
    heartbeat: f64,
    out: Option<Box<dyn Out>>,
    gpus: Vec<i64>,
    on_progress: Option<Arc<dyn Fn((Option<i64>, f64)) + Send + Sync>>,
    kv_rooms: Vec<(String, i64, i64)>,
    kv_floors: Vec<(String, i64)>,
    clock: Option<Arc<dyn Clock>>,
}

impl Narrator {
    /// Python's `narrate_start(log_path, offset, done)`.
    pub fn new(log_path: impl Into<PathBuf>, offset: i64) -> Self {
        Narrator {
            log_path: log_path.into(),
            offset,
            heartbeat: HEARTBEAT_S,
            out: None,
            gpus: Vec::new(),
            on_progress: None,
            kv_rooms: Vec::new(),
            kv_floors: Vec::new(),
            clock: None,
        }
    }

    /// Python's `narrate_start`'s `heartbeat`.
    pub fn heartbeat(mut self, heartbeat: f64) -> Self {
        self.heartbeat = heartbeat;
        self
    }

    /// Python's `narrate_start`'s `out`: the stream the bars draw on.
    pub fn out(mut self, out: Box<dyn Out>) -> Self {
        self.out = Some(out);
        self
    }

    /// Python's `narrate_start`'s `gpus`.
    pub fn gpus(mut self, gpus: Vec<i64>) -> Self {
        self.gpus = gpus;
        self
    }

    /// Python's `narrate_start`'s `on_progress`: gets the load so far (`LoadBars.progress`) after
    /// each batch of log lines.
    pub fn on_progress<F>(mut self, on_progress: F) -> Self
    where
        F: Fn((Option<i64>, f64)) + Send + Sync + 'static,
    {
        self.on_progress = Some(Arc::new(on_progress));
        self
    }

    /// Python's `narrate_start`'s `kv_rooms`: the (target, bytes, tokens) the engine's INFO facts
    /// gave for a session state that grows, applied once `done` is set.
    pub fn kv_rooms(mut self, kv_rooms: Vec<(String, i64, i64)>) -> Self {
        self.kv_rooms = kv_rooms;
        self
    }

    /// Python's `narrate_start`'s `kv_floors`: the (target, bytes) of the KV floors held from the
    /// start, applied once `done` is set.
    pub fn kv_floors(mut self, kv_floors: Vec<(String, i64)>) -> Self {
        self.kv_floors = kv_floors;
        self
    }

    /// The clock behind the bars and the heartbeats (the drought test replaces Python's `time`).
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = Some(clock);
        self
    }

    /// The narrator's loop: show load progress and warnings from the engine log, with a heartbeat
    /// while idle. Python's `narrate_start` body.
    pub fn run(mut self, done: &dyn DoneEvent) {
        let clock: Arc<dyn Clock> = self.clock.unwrap_or_else(|| Arc::new(SystemClock));
        let out = self.out.take().unwrap_or_else(|| Box::new(StdoutOut));
        let bars = Arc::new(LoadBars::with_clock(out, std::mem::take(&mut self.gpus), Arc::clone(&clock)));
        set_active(Some(Arc::clone(&bars)));
        let t0 = clock.now();
        let mut last = t0;
        let mut beat = t0; // last busy heartbeat
        let mut pos = self.offset;
        loop {
            let stop = done.wait(Duration::from_secs_f64(POLL_S)); // often: a row's rate is timed by when its lines are read
            let chunk = read_chunk(&self.log_path, pos);
            let has_lines = chunk.contains(&b'\n');
            if has_lines {
                let cut = chunk
                    .iter()
                    .rposition(|&b| b == b'\n')
                    .map_or(0, |p| p + 1);
                pos += cut as i64;
                let text = String::from_utf8_lossy(&chunk[..cut]).into_owned();
                for line in text.lines() {
                    let line = unstamp(line);
                    if load_planning(line) {
                        bars.say("[server] planning weight allocation");
                        last = clock.now();
                    } else if let Some(stages) = load_stages(line) {
                        bars.set_stages(&stages);
                    } else if let Some(into) = load_into(line) {
                        bars.set_into(&into);
                    } else if let Some((target, done_b, total_b)) = load_share(line) {
                        bars.set_share(&target, done_b, total_b);
                    } else if let Some(n) = load_total(line) {
                        bars.set_total(n);
                        last = clock.now();
                    } else if let Some((target, nbytes, tokens, kind)) = load_kv(line) {
                        bars.set_kv(target, nbytes, tokens, kind);
                    } else if let Some((target, done_b, total_b)) = load_progress(line) {
                        bars.update(target, done_b, total_b);
                        last = clock.now();
                    } else if let Some(w) = engine_warning(line) {
                        bars.say(&format!("[server] warning: {w}"));
                    } else if let Some(r) = engine_ram_floor(line) {
                        bars.say(&tagged("ram", &format!("floor {r}")));
                    }
                }
            }
            if has_lines {
                if let Some(on_progress) = &self.on_progress {
                    on_progress(bars.progress());
                }
            }
            bars.refresh();
            if stop {
                for (target, nbytes, tokens) in &self.kv_rooms {
                    bars.set_kv_room(target, *nbytes, *tokens);
                }
                for (target, nbytes) in &self.kv_floors {
                    bars.set_kv_floor(target, *nbytes);
                }
                bars.finish();
                let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
                if active
                    .as_ref()
                    .map_or(false, |a| Arc::ptr_eq(a, &bars))
                {
                    *active = None;
                }
                return;
            }
            if !bars.is_tty() && clock.now() - beat >= self.heartbeat {
                // busy heartbeat: print only rows that moved
                beat = clock.now();
                for r in bars.moved_lines() {
                    bars.say(&r); // prints nothing when no bytes moved
                }
            }
            if clock.now() - last > self.heartbeat {
                last = clock.now();
                bars.say(&tagged("starting", &format!("{:.0}s", clock.now() - t0)));
            }
        }
    }
}

/// The log bytes from `pos` on: Python's `with open(log_path, "rb") as f: f.seek(pos); chunk =
/// f.read()`, empty on OSError (the log is not there, or is gone).
fn read_chunk(log_path: &Path, pos: i64) -> Vec<u8> {
    let mut file = match File::open(log_path) {
        Ok(file) => file,
        Err(_) => return Vec::new(),
    };
    if file.seek(SeekFrom::Start(pos.max(0) as u64)).is_err() {
        return Vec::new();
    }
    let mut chunk = Vec::new();
    match file.read_to_end(&mut chunk) {
        Ok(_) => chunk,
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_progress_reads_only_the_weights_line() {
        assert_eq!(load_progress("basalt load: weights 10 100"), Some(("weights", 10, 100)));
        assert_eq!(load_progress("basalt load: ngram 1073741824 3221225472"), None);
        assert_eq!(load_progress("basalt load: total 100"), None);
        assert_eq!(load_progress("basalt load: weights ten 100"), None);
        assert_eq!(load_progress("basalt load: cuda0 10 100"), None);
        assert_eq!(load_progress("basalt generate: loaded 3 GiB"), None);
        assert_eq!(load_progress("basalt load: share cuda0 0 9"), None);
        assert_eq!(load_progress("basalt load: kv cuda0 100 5"), None);
    }

    #[test]
    fn load_total_reads_only_the_total_line() {
        assert_eq!(load_total("basalt load: total 4096"), Some(4096));
        assert_eq!(load_total("basalt load: total many"), None);
        assert_eq!(load_total("basalt load: weights 1 2"), None);
    }

    #[test]
    fn load_kv_reads_solo_slots_and_draft() {
        assert_eq!(
            load_kv("basalt load: kv cuda0 4509715660 262144"),
            Some(("cuda0", 4509715660, 262144, ""))
        );
        assert_eq!(load_kv("basalt load: kv slot cuda1 100 5"), Some(("cuda1", 100, 5, "slot")));
        assert_eq!(load_kv("basalt load: kv draft cuda0 100 5"), Some(("cuda0", 100, 5, "draft")));
        assert_eq!(load_kv("basalt load: kv cuda0 x 1"), None);
        assert_eq!(load_kv("basalt load: kv other cuda0 1 2"), None);
        assert_eq!(load_kv("basalt load: kv slot cuda1 100 5 900"), None);
    }

    #[test]
    fn load_planning_is_the_planning_line() {
        assert!(load_planning("basalt load: planning"));
        assert!(!load_planning("basalt load: total 4096"));
    }

    #[test]
    fn load_stages_reads_the_plan() {
        assert_eq!(
            load_stages("basalt load: stages cuda0, cuda1, cuda2, cuda3, ram").unwrap(),
            vec!["cuda0", "cuda1", "cuda2", "cuda3", "ram"]
        );
        assert_eq!(
            load_stages("basalt load: stages cuda0, n-gram table, ram").unwrap(),
            vec!["cuda0", "n-gram table", "ram"]
        );
        assert_eq!(load_stages("basalt load: stages 5"), None);
    }

    #[test]
    fn load_share_reads_each_part_by_name() {
        assert_eq!(
            load_share("basalt load: share cuda0 0 13421772800"),
            Some(("cuda0".to_string(), 0, 13421772800))
        );
        assert_eq!(load_share("basalt load: share ram 5 9"), Some(("ram".to_string(), 5, 9)));
        assert_eq!(
            load_share("basalt load: share n-gram table 5 9"),
            Some(("n-gram table".to_string(), 5, 9))
        );
        assert_eq!(load_share("basalt load: share 5 9"), None);
        assert_eq!(load_share("basalt load: share cuda0 x 9"), None);
        assert_eq!(load_share("basalt load: share cuda0 9"), None);
    }

    #[test]
    fn load_into_reads_where_the_engine_places() {
        assert_eq!(load_into("basalt load: into cuda0").as_deref(), Some("cuda0"));
        assert_eq!(load_into("basalt load: into ram").as_deref(), Some("ram"));
        assert_eq!(load_into("basalt load: into n-gram table").as_deref(), Some("n-gram table"));
        assert_eq!(load_into("basalt load: into 5"), None);
        assert_eq!(load_into("basalt load: weights 1 2"), None);
        assert_eq!(load_into("basalt load: into"), None);
    }

    #[test]
    fn engine_error_reads_the_error_marker() {
        assert_eq!(engine_error("basalt error: x y").as_deref(), Some("x y"));
        assert_eq!(engine_error("basalt error: "), None);
        assert_eq!(engine_error("basalt warning: x"), None);
        assert_eq!(engine_error("basalt generate: error: the weight arena failed").as_deref(), Some("the weight arena failed"));
        assert_eq!(engine_error("basalt: error: dec_moe_vram: formats 1 / 2").as_deref(), Some("dec_moe_vram: formats 1 / 2"));
        assert_eq!(engine_error("basalt generate: warning: x"), None);
        assert_eq!(engine_error("basalt generate: no error here, nothing failed"), None);
        assert_eq!(engine_error("CUDA error: out of memory"), None);
    }

    #[test]
    fn engine_warning_reads_the_warning_marker() {
        assert_eq!(
            engine_warning("basalt: warning: --route-tail-skip 9 drops low-ranked missed experts").as_deref(),
            Some("--route-tail-skip 9 drops low-ranked missed experts")
        );
        assert_eq!(
            engine_warning("basalt: warning: --route-prior 0.5 changes expert routing").as_deref(),
            Some("--route-prior 0.5 changes expert routing")
        );
        assert_eq!(engine_warning("basalt serve: warning: model 60.0 GiB").as_deref(), Some("model 60.0 GiB"));
        assert_eq!(engine_warning("basalt warning: older form").as_deref(), Some("older form"));
        assert_eq!(
            engine_warning("basalt warning: model 60.0 GiB, free 40.0 GiB").as_deref(),
            Some("model 60.0 GiB, free 40.0 GiB")
        );
        assert_eq!(engine_warning("basalt generate: WARNING: not a marker"), None);
        assert_eq!(engine_warning("basalt serve: warning: "), None);
    }

    #[test]
    fn engine_ram_floor_reads_the_floor_line() {
        let text = "9.3 GiB (2.0 margin + 7.3 cache), 20.0 GiB experts on SSD, RAM copy <= 12.0 of 30.0 GiB";
        assert_eq!(engine_ram_floor(&format!("basalt generate: RAM floor {text}")).as_deref(), Some(text));
        assert_eq!(engine_ram_floor("basalt generate: RAM floor 4.0 GiB").as_deref(), Some("4.0 GiB"));
        assert_eq!(engine_ram_floor("basalt serve: RAM floor 4.0 GiB"), None);
        assert_eq!(engine_ram_floor("basalt generate: RAM floor "), None);
        assert_eq!(engine_ram_floor("basalt generate: session is up"), None);
    }

    fn temp_log(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("basalt_progress_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn start_last_line_reads_the_last_meaningful_line() {
        let p = temp_log("last_line.log");
        let before = "basalt serve: an earlier start's line\n";
        std::fs::write(
            &p,
            format!(
                "{before}basalt serve: line 1\nbasalt generate: cannot open the pack\n\
                 basalt warning: slow disk\n\n"
            ),
        )
        .unwrap();
        let path = p.to_str().unwrap();
        assert_eq!(start_last_line(Some(path), before.len() as i64), "cannot open the pack");
        let size = std::fs::metadata(&p).unwrap().len() as i64;
        assert_eq!(start_last_line(Some(path), size), ""); // nothing from this start
        assert_eq!(start_last_line(None, 0), "");
        assert_eq!(start_last_line(Some("/nonexistent/basalt_progress_missing.log"), 0), "");
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn start_errors_and_last_line_skip_earlier_starts() {
        let p = temp_log("start_errors.log");
        std::fs::write(&p, "basalt generate: error: an earlier start\n").unwrap();
        let off = std::fs::metadata(&p).unwrap().len() as i64;
        {
            use std::io::Write;
            std::fs::OpenOptions::new()
                .append(true)
                .open(&p)
                .unwrap()
                .write_all(
                    b"basalt generate: GPU 0\nbasalt generate: warning: slow\n\
                      basalt generate: error: first\nbasalt serve: error: second\n\
                      basalt serve: no error\n",
                )
                .unwrap();
        }
        let path = p.to_str().unwrap();
        assert_eq!(
            start_errors(Some(path), off),
            vec!["first".to_string(), "second".to_string()]
        );
        assert_eq!(start_last_line(Some(path), off), "no error");
        assert!(start_errors(None, 0).is_empty());
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn start_failure_hint_reads_the_mtp_lines() {
        let p = temp_log("draft_head.log");
        std::fs::write(
            &p,
            "basalt mtp: warning: the draft head over 106299 tokens needs 348 MiB of VRAM \
             and 120 MiB is free.\nbasalt mtp: hint: free VRAM (...)\n\
             basalt serve: error: mtp: the draft head does not fit\n",
        )
        .unwrap();
        let path = p.to_str().unwrap();
        let h = start_failure_hint(Some(path), 0);
        assert!(h.contains("348 MiB"), "{h}");
        assert!(h.contains("free VRAM"), "{h}");
        assert!(h.starts_with(". mtp: the draft head does not fit. "), "{h}");
        // A log with no draft-head failure gives no hint; a missing log gives none either.
        assert_eq!(start_failure_hint(None, 0), "");
        assert_eq!(start_failure_hint(Some("/nonexistent/basalt_progress_missing.log"), 0), "");
        let _ = std::fs::remove_file(&p);
    }
}

/// The LoadBars tests: mirrors of `test_load_progress.py`'s LoadBars cases (the `LoadProgress`
/// class's bar tests). The narrate_start tests follow with the narrator.
#[cfg(test)]
mod bars_tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    const G: i64 = 1 << 30;

    /// A stream that keeps what was written to it: Python's `io.StringIO` / `Tty`.
    struct MemOut {
        sink: Arc<Mutex<String>>,
        tty: bool,
        columns: Option<usize>,
    }

    impl MemOut {
        fn new(tty: bool) -> (MemOut, Arc<Mutex<String>>) {
            let sink = Arc::new(Mutex::new(String::new()));
            (
                MemOut {
                    sink: sink.clone(),
                    tty,
                    columns: None,
                },
                sink,
            )
        }
        fn text(sink: &Arc<Mutex<String>>) -> String {
            sink.lock().unwrap().clone()
        }
    }

    impl Out for MemOut {
        fn isatty(&self) -> bool {
            self.tty
        }
        fn write(&mut self, text: &str) {
            self.sink.lock().unwrap().push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            self.columns
        }
    }

    /// What a terminal shows after `raw`: cursor-up and erase-line moves applied to the written
    /// lines. Python's `test_load_progress.py::_screen`.
    fn screen(raw: &str) -> Vec<String> {
        let mut rows = vec![String::new()];
        let mut r = 0usize;
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if raw[i..].starts_with('\n') {
                r += 1;
                while rows.len() <= r {
                    rows.push(String::new());
                }
                i += 1;
            } else if raw[i..].starts_with("\x1b[1A") {
                r = r.saturating_sub(1);
                i += 4;
            } else if raw[i..].starts_with("\x1b[2K") {
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r] = String::new();
                i += 4;
            } else {
                let mut j = i;
                while j < bytes.len()
                    && !(raw[j..].starts_with('\n')
                        || raw[j..].starts_with("\x1b[1A")
                        || raw[j..].starts_with("\x1b[2K"))
                {
                    j += 1;
                }
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r].push_str(&raw[i..j]);
                i = j;
            }
        }
        rows.into_iter().filter(|x| !x.is_empty()).collect()
    }

    /// A start as the engine reads it out: the total, each destination's share at 0, then the
    /// cards in turn and RAM, each share line beside the weights line of its stage. `overlap`:
    /// RAM reads land during the card sweep. Returns the weights rows drawn per stage. Python's
    /// `test_load_progress.py::_start`.
    fn a_start(
        out: MemOut,
        gpus: Vec<i64>,
        shares: Vec<(&str, i64)>,
        overlap: bool,
    ) -> IndexMap<String, Vec<String>> {
        let bars = LoadBars::new(Box::new(out), gpus);
        let total: i64 = shares.iter().map(|(_, b)| *b).sum();
        bars.set_total(total);
        bars.update(WEIGHTS, 0, total);
        for (t, b) in &shares {
            bars.set_share(t, 0, *b);
        }
        bars.set_stages(&shares.iter().map(|(t, _)| t.to_string()).collect::<Vec<_>>());
        let mut have: IndexMap<&str, i64> = shares.iter().map(|(t, _)| (*t, 0)).collect();
        let mut seen: IndexMap<String, Vec<String>> = IndexMap::new();
        for (t, b) in &shares {
            bars.set_into(t);
            for k in [1, 2] {
                if overlap && *t != "ram" && k == 1 {
                    // a RAM read lands beside the card read
                    let ram = *have.get("ram").unwrap();
                    let ram_total = shares.iter().find(|(s, _)| *s == "ram").unwrap().1;
                    have.insert("ram", ram + G / 4);
                    bars.set_share("ram", ram + G / 4, ram_total);
                }
                let h = (*have.get(t).unwrap()).max(b * k / 2);
                have.insert(t, h);
                bars.set_share(t, h, *b);
                let sum: i64 = have.values().sum();
                bars.update(WEIGHTS, sum, total);
                seen.entry(t.to_string()).or_default().push(bars.lines()[0].clone());
            }
        }
        bars.update(WEIGHTS, total, total);
        bars.finish();
        seen
    }

    /// test_load_progress.py::test_log_output_prints_only_the_result.
    #[test]
    fn log_output_prints_only_the_result() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_total(100 << 30);
        for d in (0..=100).step_by(5) {
            bars.update(WEIGHTS, (d as i64) << 30, 100 << 30);
        }
        assert_eq!(MemOut::text(&sink), "");
        bars.finish();
        let text = MemOut::text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].starts_with("[server] loaded   100.0GiB "), "{lines:?}");
    }

    /// test_load_progress.py::test_unfinished_start_is_not_reported.
    #[test]
    fn unfinished_start_is_not_reported() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_total(4 << 30);
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        bars.finish();
        assert_eq!(MemOut::text(&sink), "");
    }

    /// test_load_progress.py::test_one_bar_for_the_whole_model.
    #[test]
    fn one_bar_for_the_whole_model() {
        let (out, sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.update(WEIGHTS, 1 << 30, 0); // no total yet: a count
        let last = MemOut::text(&sink).lines().last().unwrap().to_string();
        assert_eq!(
            last.split("\x1b[2K").last().unwrap(),
            "[server] loading model weights    1.0 GiB"
        );
        bars.update(WEIGHTS, 3 << 30, 4 << 30);
        assert_eq!(bars.lines().len(), 1);
        assert_eq!(
            bars.lines()[0],
            format!(
                "[server] loading model weights [{}>{}]   3.0/4.0 GiB",
                "=".repeat(18),
                " ".repeat(5)
            )
        );
        bars.say("[server] warning: x");
        assert!(MemOut::text(&sink).contains("\x1b[1A\x1b[2K[server] warning: x\n"));
    }

    /// test_load_progress.py::test_the_one_bar_says_where_the_engine_places.
    #[test]
    fn the_one_bar_says_where_the_engine_places() {
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]); // CUDA ordinals 0, 1 are nvidia-smi 2, 3
        bars.set_total(4 << 30);
        bars.set_stages(&["cuda0".to_string(), "cuda1".to_string(), "ram".to_string()]);
        bars.set_into("cuda0"); // each card's share in turn, first
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: cuda2 [{}>{}]   1.0/4.0 GiB",
                "=".repeat(6),
                " ".repeat(17)
            )]
        );
        bars.set_into("cuda1");
        bars.update(WEIGHTS, 2 << 30, 4 << 30);
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: cuda3 [{}>{}]   2.0/4.0 GiB",
                "=".repeat(12),
                " ".repeat(11)
            )]
        );
        bars.set_into("ram"); // then RAM, on the same bar, which stays put
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights: ram   [{}>{}]   2.0/4.0 GiB",
                "=".repeat(12),
                " ".repeat(11)
            )]
        );
        // off a terminal: a change prints nothing, a sample of the whole load is no stage's
        let (log_out, log_sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(log_out), vec![]);
        bars.set_total(4 << 30);
        bars.set_into("cuda0");
        bars.update(WEIGHTS, 3 << 30, 4 << 30);
        bars.set_into("ram");
        assert_eq!(MemOut::text(&log_sink), "");
        assert_eq!(
            bars.lines(),
            vec![format!(
                "[server] loading model weights [{}>{}]   3.0/4.0 GiB",
                "=".repeat(18),
                " ".repeat(5)
            )]
        );
    }

    /// test_load_progress.py::test_four_cards_then_ram_on_one_bar_that_never_shifts.
    #[test]
    fn four_cards_then_ram_on_one_bar_that_never_shifts() {
        let stages: Vec<String> = ["cuda0", "cuda1", "cuda2", "cuda3", "ram"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![3, 10, 1, 0]); // nvidia-smi numbers: cuda10 is the widest
        bars.set_total(10 << 30);
        bars.set_stages(&stages);
        let mut seen: Vec<String> = Vec::new();
        for (i, target) in stages.iter().enumerate() {
            bars.set_into(target);
            bars.update(WEIGHTS, ((2 * i + 1) as i64) << 30, 10 << 30);
            seen.push(bars.lines()[0].clone());
        }
        let heads: Vec<&str> = seen.iter().map(|line| line.split(" [").next().unwrap()).collect();
        assert_eq!(
            heads,
            vec![
                "[server] loading model weights: cuda3 ",
                "[server] loading model weights: cuda10",
                "[server] loading model weights: cuda1 ",
                "[server] loading model weights: cuda0 ",
                "[server] loading model weights: ram   ",
            ]
        );
        // the bar starts in one column throughout
        let cols: std::collections::HashSet<usize> = seen
            .iter()
            .map(|line| line[9..].find(" [").unwrap() + 9)
            .collect();
        assert_eq!(cols.len(), 1);
        assert!(seen.last().unwrap().ends_with("]   9.0/10.0 GiB"));
    }

    /// test_load_progress.py::test_one_card_the_label_carries_the_stages_own_part_and_the_result_splits_the_total.
    #[test]
    fn one_card_the_label_carries_the_stages_own_part_and_the_result_splits_the_total() {
        let (out, sink) = MemOut::new(true);
        let seen = a_start(
            out,
            vec![0],
            vec![("cuda0", (12.5 * G as f64) as i64), ("ram", (64.3 * G as f64) as i64)],
            false,
        );
        assert!(
            seen["cuda0"][0].starts_with("[server] loading model weights: cuda0  6.2/12.5 ["),
            "{seen:?}"
        );
        assert!(
            seen["cuda0"][1].starts_with("[server] loading model weights: cuda0 12.5/12.5 ["),
            "{seen:?}"
        );
        assert!(
            seen["ram"][1].starts_with("[server] loading model weights: ram   64.3/64.3 ["),
            "{seen:?}"
        );
        let rows: Vec<&String> = seen.values().flatten().collect();
        let cols: std::collections::HashSet<usize> =
            rows.iter().map(|r| r.find(" [").unwrap()).collect();
        assert_eq!(cols.len(), 1, "{rows:?}"); // the bar starts in one column throughout
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(
            loaded.starts_with("[server] loaded   76.8GiB ")
                && loaded.ends_with("  cuda0=12.5GiB ram=64.3GiB"),
            "{loaded:?}"
        );
        assert!(loaded.contains("s  "), "{loaded:?}"); // the elapsed time sits between
    }

    /// test_load_progress.py::test_two_cards_the_result_names_each_card_as_nvidia_smi_numbers_it.
    #[test]
    fn two_cards_the_result_names_each_card_as_nvidia_smi_numbers_it() {
        let (out, sink) = MemOut::new(true);
        a_start(
            out,
            vec![2, 3],
            vec![("cuda0", 23 * G), ("cuda1", 9 * G), ("ram", 40 * G)],
            true,
        );
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(loaded.ends_with("  cuda2=23.0GiB cuda3=9.0GiB ram=40.0GiB"), "{loaded}");
        assert!(!text.contains("placed")); // a terminal keeps its one bar
    }

    /// test_load_progress.py::test_four_cards_and_ram_keep_one_bar_column_and_a_zero_card_prints_zero.
    #[test]
    fn four_cards_and_ram_keep_one_bar_column_and_a_zero_card_prints_zero() {
        let (out, sink) = MemOut::new(true);
        let seen = a_start(
            out,
            vec![3, 10, 1, 0],
            vec![
                ("cuda0", 30 * G),
                ("cuda1", 14 * G),
                ("cuda2", 0),
                ("cuda3", 7 * G),
                ("ram", 101 * G),
            ],
            false,
        );
        let rows: Vec<&String> = seen.values().flatten().collect();
        let cols: std::collections::HashSet<usize> =
            rows.iter().map(|r| r.find(" [").unwrap()).collect();
        assert_eq!(cols.len(), 1, "{rows:?}");
        assert!(
            seen["cuda1"][0].starts_with("[server] loading model weights: cuda10    7.0/14.0 ["),
            "{seen:?}"
        );
        let text = MemOut::text(&sink);
        let loaded: Vec<&str> = text
            .lines()
            .filter(|x| x.contains("[server] loaded"))
            .map(|x| x.split("\x1b[2K").last().unwrap())
            .collect();
        assert_eq!(loaded.len(), 1, "{loaded:?}");
        let loaded = loaded[0];
        assert!(
            loaded.ends_with("  cuda3=30.0GiB cuda10=14.0GiB cuda1=0.0GiB cuda0=7.0GiB ram=101.0GiB"),
            "{loaded}"
        );
    }

    /// test_load_progress.py::test_off_a_terminal_each_stage_prints_once_with_its_own_total.
    #[test]
    fn off_a_terminal_each_stage_prints_once_with_its_own_total() {
        let (out, sink) = MemOut::new(false);
        a_start(
            out,
            vec![0, 1],
            vec![
                ("cuda0", (23.25 * G as f64) as i64),
                ("cuda1", 0),
                ("ram", (55.6 * G as f64) as i64),
            ],
            true,
        );
        let text = MemOut::text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{lines:?}"); // no sample of the whole load reads as a stage
        assert!(lines[0].starts_with("[server] placed   cuda0 23.2GiB "), "{lines:?}");
        assert!(lines[1].starts_with("[server] placed   ram 55.6GiB "), "{lines:?}");
        assert!(
            lines[2].starts_with("[server] loaded   78.8GiB ")
                && lines[2].ends_with("  cuda0=23.2GiB cuda1=0.0GiB ram=55.6GiB"),
            "{lines:?}"
        );
        assert!(!text.contains('\x1b'));
    }

    /// test_load_progress.py::test_the_result_parts_add_up_to_the_total_as_printed.
    #[test]
    fn the_result_parts_add_up_to_the_total_as_printed() {
        for parts in [
            vec![1.25, 1.25, 1.25],
            vec![12.45, 64.45],
            vec![0.04, 0.04, 0.04, 9.88],
            vec![3.0, 0.0, 5.0],
        ] {
            let (out, _sink) = MemOut::new(false);
            let bars = LoadBars::new(Box::new(out), vec![]);
            let sizes: Vec<i64> = parts.iter().map(|p| (*p * G as f64) as i64).collect();
            for (i, b) in sizes.iter().enumerate() {
                bars.set_share(&format!("cuda{i}"), 0, *b);
            }
            let split = bars.split(sizes.iter().sum());
            let got: Vec<f64> = split
                .split(' ')
                .map(|x| x.split('=').nth(1).unwrap()[..x.split('=').nth(1).unwrap().len() - 3]
                    .parse::<f64>()
                    .unwrap())
                .collect();
            assert_eq!(got.len(), parts.len(), "{split}");
            let want: f64 = format!("{:.1}", sizes.iter().map(|&x| x as f64).sum::<f64>() / G as f64)
                .parse()
                .unwrap();
            let sum: f64 = got.iter().sum();
            assert!((sum - want).abs() < 1e-6, "{split} vs {want}");
            for (g, p) in got.iter().zip(parts.iter()) {
                assert!((g - p).abs() <= 0.1 + 1e-9, "{split}");
            }
        }
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        assert_eq!(bars.split(10), ""); // an engine that announced no split
    }

    /// test_load_progress.py::test_a_total_that_grows_or_shrinks_moves_the_bar.
    #[test]
    fn a_total_that_grows_or_shrinks_moves_the_bar() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.update(WEIGHTS, 2 << 30, 4 << 30);
        bars.update(WEIGHTS, 3 << 30, 8 << 30); // a stage's share was added
        assert_eq!(bars.progress(), (Some(37), 3.0));
        bars.update(WEIGHTS, 4 << 30, 4 << 30); // a part was left on the file
        assert_eq!(bars.progress().1, 4.0);
    }

    /// test_load_progress.py::test_a_named_part_is_a_share_of_the_one_bar.
    #[test]
    fn a_named_part_is_a_share_of_the_one_bar() {
        let (out, sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_total(5 << 30);
        for (target, total) in [("cuda0", 2 << 30), ("n-gram table", 3 << 30)] {
            bars.set_share(target, 0, total);
        }
        bars.set_into("cuda0");
        bars.set_share("cuda0", 2 << 30, 2 << 30);
        bars.update(WEIGHTS, 2 << 30, 5 << 30);
        bars.set_into("n-gram table");
        bars.set_share("n-gram table", 1 << 30, 3 << 30);
        bars.update(WEIGHTS, 3 << 30, 5 << 30);
        let rows = screen(&MemOut::text(&sink));
        assert_eq!(
            rows,
            vec![format!(
                "[server] loading model weights: n-gram table 1.0/3.0 [{}>{}]   3.0/5.0 GiB",
                "=".repeat(14),
                " ".repeat(9)
            )]
        );
        assert_eq!(bars.progress(), (Some(60), 3.0));
        bars.set_share("n-gram table", 3 << 30, 3 << 30);
        bars.update(WEIGHTS, 5 << 30, 5 << 30);
        bars.finish();
        let text = MemOut::text(&sink);
        assert!(
            text.contains("[server] loaded   5.0GiB ") && text.contains("cuda2=2.0GiB n-gram table=3.0GiB\n"),
            "{text}"
        );
    }

    /// test_load_progress.py::test_kv_is_a_line_after_the_result_and_not_a_load (the bars half;
    /// the `load_kv` parse assertions live with the parsers above).
    #[test]
    fn kv_is_a_line_after_the_result_and_not_a_load() {
        let (out, sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_total(2 << 30);
        bars.set_kv("cuda0", 4 << 30, 262144, "");
        bars.update(WEIGHTS, 2 << 30, 2 << 30);
        bars.finish();
        let text = MemOut::text(&sink);
        let mut lines = text.lines();
        let first = lines.next().unwrap();
        let second = lines.next().unwrap();
        assert!(first.starts_with("[server] loaded   2.0GiB "), "{first}"); // the allocation is not in the total
        assert_eq!(second, "[server] kv       4.0GiB cuda2 tokens=262144");
    }

    /// test_load_progress.py::test_kv_line_sums_solo_slots_and_draft_per_device.
    #[test]
    fn kv_line_sums_solo_slots_and_draft_per_device() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_kv("cuda0", 4 << 30, 262144, "");
        bars.set_kv("cuda0", 4 << 30, 262144, "slot");
        bars.set_kv("cuda0", 4 << 30, 262144, "slot");
        bars.set_kv("cuda0", 1 << 29, 262144, "draft");
        bars.set_kv("cuda1", 1 << 30, 1000, "slot");
        assert_eq!(
            bars.kv_lines(),
            vec![
                "[server] kv       12.5GiB cuda2 solo=262144 slots=2x262144 draft=0.5GiB",
                "[server] kv       1.0GiB cuda3 slots=1x1000",
            ]
        );
    }

    /// test_load_progress.py::test_an_elastic_kv_line_reads_backed_over_the_ceiling (the bars
    /// half; `info_kv_rooms` parses the engine's INFO facts and lands with the engine slice).
    #[test]
    fn an_elastic_kv_line_reads_backed_over_the_ceiling() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![2, 3]);
        bars.set_kv("cuda0", 536870912, 262144, "");
        bars.set_kv("cuda0", 107374182, 262144, "draft");
        bars.set_kv_room("cuda0", 4080218931, 262144);
        assert_eq!(
            bars.kv_lines(),
            vec!["[server] kv       0.6/4.4GiB cuda2 elastic ceiling=262144"]
        );
        let (out, _sink) = MemOut::new(false);
        let slots = LoadBars::new(Box::new(out), vec![]);
        for _ in 0..16 {
            // 16 slots of a 1M context each: 12 GiB a slot when full
            slots.set_kv("cuda0", 1 << 26, 1048576, "slot");
        }
        slots.set_kv_room("cuda0", 10 << 30, 962560);
        assert_eq!(
            slots.kv_lines(),
            vec!["[server] kv       1.0/11.0GiB cuda0 elastic slots=16 ceiling=962560"]
        );
    }

    /// test_load_progress.py::test_a_held_kv_floor_reads_held_over_the_ceiling (the bars half;
    /// `info_kv_floors` lands with the engine slice).
    #[test]
    fn a_held_kv_floor_reads_held_over_the_ceiling() {
        let (out, _sink) = MemOut::new(false);
        let full = LoadBars::new(Box::new(out), vec![]);
        full.set_kv("cuda0", 1 << 28, 262144, "");
        full.set_kv("cuda0", 1 << 28, 262144, "slot");
        full.set_kv("cuda0", 1 << 28, 262144, "slot");
        full.set_kv_room("cuda0", (4 << 30) - (3 << 28), 1310720);
        full.set_kv_floor("cuda0", 4 << 30);
        assert_eq!(
            full.kv_lines(),
            vec!["[server] kv       held 4.0/4.0GiB cuda0 solo=262144 slots=2 ceiling=1310720"]
        );
        let (out, _sink) = MemOut::new(false);
        let part = LoadBars::new(Box::new(out), vec![]);
        part.set_kv("cuda0", 1 << 28, 262144, "");
        part.set_kv_room("cuda0", (10 << 30) + (1 << 28), 1310720);
        part.set_kv_floor("cuda0", 4 << 30);
        assert_eq!(
            part.kv_lines(),
            vec!["[server] kv       held 4.0/10.5GiB cuda0 elastic ceiling=1310720"]
        );
    }

    /// test_load_progress.py::test_a_kv_room_marks_only_its_own_device.
    #[test]
    fn a_kv_room_marks_only_its_own_device() {
        let (out, _sink) = MemOut::new(false);
        let bars = LoadBars::new(Box::new(out), vec![]);
        bars.set_kv("cuda0", 1 << 29, 262144, "");
        bars.set_kv("cuda1", 1 << 30, 262144, "");
        bars.set_kv_room("cuda0", 5 << 29, 200000);
        bars.set_kv_room("cuda2", 2 << 30, 150000); // a device whose state backs nothing at start
        assert_eq!(
            bars.kv_lines(),
            vec![
                "[server] kv       0.5/3.0GiB cuda0 elastic ceiling=200000",
                "[server] kv       1.0GiB cuda1 tokens=262144",
                "[server] kv       0.0/2.0GiB cuda2 elastic ceiling=150000",
            ]
        );
    }

    /// test_load_progress.py::test_names_follow_the_picked_cards.
    #[test]
    fn names_follow_the_picked_cards() {
        let (out, _sink) = MemOut::new(false);
        assert_eq!(LoadBars::new(Box::new(out), vec![2, 3]).key("cuda1"), "cuda3");
        let (out, _sink) = MemOut::new(false);
        assert_eq!(LoadBars::new(Box::new(out), vec![]).key("cuda1"), "cuda1");
    }

    /// The rate/beat helpers the narrator reads, pinned directly: a row that stands still
    /// unfinished carries no rate; the beat mean never reads the first beat.
    #[test]
    fn rates_follow_the_row_rules() {
        let (out, _sink) = MemOut::new(true);
        let bars = LoadBars::new(Box::new(out), vec![]);
        // A row read once and left alone: no honest rate yet.
        bars.update(WEIGHTS, 1 << 30, 4 << 30);
        assert_eq!(bars.lines()[0], format!(
            "[server] loading model weights [{}>{}]   1.0/4.0 GiB",
            "=".repeat(6),
            " ".repeat(17)
        ));
        // The beat rate: no earlier read, so the first beat reads blank.
        assert_eq!(beat_rate(3 << 30, 2.0, 2.0, 3 << 30), ""); // now <= since
        assert_eq!(beat_rate(3 << 30, 2.0, 1.0, 3 << 30), ""); // no bytes moved
        assert_eq!(beat_rate((3 << 30) + 1_000_000, 2.0, 1.0, 3 << 30), "  1 MB/s");
        assert_eq!(beat_rate((3 << 30) + 2_000_000, 3.0, 1.0, 3 << 30), "  1 MB/s");
        assert_eq!(beat_rate(4 << 30, 2.0, 1.0, 3 << 30), "  1074 MB/s"); // 1 GiB over 1 s
    }
}

/// The narrate_start tests: mirrors of `test_load_progress.py`'s narrator cases (the ones that
/// exercise the narrator rather than the pure parsers) and all of `test_load_heartbeat_bars.py`.
#[cfg(test)]
mod narrator_tests {
    use super::*;
    use std::fs::OpenOptions;

    const G: i64 = 1 << 30;

    /// The ACTIVE global is a process global (Python's `_active`), and cargo test runs tests in
    /// parallel threads where Python's unittest is serial: every test that registers bars takes
    /// this lock for its duration, so no two narrators or `server_line` calls interleave.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A stream that keeps what was written to it: Python's `io.StringIO` / `Tty`.
    struct MemOut {
        sink: Arc<Mutex<String>>,
        tty: bool,
    }

    impl MemOut {
        fn new(tty: bool) -> (MemOut, Arc<Mutex<String>>) {
            let sink = Arc::new(Mutex::new(String::new()));
            (MemOut { sink: sink.clone(), tty }, sink)
        }
    }

    impl Out for MemOut {
        fn isatty(&self) -> bool {
            self.tty
        }
        fn write(&mut self, text: &str) {
            self.sink.lock().unwrap_or_else(|e| e.into_inner()).push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            None // Python's StringIO has no fileno: width 0, no fitting
        }
    }

    fn text(sink: &Arc<Mutex<String>>) -> String {
        sink.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn temp_log(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("basalt_progress_test");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// Append to the log, as the engine reads its lines out.
    fn append(log: &Path, line: &str) {
        let mut file = OpenOptions::new().append(true).open(log).unwrap();
        file.write_all(line.as_bytes()).unwrap();
        file.flush().unwrap();
    }

    /// Start the narrator on a log: Python's `narrate` helper in the heartbeat tests.
    fn narrate(log: &Path, out: Box<dyn Out>) -> (std::thread::JoinHandle<()>, Arc<ThreadEvent>) {
        let done = ThreadEvent::new();
        let d = Arc::clone(&done);
        let path = log.to_path_buf();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).heartbeat(0.5).out(out).gpus(vec![0]).run(&*d)
        });
        (handle, done)
    }

    /// The weights rows of a capture: Python's `weights_rows`.
    fn weights_rows(cap: &str) -> Vec<String> {
        let re = Regex::new(r"\d+\.\d/\d+\.\d GiB").unwrap();
        cap.lines()
            .filter(|l| l.contains("model weights") && re.is_match(l))
            .map(str::to_string)
            .collect()
    }

    /// What a terminal of `cols` columns shows: cursor-up, erase-line and line feeds applied,
    /// long lines wrapped. Python's `test_load_heartbeat_bars.py::screen`.
    fn screen_at(raw: &str, cols: usize) -> Vec<String> {
        // Split on the control sequences, keeping the separators (Python's re.split with a
        // capturing group).
        let mut parts: Vec<&str> = Vec::new();
        let mut start = 0;
        let bytes = raw.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let seq = if bytes[i..].starts_with(b"\x1b[1A") {
                "\x1b[1A"
            } else if bytes[i..].starts_with(b"\x1b[2K") {
                "\x1b[2K"
            } else if bytes[i..].starts_with(b"\n") {
                "\n"
            } else {
                i += 1;
                continue;
            };
            parts.push(&raw[start..i]);
            parts.push(seq);
            start = i + seq.len();
            i = start;
        }
        parts.push(&raw[start..]);

        let mut rows = vec![String::new()];
        let mut r = 0usize;
        let mut c = 0usize;
        for part in parts {
            if part == "\x1b[1A" {
                r = r.saturating_sub(1);
                c = 0;
            } else if part == "\x1b[2K" {
                while rows.len() <= r {
                    rows.push(String::new());
                }
                rows[r] = String::new();
            } else if part == "\n" {
                r += 1;
                c = 0;
            } else {
                for ch in part.chars() {
                    if c == cols {
                        r += 1;
                        c = 0;
                    }
                    while rows.len() <= r {
                        rows.push(String::new());
                    }
                    let truncated: String = rows[r].chars().take(c).collect();
                    rows[r] = format!("{}{ch}", ljust(&truncated, c));
                    c += 1;
                }
            }
            while rows.len() <= r {
                rows.push(String::new());
            }
        }
        rows.into_iter().filter(|x| !x.is_empty()).collect()
    }

    /// (time, rows) of every redraw of the bars: Python's `TerminalRates._frames`.
    fn frames(writes: &[(f64, String)]) -> Vec<(f64, Vec<String>)> {
        let mut frames: Vec<(f64, Vec<String>, bool)> = Vec::new();
        for (at, s) in writes {
            if s.starts_with("\x1b[2K") && s.ends_with('\n') {
                if frames.is_empty() || frames.last().unwrap().2 {
                    frames.push((*at, Vec::new(), false));
                }
                let last = frames.len() - 1;
                frames[last].1.push(s[4..s.len() - 1].to_string());
            } else if !frames.is_empty() {
                let last = frames.len() - 1;
                frames[last].2 = true;
            }
        }
        frames.into_iter().map(|(at, rows, _)| (at, rows)).collect()
    }

    /// The line sequence of a start with the n-gram table in RAM: the table is a part of the one
    /// total. Python's `test_load_progress.py::_ple_ram_start`.
    fn ple_ram_start(out: Box<dyn Out>, foreign: bool) {
        let bars = Arc::new(LoadBars::new(out, vec![0, 1]));
        set_active(Some(Arc::clone(&bars)));
        bars.set_total(58 * G);
        bars.set_share("cuda0", 0, 40 * G);
        bars.set_share("n-gram table", 0, 18 * G);
        bars.set_into("cuda0");
        for k in 1..=8 {
            bars.set_share("cuda0", 5 * G * k, 40 * G);
            bars.update(WEIGHTS, 5 * G * k, 58 * G);
        }
        bars.set_into("n-gram table");
        for k in 1..=3 {
            bars.set_share("n-gram table", 6 * G * k, 18 * G);
            bars.update(WEIGHTS, (40 + 6 * k) * G, 58 * G);
        }
        if foreign {
            server_line("[server] auto flags: spec 7");
        }
        bars.finish();
        set_active(None);
    }

    /// test_load_progress.py::test_no_live_row_is_left_after_the_loaded_line.
    #[test]
    fn no_live_row_is_left_after_the_loaded_line() {
        let _serial = serial();
        for foreign in [false, true] {
            let (out, sink) = MemOut::new(true); // Tty
            ple_ram_start(Box::new(out), foreign);
            let shown = screen_at(&text(&sink), 200);
            assert_eq!(shown.iter().filter(|x| x.contains("loading")).count(), 0, "{shown:?}");
            let head = if foreign { "[server] auto " } else { "[server] loaded" };
            assert!(shown[0].starts_with(head), "{shown:?}");
            assert!(shown.iter().any(|x| x.starts_with("[server] loaded")), "{shown:?}");
        }
    }

    /// test_load_progress.py::test_off_a_terminal_only_the_result_line_prints.
    #[test]
    fn off_a_terminal_only_the_result_line_prints() {
        let _serial = serial();
        let (out, sink) = MemOut::new(false);
        ple_ram_start(Box::new(out), true);
        let text = text(&sink);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert!(lines[0].starts_with("[server] placed   cuda0 40.0GiB "), "{lines:?}");
        assert!(lines[1].starts_with("[server] placed   n-gram table 18.0GiB "), "{lines:?}");
        assert!(lines[2].starts_with("[server] auto "), "{lines:?}");
        let re = Regex::new(
            r"^\[server\] loaded   58\.0GiB \S+s  cuda0=40\.0GiB n-gram table=18\.0GiB$",
        )
        .unwrap();
        assert!(re.is_match(lines[3]), "{lines:?}");
        assert!(!text.contains('\x1b'), "{lines:?}");
    }

    /// test_load_progress.py::test_the_kv_room_said_before_ready_reaches_the_kv_line.
    #[test]
    fn the_kv_room_said_before_ready_reaches_the_kv_line() {
        let _serial = serial();
        let log = temp_log("narrator_kv_room.log");
        std::fs::write(&log, "basalt load: kv slot cuda0 120712704 1048576\nbasalt load: kv slot cuda0 0 1048576\n").unwrap();
        let done = ThreadEvent::new();
        done.set(); // the whole log is already there
        let (out, sink) = MemOut::new(false);
        Narrator::new(&log, 0)
            .out(Box::new(out))
            .kv_rooms(vec![("cuda0".to_string(), 11282677760, 936960)])
            .run(&*done);
        assert_eq!(
            text(&sink).lines().collect::<Vec<_>>(),
            vec!["[server] kv       0.1/10.6GiB cuda0 elastic slots=2 ceiling=936960"]
        );
        let (plain, plain_sink) = MemOut::new(false);
        Narrator::new(&log, 0).out(Box::new(plain)).run(&*done);
        assert_eq!(
            text(&plain_sink).lines().collect::<Vec<_>>(),
            vec!["[server] kv       0.1GiB cuda0 slots=2x1048576"]
        );
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_narrator_shows_warnings_and_the_result. Deviation: the Python
    /// test redirects `sys.stdout` and lets the narrator default to it; here the stream is named
    /// explicitly (the default-stdout path is [`StdoutOut`], which a test cannot capture).
    #[test]
    fn narrator_shows_warnings_and_the_result() {
        let _serial = serial();
        let log = temp_log("narrator_warning.log");
        std::fs::write(
            &log,
            "basalt load: total 200\nbasalt warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow\nbasalt load: weights 0 200\nbasalt generate: expert arena: resident, 31.64 GiB\nbasalt load: weights 100 200\nbasalt load: weights 200 200\nbasalt generate: session is up (engine 1)\n",
        )
        .unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(false);
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        assert_eq!(
            lines[0],
            "[server] warning: model 1.0 GiB, free VRAM + RAM 0.5 GiB: slow"
        );
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[1].starts_with("[server] loaded   0.0GiB "), "{lines:?}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_narrator_shows_the_ram_floor_line.
    #[test]
    fn narrator_shows_the_ram_floor_line() {
        let _serial = serial();
        let line = "9.3 GiB (2.0 margin + 7.3 cache), 20.0 GiB experts on SSD, RAM copy <= 12.0 of 30.0 GiB";
        assert_eq!(
            engine_ram_floor(&format!("basalt generate: RAM floor {line}")).as_deref(),
            Some(line)
        );
        assert_eq!(engine_ram_floor("basalt generate: RAM floor "), None);
        assert_eq!(engine_ram_floor("basalt generate: session is up"), None);
        let log = temp_log("narrator_ram_floor.log");
        std::fs::write(&log, format!("basalt generate: RAM floor {line}\nbasalt generate: session is up (engine 1)\n")).unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(false);
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        assert_eq!(lines[0], &format!("[server] ram      floor {line}"), "{lines:?}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_planning_is_said_before_the_bar.
    #[test]
    fn planning_is_said_before_the_bar() {
        let _serial = serial();
        assert!(load_planning("basalt load: planning"));
        assert!(!load_planning("basalt load: total 4096"));
        let log = temp_log("narrator_planning.log");
        std::fs::write(&log, "basalt load: planning\nbasalt load: total 4096\nbasalt load: weights 0 4096\n").unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(true); // Tty
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let text = text(&sink);
        assert!(text.contains("[server] planning weight allocation"), "{text}");
        assert!(
            text.find("planning weight allocation") < text.find("loading model weights"),
            "{text}"
        );
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_progress.py::test_an_engine_without_a_total_counts_bytes.
    #[test]
    fn an_engine_without_a_total_counts_bytes() {
        let _serial = serial();
        let log = temp_log("narrator_no_total.log");
        std::fs::write(&log, "basalt load: weights 0 0\nbasalt load: weights 100 0\n").unwrap();
        let done = ThreadEvent::new();
        let (out, sink) = MemOut::new(true); // Tty
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).run(&*d)
        });
        std::thread::sleep(Duration::from_millis(600));
        done.set();
        handle.join().unwrap();
        let text = text(&sink);
        assert!(text.contains("[server] loading model weights    0.0 GiB"), "{text}");
        assert!(!text.contains("[="), "{text}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_off_a_terminal_moved_rows_rates_and_the_idle_heartbeat_all_print.
    #[test]
    fn off_a_terminal_moved_rows_rates_and_the_idle_heartbeat_all_print() {
        let _serial = serial();
        let total: i64 = 12 * 1024 * 1024 * 1024;
        let log = temp_log("heartbeat_moved.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=16i64 {
            // a stream: 4 s in 16 steps
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 16));
            std::thread::sleep(Duration::from_millis(250));
        }
        std::thread::sleep(Duration::from_millis(1300)); // silence: the idle heartbeat must still fire
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        let idle: Vec<&str> = cap.lines().filter(|l| l.starts_with("[server] starting")).collect();
        let fin: Vec<&str> = cap.lines().filter(|l| l.starts_with("[server] loaded")).collect();
        assert!(rows.len() >= 3, "{cap}");
        assert!(rows.iter().any(|l| l.contains(" MB/s")), "{cap}");
        assert!(idle.len() >= 1, "{cap}");
        assert_eq!(fin.len(), 1, "{cap}");
        assert!(fin[0].contains(&format!("loaded   {:.1}GiB", total as f64 / G as f64)), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_off_a_terminal_stages_print_their_own_totals_and_heartbeats_name_no_stage.
    #[test]
    fn off_a_terminal_stages_print_their_own_totals_and_heartbeats_name_no_stage() {
        let _serial = serial();
        let card: i64 = 3 * G;
        let ram: i64 = 9 * G;
        let total = card + ram;
        let log = temp_log("heartbeat_stages.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(
            &log,
            &format!(
                "basalt load: total {total}\nbasalt load: weights 0 {total}\nbasalt load: share cuda0 0 {card}\nbasalt load: share ram 0 {ram}\nbasalt load: stages cuda0, ram\nbasalt load: into cuda0\n"
            ),
        );
        for i in 1..=12i64 {
            // 3 s in 12 steps; RAM reads land during the card's too
            let c = (card * i / 4).min(card);
            let r = ram * i / 12;
            let stage = if c < card || i == 4 { "cuda0" } else { "ram" };
            if i == 5 {
                append(&log, "basalt load: into ram\n");
            }
            append(&log, &format!("basalt load: weights {} {total}\n", c + r));
            append(
                &log,
                &format!(
                    "basalt load: share {stage} {} {}\n",
                    if stage == "cuda0" { c } else { r },
                    if stage == "cuda0" { card } else { ram }
                ),
            );
            std::thread::sleep(Duration::from_millis(250));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let lines: Vec<&str> = cap.lines().collect();
        let placed: Vec<&str> = lines
            .iter()
            .filter(|l| l.starts_with("[server] placed"))
            .copied()
            .collect();
        // Python's `l.rsplit(" ", 1)[0]`: the placed line's elapsed time is not part of the figure.
        let heads: Vec<&str> = placed
            .iter()
            .map(|l| l.rsplit_once(' ').map_or(*l, |(h, _)| h))
            .collect();
        assert_eq!(
            heads,
            vec!["[server] placed   cuda0 3.0GiB", "[server] placed   ram 9.0GiB"],
            "{cap}"
        );
        let rows = weights_rows(&cap);
        assert!(rows.len() >= 2, "{cap}");
        assert!(!rows.iter().any(|l| l.contains("weights:")), "{cap}"); // a sample of the whole load names no stage
        let fin: Vec<&&str> = lines.iter().filter(|l| l.starts_with("[server] loaded")).collect();
        assert_eq!(fin.len(), 1, "{cap}");
        let re = Regex::new(r"loaded   12\.0GiB \d+\.\ds  cuda0=3\.0GiB ram=9\.0GiB$").unwrap();
        assert!(re.is_match(fin[0]), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BusyHeartbeat::test_on_a_terminal_the_heartbeat_adds_no_rows.
    #[test]
    fn on_a_terminal_the_heartbeat_adds_no_rows() {
        let _serial = serial();
        let total: i64 = 12 * 1024 * 1024 * 1024;
        let log = temp_log("heartbeat_tty.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(true); // Tty
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=8i64 {
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 8));
            std::thread::sleep(Duration::from_millis(250));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        // the live bars redraw with an erase prefix; a heartbeat row would sit bare on its own line
        let bare: Vec<&str> = cap
            .lines()
            .filter(|l| {
                l.starts_with("[server]")
                    && l.contains(" GiB")
                    && !l.starts_with("\x1b[2K")
                    && !l.starts_with("[server] loaded")
            })
            .collect();
        assert_eq!(bare, Vec::<&str>::new(), "{cap}");
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::SparseLines::test_off_a_terminal_a_row_read_out_slower_than_STILL_keeps_its_rate.
    #[test]
    fn off_a_terminal_a_row_read_out_slower_than_still_keeps_its_rate() {
        let _serial = serial();
        let gap = 1.3f64;
        let steps = 4i64;
        let total: i64 = 100 * G;
        let log = temp_log("heartbeat_sparse.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=steps {
            // one 1%-line per gap, the last completes the row
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / steps));
            std::thread::sleep(Duration::from_secs_f64(gap));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        assert!(rows.len() > 1, "{cap}"); // the load printed rows while it moved
        let want = total as f64 / steps as f64 / 1e6 / gap; // the rate its lines actually carry
        let have_re = Regex::new(r"(\d+\.\d)/").unwrap();
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        for l in &rows {
            let have: f64 = have_re.captures(l).unwrap()[1].parse().unwrap();
            if have < 2.0 * (total as f64 / steps as f64) / G as f64 - 0.05 {
                continue; // before the first line interval no honest rate exists
            }
            let m = rate_re.captures(l);
            assert!(m.is_some(), "{l}"); // a moving row is not read as standing still
            let rate: f64 = m.unwrap()[1].parse().unwrap();
            assert!((rate / want - 1.0).abs() < 0.35, "{l} vs {want}");
        }
        let _ = std::fs::remove_file(&log);
    }

    /// test_load_heartbeat_bars.py::BurstyLines::test_off_a_terminal_a_clustered_start_leaves_the_moving_rows_their_rate.
    #[test]
    fn off_a_terminal_a_clustered_start_leaves_the_moving_rows_their_rate() {
        let _serial = serial();
        let gap = 2.1f64;
        let burst = 0.02f64;
        let total: i64 = 100 * G;
        let log = temp_log("heartbeat_bursty.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=3i64 {
            // the first percent fills in one cluster of reads
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 16));
            std::thread::sleep(Duration::from_secs_f64(burst));
        }
        for i in 5..=7i64 {
            // then the size rule reads the row out, interval apart
            append(&log, &format!("basalt load: weights {} {total}\n", total * i / 8));
            std::thread::sleep(Duration::from_secs_f64(gap));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        assert!(rows.len() > 2, "{cap}");
        let want = total as f64 / 8.0 / gap; // the steady rate its interval-spaced lines carry
        let have_re = Regex::new(r"(\d+\.\d)/").unwrap();
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        let moved: Vec<&String> = rows[1..]
            .iter()
            .filter(|l| {
                let have: f64 = have_re.captures(l).unwrap()[1].parse().unwrap();
                have > total as f64 / G as f64 / 16.0
            })
            .collect();
        assert!(moved.len() > 1, "{cap}");
        for l in moved {
            // the cluster must never read as standing still
            let m = rate_re.captures(l);
            assert!(m.is_some(), "{l}");
            let rate: f64 = m.unwrap()[1].parse().unwrap();
            assert!(rate <= 3.0 * want, "{l} vs {want}");
        }
        let _ = std::fs::remove_file(&log);
    }

    /// A clock the test drives: Python's `mock.Mock()` clock in DroughtLockLines.
    #[derive(Default)]
    struct FakeClock {
        now: Mutex<f64>,
    }

    impl Clock for FakeClock {
        fn now(&self) -> f64 {
            *self.now.lock().unwrap_or_else(|e| e.into_inner())
        }
        fn monotonic(&self) -> f64 {
            *self.now.lock().unwrap_or_else(|e| e.into_inner())
        }
    }

    /// The done signal the drought test replaces: its `wait` advances the fake clock 0.125 s and
    /// writes the sample that lands at that time. Python's `done.wait.side_effect = poll`.
    struct PollDone {
        clock: Arc<FakeClock>,
        log: PathBuf,
        total: i64,
        stop_at: f64,
        /// (fake time, bytes): the first reads land tighter than the engine's later steady
        /// spacing, then interval-spaced reads.
        samples: [(f64, i64); 6],
    }

    impl DoneEvent for PollDone {
        fn wait(&self, _timeout: Duration) -> bool {
            let mut now = self.clock.now.lock().unwrap_or_else(|e| e.into_inner());
            *now += 0.125;
            let now = *now;
            if now > self.stop_at {
                return true;
            }
            if let Some(&(_, bytes)) = self.samples.iter().find(|(at, _)| *at == now) {
                let text = format!("basalt load: weights {bytes} {}\n", self.total);
                let mut file = OpenOptions::new().append(true).open(&self.log).unwrap();
                file.write_all(text.as_bytes()).unwrap();
            }
            false
        }
    }

    /// test_load_heartbeat_bars.py::DroughtLockLines::test_off_a_terminal_gaps_past_twice_the_cadence_still_rate.
    #[test]
    fn off_a_terminal_gaps_past_twice_the_cadence_still_rate() {
        let _serial = serial();
        let total: i64 = 100 * G;
        let gap = 1.5f64;
        let log = temp_log("heartbeat_drought.log");
        std::fs::write(&log, format!("basalt load: total {total}\n")).unwrap();
        let clock = Arc::new(FakeClock::default());
        let done = PollDone {
            clock: Arc::clone(&clock),
            log: log.clone(),
            total,
            stop_at: 6.25,
            samples: [
                (0.125, total / 20),
                (0.75, total / 10),
                (1.375, total * 3 / 8),
                (2.875, total * 4 / 8),
                (4.375, total * 5 / 8),
                (5.875, total * 6 / 8),
            ],
        };
        let (out, sink) = MemOut::new(false);
        Narrator::new(&log, 0)
            .heartbeat(0.375)
            .out(Box::new(out))
            .clock(clock)
            .run(&done);
        let cap = text(&sink);
        let rows = weights_rows(&cap);
        let want = total as f64 / 8.0 / 1e6 / gap;
        for amount in [62.5f64, 75.0] {
            let row: Vec<&String> = rows
                .iter()
                .filter(|line| line.contains(&format!("{amount:.1}/100.0 GiB")))
                .collect();
            assert_eq!(row.len(), 1, "{cap}");
            let tail = row[0]
                .rsplit_once("  ")
                .map_or(row[0].as_str(), |(_, t)| t);
            assert_eq!(tail, &format!("{:.0} MB/s", want), "{}", row[0]);
        }
        let _ = std::fs::remove_file(&log);
    }

    /// A terminal of `cols` columns that keeps when each write came: Python's `Terminal`.
    struct TermOut {
        sink: Arc<Mutex<String>>,
        writes: Arc<Mutex<Vec<(f64, String)>>>,
        cols: usize,
    }

    impl Out for TermOut {
        fn isatty(&self) -> bool {
            true
        }
        fn write(&mut self, text: &str) {
            self.writes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((SystemClock.monotonic(), text.to_string()));
            self.sink.lock().unwrap_or_else(|e| e.into_inner()).push_str(text);
        }
        fn flush(&mut self) {}
        fn columns(&self) -> Option<usize> {
            Some(self.cols)
        }
    }

    /// A start streamed on a terminal; returns the sink, the timestamped writes and the first and
    /// last write times of the stream. Python's `TerminalRates._run`.
    fn terminal_start(cols: usize) -> (Arc<Mutex<String>>, Arc<Mutex<Vec<(f64, String)>>>, f64, f64) {
        let size: i64 = 8 * G;
        let steps = 20i64;
        let log = temp_log(&format!("heartbeat_terminal_{cols}.log"));
        std::fs::write(&log, "").unwrap();
        let sink = Arc::new(Mutex::new(String::new()));
        let writes = Arc::new(Mutex::new(Vec::<(f64, String)>::new()));
        let out = TermOut {
            sink: Arc::clone(&sink),
            writes: Arc::clone(&writes),
            cols,
        };
        let done = ThreadEvent::new();
        let d = Arc::clone(&done);
        let path = log.clone();
        let handle = std::thread::spawn(move || {
            Narrator::new(path, 0).out(Box::new(out)).gpus(vec![0, 1]).run(&*d)
        });
        append(&log, &format!("basalt load: total {size}\n"));
        let first = SystemClock.monotonic();
        for i in 0..=steps {
            append(&log, &format!("basalt load: weights {} {size}\n", size * i / steps));
            if i < steps {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        let last = SystemClock.monotonic();
        std::thread::sleep(Duration::from_millis(300));
        done.set();
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
        (sink, writes, first, last)
    }

    /// test_load_heartbeat_bars.py::TerminalRates::test_every_redraw_keeps_a_right_rate_on_the_moving_and_the_finished_row.
    #[test]
    fn every_redraw_keeps_a_right_rate_on_the_moving_and_the_finished_row() {
        let _serial = serial();
        let (_sink, writes, first, last) = terminal_start(200);
        let frames = frames(&writes.lock().unwrap_or_else(|e| e.into_inner()));
        assert!(!frames.is_empty());
        for (_at, rows) in &frames {
            for row in rows {
                assert!(!row.contains(" 0 MB/s"), "{row}"); // a finished row is not read as 0
            }
        }
        let moving: Vec<&Vec<String>> = frames
            .iter()
            .filter(|(at, _)| first + 1.0 <= *at && *at <= last)
            .map(|(_, rows)| rows)
            .collect();
        assert!(moving.len() > 5);
        for rows in moving {
            // no blinking rate
            let weights: Vec<&String> = rows
                .iter()
                .filter(|r| r.contains("model weights"))
                .collect();
            assert_eq!(weights.len(), 1, "{rows:?}");
            assert!(weights[0].contains(" MB/s"), "{rows:?}");
        }
        let last_rows = &frames.last().unwrap().1;
        let weights: Vec<&String> = last_rows
            .iter()
            .filter(|r| r.contains("model weights"))
            .collect();
        assert_eq!(weights.len(), 1, "{last_rows:?}");
        let rate_re = Regex::new(r"(\d+) MB/s$").unwrap();
        let m = rate_re.captures(weights[0]);
        assert!(m.is_some(), "{}", weights[0]);
        let rate: f64 = m.unwrap()[1].parse().unwrap();
        let size = 8f64 * G as f64;
        let want = size / 1e6 / (20.0 * 0.1);
        assert!((rate / want - 1.0).abs() < 0.35, "{} vs {want}", weights[0]);
    }

    /// test_load_heartbeat_bars.py::TerminalRates::test_on_a_narrow_terminal_the_bar_does_not_wrap_or_pile_up.
    #[test]
    fn on_a_narrow_terminal_the_bar_does_not_wrap_or_pile_up() {
        let _serial = serial();
        let (sink, _writes, _, _) = terminal_start(60);
        let raw = text(&sink);
        // Python's re.search(r"(?:\x1b\[1A\x1b\[2K)*\[server\] loaded", raw).start(): the screen
        // before the result line, the result line's erase prefix walked back over it.
        let marker = raw.find("[server] loaded").expect("no result line");
        let mut end = marker;
        while end >= 8 && &raw[end - 8..end] == "\x1b[1A\x1b[2K" {
            end -= 8;
        }
        let bars = screen_at(&raw[..end], 60);
        assert_eq!(bars.len(), 1, "{}", bars.join("\n"));
        assert!(bars.iter().all(|r| r.chars().count() < 60), "{bars:?}");
        assert!(bars[0].contains("model weights"), "{bars:?}");
    }

    /// test_load_heartbeat_bars.py::TotalMovesMidLoad::test_off_a_terminal_a_raised_total_keeps_the_rate.
    #[test]
    fn off_a_terminal_a_raised_total_keeps_the_rate() {
        let _serial = serial();
        let total: i64 = 12 * G;
        let more: i64 = 14 * G;
        let log = temp_log("heartbeat_raised_total.log");
        std::fs::write(&log, "").unwrap();
        let (out, sink) = MemOut::new(false);
        let (t, done) = narrate(&log, Box::new(out));
        append(&log, &format!("basalt load: total {total}\n"));
        for i in 1..=6i64 {
            append(&log, &format!("basalt load: weights {} {total}\n", G * i));
            std::thread::sleep(Duration::from_millis(300));
        }
        append(&log, &format!("basalt load: total {more}\n"));
        for i in 7..=14i64 {
            append(&log, &format!("basalt load: weights {} {more}\n", G * i));
            std::thread::sleep(Duration::from_millis(300));
        }
        done.set();
        t.join().unwrap();
        let cap = text(&sink);
        let past: Vec<String> = weights_rows(&cap)
            .into_iter()
            .filter(|l| l.contains("/14.0 GiB"))
            .collect();
        assert!(!past.is_empty(), "{cap}");
        let rate_re = Regex::new(r"(\d+) MB/s").unwrap();
        for l in &past {
            assert!(rate_re.is_match(l), "{l} vs {cap}");
        }
        let _ = std::fs::remove_file(&log);
    }
}