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


/// The LoadBars tests: mirrors of `test_load_progress.py`'s LoadBars cases (the `LoadProgress`
/// class's bar tests). The narrate_start tests follow with the narrator.

/// The narrate_start tests: mirrors of `test_load_progress.py`'s narrator cases (the ones that
/// exercise the narrator rather than the pure parsers) and all of `test_load_heartbeat_bars.py`.

#[cfg(test)]
#[path = "../test/test_progress.rs"]
mod tests;
