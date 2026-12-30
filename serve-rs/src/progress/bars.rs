#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// LoadBars: the load's progress bar (Python's `LoadBars`).
// ---------------------------------------------------------------------------

/// The bar's width. Python's `LoadBars.WIDTH`.
pub const WIDTH: usize = 24;
/// The weights' row label. Python's `LoadBars.LABEL`.
pub(super) const LABEL: &str = "loading model weights";
/// s without new bytes: the stretch of movement ended. Python's `LoadBars.STILL`.
pub(super) const STILL: f64 = 1.0;
/// s floor of the window a moving row's rate covers. Python's `LoadBars.WINDOW`.
pub(super) const WINDOW: f64 = 1.0;
/// s: a shorter span gives no rate. Python's `LoadBars.MIN_SPAN`.
pub(super) const MIN_SPAN: f64 = 0.5;
/// x the row's line interval: past it the row stood still. Python's `LoadBars.STALL`.
pub(super) const STALL: f64 = 2.0;
/// Decay of the row's line interval: a maximum that forgets, so clustered lines never collapse the
/// row's spacing. Python's `LoadBars.CADENCE_KEEP`.
pub(super) const CADENCE_KEEP: f64 = 0.9;
/// The bytes of a GiB.
pub(super) const GIB: f64 = (1i64 << 30) as f64;

/// Python's `round()`: half to even. Rust's `f64::round` is half away from zero.
pub(super) fn py_round(x: f64) -> f64 {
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
pub(super) fn ljust(s: &str, width: usize) -> String {
    let mut out = s.to_string();
    for _ in s.chars().count()..width {
        out.push(' ');
    }
    out
}

/// Python's `str.rjust`: the string padded to `width` characters.
pub(super) fn rjust(s: &str, width: usize) -> String {
    let mut out = String::new();
    for _ in s.chars().count()..width {
        out.push(' ');
    }
    out.push_str(s);
    out
}

/// `done / total` in GiB to a tenth, the way `_part` prints it. Python's `LoadBars._part`.
pub(super) fn part(done: i64, total: i64) -> String {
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
pub(super) static BOOT: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);

/// One destination's share of the engine's plan. Python's `shares` dict entries.
#[derive(Clone, Copy, Default)]
pub(super) struct Share {
    pub(super) done: i64,
    pub(super) total: i64,
    pub(super) reported: bool,
}

/// One row's state. Python's `rows` dict entries: moves: (time, bytes) read while moving, the
/// window the rate covers; phase: where the row's current stretch of movement began; moved: when
/// its bytes last changed; cadence: the row's line interval (a maximum that forgets: clustered
/// reads never collapse it), so its own read-out spacing decides when it stopped.
#[derive(Clone, Default)]
pub(super) struct Row {
    pub(super) have: i64,
    pub(super) plan: i64,
    pub(super) start: Option<u64>,
    pub(super) moves: VecDeque<(f64, i64)>,
    pub(super) phase: Option<(f64, i64)>,
    pub(super) moved: Option<f64>,
    pub(super) cadence: Option<f64>,
}

/// The bars' state, guarded by one lock: the narrator and a thread printing a server line share
/// the screen (Python's `threading.RLock`).
pub(super) struct Bars {
    pub(super) out: Box<dyn Out>,
    /// CUDA ordinal -> nvidia-smi number.
    pub(super) gpus: Vec<i64>,
    pub(super) tty: bool,
    /// Announced total bytes (0: none).
    pub(super) total: i64,
    /// Where the engine places now: `cuda<N>`, `ram` or none.
    pub(super) into: String,
    /// The longest stage: the label's width.
    pub(super) into_pad: usize,
    /// Destination -> share: the plan's split, in announcement order.
    pub(super) shares: IndexMap<String, Share>,
    /// Target -> row, in first-read order.
    pub(super) rows: IndexMap<String, Row>,
    /// Bytes each row showed at the previous busy heartbeat.
    pub(super) beat_seen: Vec<(String, i64)>,
    /// When the previous busy heartbeat fired.
    pub(super) beat_t: Option<f64>,
    /// Rows begun.
    pub(super) started: u64,
    pub(super) t0: Option<f64>,
    /// Lines of bars on screen.
    pub(super) drawn: usize,
    /// The rows on screen.
    pub(super) shown: Vec<String>,
    /// (target, bytes, tokens, kind): backed, not loaded.
    pub(super) kv: Vec<(String, i64, i64, String)>,
    /// Target: (more bytes, tokens), where the state grows.
    pub(super) kv_room: IndexMap<String, (i64, i64)>,
    /// Target: bytes a KV floor holds there from the start.
    pub(super) kv_floor: IndexMap<String, i64>,
    pub(super) clock: Arc<dyn Clock>,
}

/// The load's progress bar. Python's `LoadBars`.
pub struct LoadBars {
    pub(super) inner: Mutex<Bars>,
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

    pub(super) fn bars(&self) -> MutexGuard<'_, Bars> {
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
