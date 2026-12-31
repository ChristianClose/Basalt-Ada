#[allow(unused_imports)]
use super::*;

// ---------------------------------------------------------------------------
// The narrator: server_line and narrate_start (Python's `_active`, `server_line`,
// `narrate_start`).
// ---------------------------------------------------------------------------

/// The bars on screen during a start. Python's `_active`.
pub(super) static ACTIVE: Mutex<Option<Arc<LoadBars>>> = Mutex::new(None);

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
pub(super) fn active() -> Option<Arc<LoadBars>> {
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
    pub(super) flag: Mutex<bool>,
    pub(super) cv: Condvar,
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
pub(super) struct Winsize {
    pub(super) ws_row: u16,
    pub(super) ws_col: u16,
    pub(super) ws_xpixel: u16,
    pub(super) ws_ypixel: u16,
}

extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, arg: *mut Winsize) -> c_int;
}

/// `TIOCGWINSZ` of the Linux ioctl: the terminal size of a file descriptor.
pub(super) const TIOCGWINSZ: c_ulong = 0x5413;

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
        #[cfg(unix)]
        {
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
        #[cfg(not(unix))]
        {
            None
        }
    }
}

/// s the narrator waits on the done signal between log reads. Python's `done.wait(0.05)`.
pub(super) const POLL_S: f64 = 0.05;
/// s: the idle "starting" heartbeat and the busy row prints, by default. Python's `narrate_start`'s
/// `heartbeat=20.0`.
pub(super) const HEARTBEAT_S: f64 = 20.0;

/// Show load progress and warnings from the engine log, with a heartbeat while idle: Python's
/// `narrate_start`. Its keyword arguments are the builder's methods; [`Narrator::run`] is the
/// thread body.
pub struct Narrator {
    pub(super) log_path: PathBuf,
    pub(super) offset: i64,
    pub(super) heartbeat: f64,
    pub(super) out: Option<Box<dyn Out>>,
    pub(super) gpus: Vec<i64>,
    pub(super) on_progress: Option<Arc<dyn Fn((Option<i64>, f64)) + Send + Sync>>,
    pub(super) kv_rooms: Vec<(String, i64, i64)>,
    pub(super) kv_floors: Vec<(String, i64)>,
    pub(super) clock: Option<Arc<dyn Clock>>,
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
pub(super) fn read_chunk(log_path: &Path, pos: i64) -> Vec<u8> {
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
