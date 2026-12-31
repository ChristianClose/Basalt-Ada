//! Recent server and engine output for GET /api/logs.
//!
//! Mirrors `serve/util/logbuf.py`. This module ports the `LogBuffer` ring — the thread-safe,
//! level-tagged line buffer the logs endpoint pages through — plus `TeeStream` (tee stdout/stderr
//! into the buffer) and `ColorStream`/`wrap` (terminal severity colouring, which leans on
//! `crate::console` and `crate::loglevel`). `tail_file` (follow a log file) lands with its own slice.
//!
//! A line's level is read from its marker by `crate::loglevel`'s `LevelReader`, kept per source (a
//! Python traceback spans lines), and a `[server] ` prefix is dropped after that.
#![allow(dead_code)] // TODO(p4-ops): the /api/logs endpoint (api/logs.py) is the consumer; it lands with p4-ops.

use std::collections::{HashMap, VecDeque};
use std::io::Read;
use std::sync::{Arc, LazyLock, Mutex};

use regex::Regex;
use tokio::sync::Semaphore;

/// The ring's default size. Python's `CAPACITY`.
pub const CAPACITY: usize = 2000;
/// The longest line kept, in characters. Python's `MAX_LINE`.
pub const MAX_LINE: usize = 2000;
/// The prefix the server puts on its own lines. Python's `SERVER_PREFIX`.
pub const SERVER_PREFIX: &str = "[server] ";
/// How many concurrent log streams the ring admits. Python's `clients = BoundedSemaphore(8)`.
pub const LOG_STREAM_SLOTS: usize = 8;

/// An ANSI escape sequence: a CSI (`ESC [ ... final`), an OSC (`ESC ] ... ST`) or a two-byte Fe escape.
/// Python's `ANSI`.
static ANSI: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])").unwrap()
});

/// One buffered log line. Python stores a dict with the keys id, t, src, lvl, msg.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct LogLine {
    /// Rising id, unique across the whole run.
    pub id: i64,
    /// Seconds since the epoch, rounded to 3 decimals.
    pub t: f64,
    /// The source name ("srv", "eng").
    pub src: String,
    /// The level read from the line's marker: INFO, WARN or ERR.
    pub lvl: &'static str,
    /// The message, ANSI-free and right-trimmed, with a `[server] ` prefix dropped.
    pub msg: String,
}

/// One `snapshot` page. Python returns a dict.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Snapshot {
    /// The lines requested.
    pub lines: Vec<LogLine>,
    /// The buffer's newest id.
    pub last: i64,
    /// The cursor to pass as `after` next.
    pub next: i64,
    /// This buffer's instance id.
    pub instance_id: String,
    /// True when the caller's cursor or instance says the server restarted.
    pub reset: bool,
    /// True when lines the caller asked for have already fallen off the ring.
    pub dropped: bool,
}

struct BufferInner {
    lines: VecDeque<LogLine>,
    last: i64,
    readers: HashMap<String, crate::loglevel::LevelReader>,
    capacity: usize,
}

/// A thread-safe ring of the last `capacity` lines with rising ids. Python's `LogBuffer`.
pub struct LogBuffer {
    inner: Mutex<BufferInner>,
    instance_id: String,
    /// The concurrent-stream slots. Python's `clients = BoundedSemaphore(8)`. Held in an `Arc`
    /// because `try_acquire_owned` consumes one, which the permit keeps alive.
    clients: Arc<Semaphore>,
    /// Wakes `/api/logs/stream` tasks immediately whenever new lines arrive (versioned watch
    /// prevents lost wakeups between snapshot and await).
    wake_tx: tokio::sync::watch::Sender<i64>,
}

impl LogBuffer {
    /// An empty buffer at the default capacity.
    pub fn new() -> Self {
        Self::with_capacity(CAPACITY)
    }

    /// An empty buffer holding at most `capacity` lines.
    pub fn with_capacity(capacity: usize) -> Self {
        let (wake_tx, _) = tokio::sync::watch::channel(0i64);
        Self {
            inner: Mutex::new(BufferInner {
                lines: VecDeque::new(),
                last: 0,
                readers: HashMap::new(),
                capacity,
            }),
            instance_id: uuid::Uuid::new_v4().simple().to_string(),
            clients: Arc::new(Semaphore::new(LOG_STREAM_SLOTS)),
            wake_tx,
        }
    }

    /// A watch receiver that advances whenever [`LogBuffer::add`] appends lines.
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<i64> {
        self.wake_tx.subscribe()
    }

    /// Take one of the ring's stream slots, or `None` when all [`LOG_STREAM_SLOTS`] are busy. Python's
    /// `logs.clients.acquire(blocking=False)`. Dropping the permit frees the slot.
    pub fn try_acquire_client(&self) -> Option<tokio::sync::OwnedSemaphorePermit> {
        self.clients.clone().try_acquire_owned().ok()
    }

    /// Add each non-empty line of `text` (ANSI codes removed, long lines cut) from source `src`. A line's
    /// level is read from its marker; a `[server] ` prefix is dropped after that. Python's `LogBuffer.add`.
    pub fn add(&self, src: &str, text: &str) {
        let now = round3(now_secs());
        let cleaned = ANSI.replace_all(text, "");
        let mut added = false;
        let last = {
            let mut inner = self.inner.lock().unwrap();
            for raw in cleaned.split('\n') {
                let msg = take_chars(raw.trim_end(), MAX_LINE);
                if msg.trim().is_empty() {
                    continue;
                }
                let lvl = inner.readers.entry(src.to_string()).or_default().read(msg);
                inner.last += 1;
                let id = inner.last;
                if inner.lines.len() == inner.capacity {
                    inner.lines.pop_front();
                }
                inner.lines.push_back(LogLine {
                    id,
                    t: now,
                    src: src.to_string(),
                    lvl,
                    msg: msg.strip_prefix(SERVER_PREFIX).unwrap_or(msg).to_string(),
                });
                added = true;
            }
            inner.last
        };
        if added {
            let _ = self.wake_tx.send(last);
        }
    }

    /// The newest `limit` lines above `after_id`, oldest first, and the newest id. Python's `LogBuffer.since`.
    pub fn since(&self, after_id: i64, limit: usize) -> (Vec<LogLine>, i64) {
        let inner = self.inner.lock().unwrap();
        let last = inner.last;
        if limit == 0 {
            return (Vec::new(), last);
        }
        let fresh_count = inner.lines.iter().filter(|x| x.id > after_id).count();
        let skip = fresh_count.saturating_sub(limit);
        let result = inner
            .lines
            .iter()
            .filter(|x| x.id > after_id)
            .skip(skip)
            .cloned()
            .collect();
        (result, last)
    }

    /// A stream cursor: page forward without skipping lines; detect restarts and ring overflow. Python's
    /// `LogBuffer.snapshot`.
    pub fn snapshot(&self, after: Option<i64>, limit: usize, instance: Option<&str>) -> Snapshot {
        let inner = self.inner.lock().unwrap();
        let mut after = after;
        let reset = instance.map_or(false, |inst| inst != self.instance_id)
            || after.map_or(false, |a| a > inner.last);
        if reset {
            after = None;
        }
        let dropped = after.map_or(false, |a| {
            inner
                .lines
                .front()
                .map_or(false, |first| a < first.id - 1)
        });
        let lines: Vec<LogLine> = match after {
            None => {
                let start = inner.lines.len().saturating_sub(limit);
                inner.lines.iter().skip(start).cloned().collect()
            }
            Some(a) => inner.lines.iter().filter(|x| x.id > a).take(limit).cloned().collect(),
        };
        let next = lines.last().map_or(inner.last, |x| x.id);
        Snapshot {
            lines,
            last: inner.last,
            next,
            instance_id: self.instance_id.clone(),
            reset,
            dropped,
        }
    }
}

impl Default for LogBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// The output stream [`TeeStream`] and [`ColorStream`] wrap: a terminal (stdout/stderr), or a test
/// collector. Python's `stream` objects (`sys.stdout`, a `Tty`, an `io.StringIO`). `Send` so a tee can
/// forward from a background thread (Python has no such constraint; this is the Rust adaptation).
pub trait OutStream: Send {
    /// Write `text` to the stream. Python's `stream.write(text)`.
    fn write_str(&mut self, text: &str);
    /// Flush the stream. Python's `stream.flush()`.
    fn flush(&mut self);
    /// Whether the stream is a terminal. Python's `stream.isatty()`.
    fn is_tty(&self) -> bool;
}

/// A boxed stream is itself a stream, so [`wrap`]'s `Box<dyn OutStream>` can feed a [`TeeStream`].
impl<W: OutStream + ?Sized> OutStream for Box<W> {
    fn write_str(&mut self, text: &str) {
        (**self).write_str(text)
    }
    fn flush(&mut self) {
        (**self).flush()
    }
    fn is_tty(&self) -> bool {
        (**self).is_tty()
    }
}

/// Wraps a stream: passes everything through and adds each complete line to the buffer as `src`.
/// Python's `TeeStream`.
pub struct TeeStream<W: OutStream> {
    stream: W,
    buffer: Arc<LogBuffer>,
    src: String,
    partial: String,
}

impl<W: OutStream> TeeStream<W> {
    /// A tee over `stream` that buffers complete lines into `buffer` under the source name `src`.
    pub fn new(stream: W, buffer: Arc<LogBuffer>, src: &str) -> Self {
        Self {
            stream,
            buffer,
            src: src.to_string(),
            partial: String::new(),
        }
    }

    /// Write `text` through to the stream and buffer its complete lines. Python's `TeeStream.write`.
    pub fn write(&mut self, text: &str) {
        self.stream.write_str(text);
        self.partial.push_str(text);
        let mut pieces: Vec<String> = self.partial.split('\n').map(|s| s.to_string()).collect();
        // The last piece is the incomplete tail; everything before it is a complete line.
        self.partial = pieces.pop().unwrap_or_default();
        for line in pieces {
            self.buffer.add(&self.src, &line);
        }
    }
}

impl<W: OutStream> OutStream for TeeStream<W> {
    fn write_str(&mut self, text: &str) {
        self.write(text);
    }
    fn flush(&mut self) {
        self.stream.flush();
    }
    fn is_tty(&self) -> bool {
        self.stream.is_tty()
    }
}

/// Wraps a terminal stream: colors severity lines (warnings yellow, errors red, including the indented
/// lines of an engine error report) and styles `[server] ` lines by their shape. Text that moves the
/// cursor (escape codes, carriage returns) passes through at once so in-place redraws keep working.
/// Python's `ColorStream`.
pub struct ColorStream<W: OutStream> {
    stream: W,
    partial: String,
    reader: crate::loglevel::LevelReader,
    in_err_block: bool,
    colors: &'static crate::console::Palette,
}

impl<W: OutStream> ColorStream<W> {
    /// A color stream over `stream`, colored by the terminal's palette (`COLORTERM`).
    pub fn new(stream: W) -> Self {
        Self::with_palette(stream, crate::console::palette())
    }

    /// A color stream over `stream` with an explicit palette — the testable seam, since `palette()`
    /// reads `COLORTERM` from the environment.
    pub fn with_palette(stream: W, colors: &'static crate::console::Palette) -> Self {
        Self {
            stream,
            partial: String::new(),
            reader: crate::loglevel::LevelReader::new(),
            in_err_block: false,
            colors,
        }
    }

    /// Color one line: severity colours (errors red, warnings yellow, including the indented lines of an
    /// engine error report) and `[server] ` lines styled by their shape. A line whose writer chose the
    /// colour (it carries an escape) passes through. Python's `ColorStream.paint`.
    pub fn paint(&mut self, line: &str) -> String {
        let prefix = if line.starts_with("\x1b[2K") { "\x1b[2K" } else { "" };
        let body = &line[prefix.len()..];
        let plain = ANSI.replace_all(body, "");
        let mut lvl = self.reader.read(&plain);
        if lvl == crate::loglevel::ERR {
            self.in_err_block = true;
        } else if self.in_err_block
            && (plain.starts_with("  ") || plain.starts_with('\t'))
            && !plain.trim().is_empty()
        {
            lvl = crate::loglevel::ERR;
        } else {
            self.in_err_block = false;
        }
        if body.contains('\x1b') {
            // its writer chose the color
            return line.to_string();
        }
        if lvl == crate::loglevel::ERR || lvl == crate::loglevel::WARN {
            let color = if lvl == crate::loglevel::ERR {
                self.colors.err
            } else {
                self.colors.warn
            };
            format!("{prefix}{color}{body}{}", crate::console::RESET)
        } else {
            format!(
                "{prefix}{}",
                crate::console::style_line(body, self.colors, !prefix.is_empty())
            )
        }
    }

    /// Write `text`, coloring complete lines; a redraw in progress (the tail carries an escape or a
    /// carriage return) is passed through at once. Python's `ColorStream.write`.
    pub fn write(&mut self, text: &str) {
        let mut combined = std::mem::take(&mut self.partial);
        combined.push_str(text);
        let pieces: Vec<&str> = combined.split('\n').collect();
        let (rest, done) = pieces.split_last().unwrap();
        self.partial = String::new();
        let out = if rest.contains('\x1b') || rest.contains('\r') {
            // a redraw in progress: no waiting for its newline — paint the complete lines, pass the tail through
            let mut parts: Vec<String> = done.iter().map(|l| self.paint(l)).collect();
            parts.push((*rest).to_string());
            parts.join("\n")
        } else {
            self.partial = (*rest).to_string();
            done.iter()
                .map(|l| format!("{}\n", self.paint(l)))
                .collect::<String>()
        };
        if !out.is_empty() {
            self.stream.write_str(&out);
        }
    }

    /// Flush the partial tail, then the stream. Python's `ColorStream.flush`.
    pub fn flush(&mut self) {
        if !self.partial.is_empty() {
            let tail = std::mem::take(&mut self.partial);
            self.stream.write_str(&tail);
        }
        self.stream.flush();
    }
}

impl<W: OutStream> OutStream for ColorStream<W> {
    fn write_str(&mut self, text: &str) {
        self.write(text);
    }
    fn flush(&mut self) {
        self.flush();
    }
    fn is_tty(&self) -> bool {
        self.stream.is_tty()
    }
}

/// Wrap `stream` for colored output: a [`ColorStream`] when the terminal wants color, the stream itself
/// otherwise (off a terminal, or `NO_COLOR` / `TERM=dumb`). Python's `ColorStream.wrap`.
pub fn wrap(stream: impl OutStream + 'static) -> Box<dyn OutStream> {
    let colored = crate::console::color_on(stream.is_tty());
    if colored {
        Box::new(ColorStream::new(stream))
    } else {
        Box::new(stream)
    }
}

/// An [`OutStream`] over a raw file descriptor: writes go to that fd and `is_tty` asks it. The terminal
/// side of the server's stdout/stderr tee — a duplicate of the real stream, so the pump can keep
/// forwarding to it after the fd itself has been pointed at a pipe.
#[cfg(unix)]
struct TerminalOutStream { file: std::fs::File, fd: libc::c_int }
#[cfg(unix)]
impl TerminalOutStream {
    fn from_raw(fd: libc::c_int) -> Self {
        use std::os::unix::io::FromRawFd;
        Self { file: unsafe { std::fs::File::from_raw_fd(fd) }, fd }
    }
}
#[cfg(unix)]
impl OutStream for TerminalOutStream {
    fn write_str(&mut self, text: &str) {
        use std::io::Write;
        let _ = self.file.write_all(text.as_bytes());
    }
    fn flush(&mut self) {
        use std::io::Write;
        let _ = self.file.flush();
    }
    fn is_tty(&self) -> bool {
        unsafe { libc::isatty(self.fd) == 1 }
    }
}

/// Read from `source`, writing each chunk through `tee` until EOF, then flush it. The pump behind the
/// server's stdout/stderr tee: the server's own output, coloured and buffered into the ring line by
/// line, exactly as Python's `TeeStream` does.
#[cfg(unix)]
fn drain_into<W: OutStream>(mut source: impl Read, tee: &mut TeeStream<W>) {
    let mut buf = [0u8; 4096];
    loop {
        match source.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let text = String::from_utf8_lossy(&buf[..n]);
                tee.write(&text);
            }
            Err(_) => break,
        }
    }
    tee.flush();
}

/// Redirect one standard stream (`fd` 1 or 2) into `buffer` under the source name `src`: the fd is
/// duplicated and turned into a pipe, and a background thread forwards everything written to it to the
/// real stream while buffering its complete lines. Python's
/// `sys.stdout = TeeStream(ColorStream.wrap(sys.stdout), logs, "srv")`.
#[cfg(unix)]
fn tee_stream_fd(fd: libc::c_int, buffer: Arc<LogBuffer>, src: &'static str) {
    use std::os::unix::io::FromRawFd;
    // Keep the real stream, then point `fd` at a pipe the pump thread reads from.
    let real = unsafe { libc::dup(fd) };
    if real < 0 {
        return;
    }
    let mut fds = [0 as libc::c_int; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        unsafe { libc::close(real) };
        return;
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);
    if unsafe { libc::dup2(write_fd, fd) } < 0 {
        unsafe {
            libc::close(real);
            libc::close(read_fd);
            libc::close(write_fd);
        }
        return;
    }
    unsafe { libc::close(write_fd) }; // `fd` now holds the write end; this copy is surplus
    let source = unsafe { std::fs::File::from_raw_fd(read_fd) };
    let colored = wrap(TerminalOutStream::from_raw(real)); // ColorStream on a terminal, plain off one
    std::thread::spawn(move || {
        let mut tee = TeeStream::new(colored, buffer, src);
        drain_into(source, &mut tee);
    });
}

/// Tee the server's own stdout and stderr into `buffer` under "srv", so its lines reach the logs
/// endpoint the way Python's `TeeStream` wrap does. Best-effort: a stream that cannot be redirected
/// simply stays as it is.
#[cfg(unix)]
pub fn install_srv_tee(buffer: Arc<LogBuffer>) {
    tee_stream_fd(1, Arc::clone(&buffer), "srv");
    tee_stream_fd(2, Arc::clone(&buffer), "srv");
}

#[cfg(not(unix))]
pub fn install_srv_tee(_buffer: Arc<LogBuffer>) {}

/// Follow a file from its end, adding complete lines to the buffer; waits for a missing file and rereads
/// a shrunk one from the start. Runs until `stop` is set. Python's `tail_file`.
///
/// `on_line` receives each complete line and the byte offset just past its newline; a `skip` that returns
/// true omits the line from the buffer and from `on_line`. Python's `on_line`/`skip` are optional; pass
/// no-op closures here.
pub fn tail_file(
    buffer: &LogBuffer,
    path: &std::path::Path,
    src: &str,
    poll: std::time::Duration,
    stop: &std::sync::atomic::AtomicBool,
    mut on_line: impl FnMut(&str, usize),
    mut skip: impl FnMut(&str) -> bool,
) {
    use std::io::{Read, Seek, SeekFrom};
    use std::sync::atomic::Ordering;
    let mut pos: u64 = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut partial: Vec<u8> = Vec::new();
    while !stop.load(Ordering::Relaxed) {
        let mut worked = false;
        if let Ok(meta) = std::fs::metadata(path) {
            let size = meta.len();
            if size < pos {
                // The file shrank (or was replaced): reread it from the start.
                pos = 0;
                partial.clear();
            }
            if size > pos {
                let want = std::cmp::min(size - pos, 1 << 20) as usize;
                if let Ok(mut file) = std::fs::File::open(path) {
                    let _ = file.seek(SeekFrom::Start(pos));
                    let mut data = vec![0u8; want];
                    let mut got = 0;
                    while got < want {
                        match file.read(&mut data[got..]) {
                            Ok(0) => break,
                            Ok(k) => got += k,
                            Err(_) => break,
                        }
                    }
                    data.truncate(got);
                    let mut line_end = pos as i64 - partial.len() as i64;
                    pos += data.len() as u64;
                    let mut combined = std::mem::take(&mut partial);
                    combined.extend_from_slice(&data);
                    // Complete lines are every piece but the last; the last is the incomplete tail.
                    let pieces: Vec<Vec<u8>> =
                        combined.split(|b| *b == b'\n').map(|s| s.to_vec()).collect();
                    partial = pieces.last().cloned().unwrap_or_default();
                    for line in &pieces[..pieces.len().saturating_sub(1)] {
                        line_end += line.len() as i64 + 1;
                        // Strip trailing carriage returns, then decode lossily (Python's
                        // `line.rstrip(b"\r").decode("utf-8", "replace")`).
                        let end = line.iter().rposition(|&b| b != b'\r').map_or(0, |i| i + 1);
                        let text = String::from_utf8_lossy(&line[..end]).into_owned();
                        if skip(&text) {
                            continue;
                        }
                        buffer.add(src, &text);
                        on_line(&text, line_end as usize);
                    }
                    worked = true;
                }
            }
        }
        if !worked {
            std::thread::sleep(poll);
        }
    }
}

/// Seconds since the epoch as a float. Python's `time.time()`.
fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Round to 3 decimals. Python's `round(x, 3)`.
fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// The first `n` characters of `s` (Python's `s[:n]`).
fn take_chars(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

#[cfg(test)]
#[path = "../test/test_logbuf.rs"]
mod tests;
