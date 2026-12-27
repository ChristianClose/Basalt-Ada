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
}

impl LogBuffer {
    /// An empty buffer at the default capacity.
    pub fn new() -> Self {
        Self::with_capacity(CAPACITY)
    }

    /// An empty buffer holding at most `capacity` lines.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(BufferInner {
                lines: VecDeque::new(),
                last: 0,
                readers: HashMap::new(),
                capacity,
            }),
            instance_id: uuid::Uuid::new_v4().simple().to_string(),
            clients: Arc::new(Semaphore::new(LOG_STREAM_SLOTS)),
        }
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
        }
    }

    /// The newest `limit` lines above `after_id`, oldest first, and the newest id. Python's `LogBuffer.since`.
    pub fn since(&self, after_id: i64, limit: usize) -> (Vec<LogLine>, i64) {
        let inner = self.inner.lock().unwrap();
        let fresh: Vec<LogLine> = inner.lines.iter().filter(|x| x.id > after_id).cloned().collect();
        let last = inner.last;
        let result = if limit > 0 {
            let start = fresh.len().saturating_sub(limit);
            fresh[start..].to_vec()
        } else {
            vec![]
        };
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
struct TerminalOutStream {
    file: std::fs::File,
    fd: libc::c_int,
}

impl TerminalOutStream {
    /// Take ownership of `fd` (a duplicate of a real stream) as an output stream.
    fn from_raw(fd: libc::c_int) -> Self {
        use std::os::unix::io::FromRawFd;
        Self {
            file: unsafe { std::fs::File::from_raw_fd(fd) },
            fd,
        }
    }
}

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
pub fn install_srv_tee(buffer: Arc<LogBuffer>) {
    tee_stream_fd(1, Arc::clone(&buffer), "srv");
    tee_stream_fd(2, Arc::clone(&buffer), "srv");
}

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
mod tests {
    use super::*;
    use crate::loglevel::{ERR, INFO, WARN};
    use std::sync::Arc;

    /// The ring admits `LOG_STREAM_SLOTS` concurrent streams and refuses the next; a freed slot is
    /// reusable. Python's `BoundedSemaphore(8)` gate.
    #[test]
    fn the_ring_admits_eight_streams_and_no_ninth() {
        let logs = LogBuffer::with_capacity(4);
        let mut permits: Vec<tokio::sync::OwnedSemaphorePermit> = Vec::new();
        for _ in 0..LOG_STREAM_SLOTS {
            match logs.try_acquire_client() {
                Some(permit) => permits.push(permit),
                None => panic!("a stream slot must be free"),
            }
        }
        assert!(logs.try_acquire_client().is_none(), "the ninth stream must be refused");
        assert!(logs.try_acquire_client().is_none(), "still refused while eight are held");
        drop(permits.pop());
        assert!(logs.try_acquire_client().is_some(), "a freed slot must be reusable");
    }

    /// A snapshot serialises with Python's snapshot-dict keys (lines, last, next, instance_id, reset,
    /// dropped) — the `data:` payload of an `event: logs` frame.
    #[test]
    fn a_snapshot_serialises_with_the_stream_keys() {
        let logs = LogBuffer::with_capacity(8);
        logs.add("srv", "hello");
        let value = serde_json::to_value(logs.snapshot(None, 500, None)).expect("a snapshot serialises");
        for key in ["lines", "last", "next", "instance_id", "reset", "dropped"] {
            assert!(value.get(key).is_some(), "the snapshot must carry {key}");
        }
        assert_eq!(value["instance_id"].as_str(), Some(logs.instance_id.as_str()));
        assert_eq!(value["next"].as_i64(), Some(1));
        assert_eq!(value["lines"][0]["msg"].as_str(), Some("hello"));
    }

    fn ids(lines: &[LogLine]) -> Vec<i64> {
        lines.iter().map(|x| x.id).collect()
    }

    fn msgs(lines: &[LogLine]) -> Vec<&str> {
        lines.iter().map(|x| x.msg.as_str()).collect()
    }

    #[test]
    fn the_buffer_reads_markers_and_keeps_traceback_state_per_source() {
        let b = LogBuffer::new();
        b.add("eng", "basalt generate: error: no GPU\nbasalt generate: no error here\nFATAL: not a marker");
        b.add("srv", "Traceback (most recent call last):");
        b.add("eng", "basalt load: cuda0 1 2");
        b.add("srv", "  File \"a.py\", line 1\nOSError: x\n[server] warning: low RAM");
        let (lines, _) = b.since(0, 500);
        let got: Vec<(&str, &str)> = lines.iter().map(|x| (x.lvl, x.msg.as_str())).collect();
        assert_eq!(
            got,
            vec![
                (ERR, "basalt generate: error: no GPU"),
                (INFO, "basalt generate: no error here"),
                (INFO, "FATAL: not a marker"),
                (ERR, "Traceback (most recent call last):"),
                (INFO, "basalt load: cuda0 1 2"),
                (ERR, "  File \"a.py\", line 1"),
                (ERR, "OSError: x"),
                (WARN, "warning: low RAM"),
            ]
        );
    }

    #[test]
    fn a_startup_block_warning_reads_as_a_warning() {
        let b = LogBuffer::new();
        b.add(
            "srv",
            "[server] warning  no api key, open to the network\n[server] warnings=0 ok\n[server] error: x",
        );
        let (lines, _) = b.since(0, 500);
        let got: Vec<(&str, &str)> = lines.iter().map(|x| (x.lvl, x.msg.as_str())).collect();
        assert_eq!(
            got,
            vec![
                (WARN, "warning  no api key, open to the network"),
                (INFO, "warnings=0 ok"),
                (ERR, "error: x"),
            ]
        );
    }

    #[test]
    fn stream_pages_without_skipping_and_reports_overflow() {
        let b = LogBuffer::with_capacity(4);
        for i in 0..6 {
            b.add("srv", &i.to_string());
        }
        let first = b.snapshot(Some(0), 2, None);
        assert!(first.dropped);
        assert_eq!(ids(&first.lines), vec![3, 4]);
        assert_eq!((first.next, first.last), (4, 6));
        let second = b.snapshot(Some(first.next), 2, Some(first.instance_id.as_str()));
        assert!(!second.dropped);
        assert_eq!(ids(&second.lines), vec![5, 6]);
        let tail = b.snapshot(None, 2, None);
        assert_eq!(ids(&tail.lines), vec![5, 6]);
    }

    #[test]
    fn stream_restart_detected_even_after_ids_catch_up() {
        let b = LogBuffer::new();
        for i in 0..10 {
            b.add("srv", &i.to_string());
        }
        let data = b.snapshot(Some(2), 3, Some("previous-server"));
        assert!(data.reset);
        assert_eq!(ids(&data.lines), vec![8, 9, 10]);
        assert!(b.snapshot(Some(99), 3, None).reset);
    }

    #[test]
    fn ids_lines_and_fields() {
        let b = LogBuffer::new();
        b.add("srv", "one\ntwo\n\n   \nthree");
        let (lines, last) = b.since(0, 500);
        assert_eq!(msgs(&lines), vec!["one", "two", "three"]);
        assert_eq!(ids(&lines), vec![1, 2, 3]);
        assert_eq!(last, 3);
        let first = &lines[0];
        assert_eq!((first.src.as_str(), first.lvl), ("srv", INFO));
        // t is a float already rounded to 3 decimals.
        assert_eq!(round3(first.t), first.t);
        let (again, _) = b.since(0, 500);
        assert_eq!(again[0], *first);
    }

    #[test]
    fn after_and_limit() {
        let b = LogBuffer::new();
        for i in 0..10 {
            b.add("eng", &format!("line {i}"));
        }
        let (lines, last) = b.since(7, 500);
        assert_eq!(ids(&lines), vec![8, 9, 10]);
        assert_eq!(last, 10);
        let (lines, last) = b.since(10, 500);
        assert!(lines.is_empty());
        assert_eq!(last, 10);
        let (lines, last) = b.since(0, 4);
        assert_eq!(ids(&lines), vec![7, 8, 9, 10]);
        assert_eq!(last, 10);
        let (lines, last) = LogBuffer::new().since(0, 500);
        assert!(lines.is_empty());
        assert_eq!(last, 0);
    }

    #[test]
    fn ansi_is_removed_and_long_lines_cut() {
        let b = LogBuffer::new();
        b.add("eng", "\x1b[31mred\x1b[0m and \x1b[1;32mgreen\x1b[0m");
        b.add("eng", &"x".repeat(MAX_LINE + 50));
        let (lines, _) = b.since(0, 500);
        assert_eq!(lines[0].msg, "red and green");
        assert_eq!(lines[1].msg.chars().count(), MAX_LINE);
    }

    #[test]
    fn a_ring() {
        let b = LogBuffer::new();
        for i in 0..CAPACITY + 5 {
            b.add("srv", &format!("n{i}"));
        }
        let (lines, last) = b.since(0, CAPACITY * 2);
        assert_eq!((lines.len(), last), (CAPACITY, (CAPACITY + 5) as i64));
        assert_eq!(lines[0].id, 6);
    }

    #[test]
    fn threads_get_distinct_ids() {
        let b = Arc::new(LogBuffer::new());
        let mut handles = Vec::new();
        for _ in 0..8 {
            let b = Arc::clone(&b);
            handles.push(std::thread::spawn(move || {
                for _ in 0..100 {
                    b.add("srv", "x");
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let (lines, _) = b.since(0, 1000);
        assert_eq!(ids(&lines), (1..=800).collect::<Vec<i64>>());
    }

    /// A test [`OutStream`]: collects everything written to it and reports whether it is a terminal.
    #[derive(Clone)]
    struct Collect {
        buf: Arc<Mutex<String>>,
        tty: bool,
    }

    impl Collect {
        fn new(tty: bool) -> Self {
            Self {
                buf: Arc::new(Mutex::new(String::new())),
                tty,
            }
        }
        fn get(&self) -> String {
            self.buf.lock().unwrap().clone()
        }
    }

    impl OutStream for Collect {
        fn write_str(&mut self, text: &str) {
            self.buf.lock().unwrap().push_str(text);
        }
        fn flush(&mut self) {}
        fn is_tty(&self) -> bool {
            self.tty
        }
    }

    /// The tee passes everything through and buffers only the complete lines, under `src`.
    /// Mirrors `test_logbuf.py::Tee::test_the_stream_is_unchanged_and_whole_lines_are_kept`.
    #[test]
    fn tee_passes_through_and_buffers_whole_lines() {
        let out = Collect::new(false);
        let b = Arc::new(LogBuffer::new());
        let mut tee = TeeStream::new(out.clone(), Arc::clone(&b), "srv");
        tee.write("[server] model unloaded\n");
        tee.write("part");
        tee.write("ial\nnext: failed\n");
        let (lines, _) = b.since(0, 500);
        let got: Vec<(&str, &str, &str)> = lines
            .iter()
            .map(|x| (x.msg.as_str(), x.lvl, x.src.as_str()))
            .collect();
        assert_eq!(
            got,
            vec![
                ("model unloaded", INFO, "srv"),
                ("partial", INFO, "srv"),
                ("next: failed", INFO, "srv"),
            ]
        );
        assert_eq!(out.get(), "[server] model unloaded\npartial\nnext: failed\n");
    }

    /// A tee over a color stream logs the plain text and forwards the stream's terminal-ness.
    /// Mirrors `test_logbuf.py::Color::test_tee_logs_plain_text`.
    #[test]
    fn tee_logs_plain_text_and_forwards_is_tty() {
        let b = Arc::new(LogBuffer::new());
        let tty = Collect::new(true);
        let color = ColorStream::with_palette(tty, &crate::console::ANSI);
        let mut tee = TeeStream::new(color, Arc::clone(&b), "srv");
        tee.write("[server] warning: x\n");
        assert_eq!(b.since(0, 500).0[0].msg, "warning: x");
        assert!(tee.is_tty());
    }

    /// The fd tee's pump forwards every chunk to the stream and buffers the complete lines into the
    /// ring; a trailing partial line is forwarded but not logged. This is the server's own output tee.
    #[test]
    fn drain_forwards_and_buffers_complete_lines() {
        let buffer = Arc::new(LogBuffer::new());
        let out = Collect::new(false);
        let mut tee = TeeStream::new(out.clone(), Arc::clone(&buffer), "srv");
        drain_into(&b"loading model\nready\npartial tail"[..], &mut tee);
        let (lines, _) = buffer.since(0, 500);
        assert_eq!(msgs(&lines), vec!["loading model", "ready"]);
        assert!(lines.iter().all(|l| l.src == "srv"));
        assert_eq!(out.get(), "loading model\nready\npartial tail");
    }

    /// The fd plumbing end to end: `tee_stream_fd` turns a descriptor into a pipe and a background
    /// thread forwards what is written to it to the original descriptor while buffering the complete
    /// lines into the ring. A pipe stands in for fd 1/2 so the test harness is undisturbed.
    #[test]
    fn tee_stream_fd_forwards_to_the_real_descriptor_and_buffers() {
        use std::io::{Read, Write};
        use std::os::unix::io::FromRawFd;
        let mut pipe_a = [0 as libc::c_int; 2];
        assert_eq!(unsafe { libc::pipe2(pipe_a.as_mut_ptr(), libc::O_CLOEXEC) }, 0);
        let (read_a, write_a) = (pipe_a[0], pipe_a[1]);
        let buffer = Arc::new(LogBuffer::new());
        // Point `write_a` at the tee: what is written to it is forwarded to the original `write_a`
        // (pipe A's write end) and buffered into the ring.
        tee_stream_fd(write_a, Arc::clone(&buffer), "srv");
        let mut w = unsafe { std::fs::File::from_raw_fd(write_a) };
        w.write_all(b"hello tee\n").unwrap();
        // Reading pipe A back proves the forwarding reached the original descriptor.
        let mut r = unsafe { std::fs::File::from_raw_fd(read_a) };
        let msg = b"hello tee\n";
        let mut back = vec![0u8; msg.len()];
        let mut got = 0;
        while got < msg.len() {
            let n = r.read(&mut back[got..]).unwrap();
            assert!(n > 0, "the pump forwarded nothing");
            got += n;
        }
        assert_eq!(&back[..], msg);
        // The complete line reached the ring as "srv".
        let mut lines = Vec::new();
        for _ in 0..200 {
            lines = buffer.since(0, 10).0;
            if !lines.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(lines.len(), 1);
        assert_eq!(
            (lines[0].msg.as_str(), lines[0].src.as_str()),
            ("hello tee", "srv")
        );
        // Dropping `w` closes the write end so the pump sees EOF and finishes.
    }

    const COLOR_LINES: &str = "[server] warning: model 76.9 GiB\nbasalt generate: error: boom\n\
                               [server] error: refused Host 'x'\n[server] listening\n\
                               basalt serve: warning: low\nbasalt serve: no error here\n";

    /// Severity lines carry their colour; written a character at a time, only complete lines are emitted.
    /// Mirrors `test_logbuf.py::Color::test_terminal_colors_warning_error_refused`.
    #[test]
    fn terminal_colors_warning_error_refused() {
        let out = Collect::new(true);
        let mut stream = ColorStream::with_palette(out.clone(), &crate::console::ANSI);
        for ch in COLOR_LINES.chars() {
            let piece = ch.to_string();
            stream.write(&piece);
        }
        stream.flush();
        let (y, r, g, z) = ("\x1b[1;93m", "\x1b[1;91m", "\x1b[90m", "\x1b[0m");
        assert_eq!(
            out.get(),
            format!(
                "{y}[server] warning: model 76.9 GiB{z}\n\
                 {r}basalt generate: error: boom{z}\n\
                 {r}[server] error: refused Host 'x'{z}\n\
                 {g}[server]{z} listening\n\
                 {y}basalt serve: warning: low{z}\n\
                 basalt serve: no error here\n"
            )
        );
    }

    /// An error line starts a red block whose indented, non-error lines stay red; a plain line ends it.
    /// Mirrors the indented engine error report in `test_console_paint.py::ConsoleStyling`.
    #[test]
    fn an_indented_error_block_stays_red() {
        let out = Collect::new(true);
        let mut stream = ColorStream::with_palette(out.clone(), &crate::console::TRUECOLOR);
        let err = stream.paint("basalt serve: error: stall");
        assert!(err.starts_with(&crate::console::TRUECOLOR.err));
        let indented = stream.paint("  pool: 0 waiting");
        assert!(indented.starts_with(&crate::console::TRUECOLOR.err));
        let plain = stream.paint("basalt serve: info: fine");
        assert!(!plain.starts_with(&crate::console::TRUECOLOR.err));
    }

    /// A line whose writer chose the colour passes through; the repeated `[server] ` prefix is dimmed.
    /// Mirrors `test_logbuf.py::Color::test_the_repeated_prefix_is_dimmed_and_a_painted_line_is_left_alone`.
    #[test]
    fn a_painted_line_is_left_alone_and_the_prefix_is_dimmed() {
        let out = Collect::new(true);
        let mut stream = ColorStream::with_palette(out.clone(), &crate::console::ANSI);
        stream.write("[server] engine log: /tmp/e.log\n");
        stream.write("\x1b[31mbasalt serve: error: stall\x1b[0m\n");
        stream.write("\x1b[32m[server] s1 done  tg=20\x1b[0m\n");
        assert_eq!(
            out.get(),
            "\x1b[90m[server]\x1b[0m \x1b[1mengine log:\x1b[0m /tmp/e.log\n\
             \x1b[31mbasalt serve: error: stall\x1b[0m\n\
             \x1b[32m[server] s1 done  tg=20\x1b[0m\n"
        );
    }

    /// A redraw in progress (escape or carriage return) is passed through at once, not held for a newline.
    /// Mirrors `test_logbuf.py::Color::test_redraw_passes_through_at_once`.
    #[test]
    fn redraw_passes_through_at_once() {
        let out = Collect::new(true);
        let mut stream = ColorStream::with_palette(out.clone(), &crate::console::ANSI);
        stream.write("\x1b[1A\x1b[2K");
        stream.write("bar 50%\r");
        assert_eq!(out.get(), "\x1b[1A\x1b[2Kbar 50%\r");
    }

    /// Off a terminal the stream is returned unwrapped: the output stays plain.
    /// Mirrors `test_logbuf.py::Color::test_plain_off_a_terminal`.
    #[test]
    fn plain_off_a_terminal_is_not_wrapped() {
        let out = Collect::new(false); // not a terminal
        let mut w = wrap(out.clone());
        w.write_str(COLOR_LINES);
        assert_eq!(out.get(), COLOR_LINES); // untouched: no colour added
    }

    /// Serialises the environment so the `wrap` colour test below does not race other env readers.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    /// `wrap` colours a terminal, and leaves it plain once `NO_COLOR` is set.
    /// Mirrors `test_logbuf.py::Color::test_no_color_disables` + `test_empty_no_color_still_colors`.
    #[test]
    fn wrap_colors_a_terminal_unless_no_color() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::set_var("NO_COLOR", "");
        std::env::set_var("TERM", "xterm");
        std::env::set_var("COLORTERM", "");
        let out = Collect::new(true); // a terminal
        let mut w = wrap(out.clone());
        w.write_str("basalt serve: error: boom\n");
        assert_eq!(
            out.get(),
            format!(
                "{}basalt serve: error: boom{}\n",
                crate::console::ANSI.err,
                crate::console::RESET
            )
        );
        // With NO_COLOR set, the same terminal comes back unwrapped.
        std::env::set_var("NO_COLOR", "1");
        let out2 = Collect::new(true);
        let mut w2 = wrap(out2.clone());
        w2.write_str("basalt serve: error: boom\n");
        assert_eq!(out2.get(), "basalt serve: error: boom\n");
    }

    /// A fresh log path under the crate's temp convention, removed so each run starts clean.
    fn tail_log(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("basalt_logbuf_tail_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        let _ = std::fs::remove_file(&p);
        p
    }

    /// Append bytes to a file.
    fn tail_append(path: &std::path::Path, bytes: &[u8]) {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(path).unwrap();
        f.write_all(bytes).unwrap();
    }

    /// Wait until the buffer holds at least `count` lines (or 5s pass).
    fn tail_wait_for(b: &LogBuffer, count: usize) {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < end && b.since(0, 1000).0.len() < count {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// Follow from the end, pick up appended lines, and reread a file that was replaced.
    /// Mirrors `test_logbuf.py::Tail::test_follows_from_the_end_and_survives_truncation`.
    #[test]
    fn tail_follows_from_the_end_and_survives_truncation() {
        let log = tail_log("follows.log");
        std::fs::write(&log, "an earlier run\n").unwrap();
        let b = Arc::new(LogBuffer::new());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tb, tlog, tstop) = (Arc::clone(&b), log.clone(), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            tail_file(&tb, &tlog, "eng", std::time::Duration::from_millis(20), &tstop, |_, _| {}, |_| false);
        });
        std::thread::sleep(std::time::Duration::from_millis(200)); // let it position at the end
        tail_append(&log, b"basalt: ready\nhalf a li");
        tail_wait_for(&b, 1);
        assert_eq!(b.since(0, 500).0[0].msg, "basalt: ready");
        tail_append(&log, b"ne\n");
        tail_wait_for(&b, 2);
        assert_eq!(b.since(0, 500).0[1].msg, "half a line");
        std::fs::write(&log, "new run\n").unwrap(); // emptied and written again
        tail_wait_for(&b, 3);
        let lines = b.since(0, 500).0;
        assert_eq!((lines[2].msg.as_str(), lines[2].src.as_str()), ("new run", "eng"));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
    }

    /// A file that does not exist yet is picked up once it appears.
    /// Mirrors `test_logbuf.py::Tail::test_a_file_that_appears_later`.
    #[test]
    fn tail_a_file_that_appears_later() {
        let log = tail_log("later.log"); // not created yet
        let b = Arc::new(LogBuffer::new());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tb, tlog, tstop) = (Arc::clone(&b), log.clone(), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            tail_file(&tb, &tlog, "eng", std::time::Duration::from_millis(20), &tstop, |_, _| {}, |_| false);
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        std::fs::write(&log, "hello\n").unwrap();
        tail_wait_for(&b, 1);
        assert_eq!(b.since(0, 500).0[0].msg, "hello");
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
    }

    /// `on_line` reports each line and the exact byte offset just past its newline.
    /// Mirrors `test_logbuf.py::Tail::test_on_line_reports_exact_byte_offsets`.
    #[test]
    fn tail_on_line_reports_exact_byte_offsets() {
        let log = tail_log("offsets.log");
        std::fs::write(&log, "before\n").unwrap();
        let b = Arc::new(LogBuffer::new());
        let seen: Arc<Mutex<Vec<(String, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tb, tlog, tstop, tseen) = (Arc::clone(&b), log.clone(), Arc::clone(&stop), Arc::clone(&seen));
        let handle = std::thread::spawn(move || {
            tail_file(
                &tb,
                &tlog,
                "eng",
                std::time::Duration::from_millis(20),
                &tstop,
                |text, pos| tseen.lock().unwrap().push((text.to_string(), pos)),
                |_| false,
            );
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        tail_append(&log, b"basalt serve: warning: hot\n");
        tail_wait_for(&b, 1);
        let size = std::fs::metadata(&log).unwrap().len() as usize;
        assert_eq!(*seen.lock().unwrap(), vec![("basalt serve: warning: hot".to_string(), size)]);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
    }

    /// CRLF lines lose their carriage return, and the byte offset still counts it.
    /// Mirrors `test_logbuf.py::Tail::test_crlf_lines_strip_cr_and_keep_byte_offsets`.
    #[test]
    fn tail_crlf_lines_strip_cr_and_keep_byte_offsets() {
        let log = tail_log("crlf.log");
        std::fs::write(&log, b"before\r\n").unwrap();
        let b = Arc::new(LogBuffer::new());
        let seen: Arc<Mutex<Vec<(String, usize)>>> = Arc::new(Mutex::new(Vec::new()));
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tb, tlog, tstop, tseen) = (Arc::clone(&b), log.clone(), Arc::clone(&stop), Arc::clone(&seen));
        let handle = std::thread::spawn(move || {
            tail_file(
                &tb,
                &tlog,
                "eng",
                std::time::Duration::from_millis(20),
                &tstop,
                |text, pos| tseen.lock().unwrap().push((text.to_string(), pos)),
                |_| false,
            );
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        tail_append(&log, b"basalt serve: warning: hot\r\n");
        tail_wait_for(&b, 1);
        let expected = b"before\r\nbasalt serve: warning: hot\r\n".len();
        assert_eq!(*seen.lock().unwrap(), vec![("basalt serve: warning: hot".to_string(), expected)]);
        assert_eq!(b.since(0, 500).0[0].msg, "basalt serve: warning: hot");
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
    }

    /// A `skip` predicate keeps matching lines out of the buffer.
    /// Mirrors `test_logbuf.py::Tail::test_skip_omits_matching_lines_from_buffer`.
    #[test]
    fn tail_skip_omits_matching_lines_from_buffer() {
        let log = tail_log("skip.log");
        std::fs::write(&log, "").unwrap();
        let b = Arc::new(LogBuffer::new());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (tb, tlog, tstop) = (Arc::clone(&b), log.clone(), Arc::clone(&stop));
        let handle = std::thread::spawn(move || {
            tail_file(
                &tb,
                &tlog,
                "eng",
                std::time::Duration::from_millis(20),
                &tstop,
                |_, _| {},
                |line| line.starts_with("basalt load: cuda0 "),
            );
        });
        std::thread::sleep(std::time::Duration::from_millis(100));
        tail_append(&log, b"basalt load: cuda0 100 200\nbasalt: system: Linux\n");
        tail_wait_for(&b, 1);
        assert_eq!(b.since(0, 500).0[0].msg, "basalt: system: Linux");
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap();
        let _ = std::fs::remove_file(&log);
    }
}