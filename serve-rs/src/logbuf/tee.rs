use std::io::Read;
use std::sync::{Arc, Condvar, Mutex};
#[cfg(unix)]
use std::time::{Duration, Instant};

use super::{wrap, LogBuffer, OutStream, TeeStream};

#[cfg(unix)]
struct TeeHandle {
    fd: libc::c_int,
    real_fd: libc::c_int,
    done: Arc<(Mutex<bool>, Condvar)>,
}

#[cfg(unix)]
static TEE_HANDLES: Mutex<Vec<TeeHandle>> = Mutex::new(Vec::new());

/// An [`OutStream`] over a raw file descriptor: writes go to that fd and `is_tty` asks it. The terminal
/// side of the server's stdout/stderr tee — a duplicate of the real stream, so the pump can keep
/// forwarding to it after the fd itself has been pointed at a pipe.
#[cfg(unix)]
struct TerminalOutStream {
    file: std::fs::File,
    fd: libc::c_int,
}

#[cfg(unix)]
impl TerminalOutStream {
    fn from_raw(fd: libc::c_int) -> Self {
        use std::os::unix::io::FromRawFd;
        Self {
            file: unsafe { std::fs::File::from_raw_fd(fd) },
            fd,
        }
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
pub(super) fn drain_into<W: OutStream>(mut source: impl Read, tee: &mut TeeStream<W>) {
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
pub(super) fn tee_stream_fd(fd: libc::c_int, buffer: Arc<LogBuffer>, src: &'static str) {
    use std::os::unix::io::FromRawFd;
    // Duplicate the real stream with CLOEXEC so child processes never inherit it.
    let real = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if real < 0 {
        return;
    }
    // Second CLOEXEC duplicate owned by `flush_srv_tee` to atomically restore `fd` before exit.
    let backup = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
    if backup < 0 {
        unsafe { libc::close(real) };
        return;
    }
    let mut fds = [0 as libc::c_int; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        unsafe {
            libc::close(real);
            libc::close(backup);
        }
        return;
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);
    if unsafe { libc::dup2(write_fd, fd) } < 0 {
        unsafe {
            libc::close(real);
            libc::close(backup);
            libc::close(read_fd);
            libc::close(write_fd);
        }
        return;
    }
    unsafe { libc::close(write_fd) }; // `fd` now holds the write end; this copy is surplus
    let source = unsafe { std::fs::File::from_raw_fd(read_fd) };
    let colored = wrap(TerminalOutStream::from_raw(real)); // ColorStream on a terminal, plain off one
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let done_tx = Arc::clone(&done);
    TEE_HANDLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(TeeHandle {
            fd,
            real_fd: backup,
            done,
        });
    std::thread::spawn(move || {
        let mut tee = TeeStream::new(colored, buffer, src);
        drain_into(source, &mut tee);
        let mut finished = done_tx.0.lock().unwrap_or_else(|e| e.into_inner());
        *finished = true;
        done_tx.1.notify_all();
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

/// Flush Rust stdout/stderr, restore the original fds (closing the pipe write ends so the tee
/// pump threads see EOF after draining every buffered byte), and wait up to 2 seconds for each
/// pump thread to finish writing. Safe to call multiple times (idempotent).
#[cfg(unix)]
pub fn flush_srv_tee() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    let handles: Vec<TeeHandle> = {
        let mut guard = TEE_HANDLES.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    if handles.is_empty() {
        return;
    }
    // Atomically restore the original fds and close the pipe write ends so the pumps drain to EOF.
    for handle in &handles {
        unsafe {
            libc::dup2(handle.real_fd, handle.fd);
            libc::close(handle.real_fd);
        }
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    for handle in handles {
        let mut finished = handle.done.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*finished {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (guard, _) = handle
                .done
                .1
                .wait_timeout(finished, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            finished = guard;
        }
    }
}

#[cfg(not(unix))]
pub fn flush_srv_tee() {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
}
