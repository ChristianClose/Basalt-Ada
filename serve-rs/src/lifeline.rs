//! Start a process so that it ends with the server, however the server ends.
//!
//! Port of `serve/engine/lifeline.py`. The server's own path is graceful (QUIT, wait, terminate,
//! kill); this is the guarantee behind it for the cases where none of that runs: SIGKILL, a crash, a
//! closed console, also while the model is still loading.
//!
//! * Linux: the child gets `PR_SET_PDEATHSIG = SIGKILL`. The kernel ties the signal to the thread
//!   that forked the child, not to the process, so every start is made by one long-lived anchor
//!   thread; a request thread that starts an engine and then finishes would otherwise take the
//!   engine down with it. The child also gets its own process group, so a terminal Ctrl+C reaches
//!   the server only, which then ends the engine the clean way.
//! * Windows: the child would join a kill-on-close job object; that needs the `windows` crate and is
//!   deferred — the live install is Linux, where the death signal above is the guarantee.
//!
//! Python sets the death signal with a fresh wrapper interpreter that then execs the command, not a
//! `preexec_fn`: a `preexec_fn` runs Python in the forked child of a multi-threaded server, and if
//! another thread held a lock (malloc, import, CUDA/BLAS) at the fork, the child waits on it forever
//! and never execs. Rust's [`std::os::unix::process::CommandExt::pre_exec`] closure is a handful
//! of syscalls (prctl, signal) with no allocations and no locks, so the same hazard does not arise
//! and the wrapper is unnecessary — [`popen`] sets the signal directly in `pre_exec`. The wrapper
//! also reset `SIGPIPE`/`SIGXFSZ` to their defaults (the Rust runtime ignores `SIGPIPE`, and an
//! ignored disposition survives exec), so `pre_exec` does the same, and re-checks the parent is
//! still alive after the fork (the death signal only fires on a transition that has not happened
//! yet if the parent is already gone).
#![allow(dead_code)] // TODO(p4-engine-lifeline): engine.rs start-up (p4-engine-run) and the vision sidecar call this.

use std::io;
use std::path::{Path, PathBuf};
use std::process::Child;
use std::sync::mpsc;
use std::sync::{Mutex, OnceLock};

// ---------------------------------------------------------------------------
// libc the child and the reaper need, declared directly to keep the footprint small
// ---------------------------------------------------------------------------

#[cfg(unix)]
use ::libc::{
    getpid, getppid, kill, prctl, signal, waitpid, PR_SET_PDEATHSIG, SIGKILL, SIGPIPE, SIGTERM,
    SIGXFSZ, SIG_DFL, WNOHANG,
};

/// `os.defpath`: the PATH Popen falls back to when neither the caller's env nor the process has one.
const DEFAULT_PATH: &str = ":/bin:/usr/bin";

// ---------------------------------------------------------------------------
// The anchor thread: every start is made here, so the death signal's parent is it
// ---------------------------------------------------------------------------

type SpawnJob = Box<dyn FnOnce() + Send>;

struct Anchor {
    tx: mpsc::Sender<SpawnJob>,
}

/// The one anchor thread, started on first use and kept for the life of the process (the static
/// holds its sender, so the worker's receiver never closes and the thread never ends).
fn the_anchor() -> &'static Anchor {
    static ANCHOR: OnceLock<Anchor> = OnceLock::new();
    ANCHOR.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SpawnJob>();
        std::thread::Builder::new()
            .name("engine-anchor".to_string())
            .spawn(move || {
                // Each job is spawned here, on this thread, so PR_SET_PDEATHSIG ties the child to
                // the anchor — which outlives every request thread that may have asked for it.
                for job in rx {
                    job();
                }
            })
            .expect("spawn the engine anchor thread");
        Anchor { tx }
    })
}

// ---------------------------------------------------------------------------
// The set of started children, for reap
// ---------------------------------------------------------------------------

static CHILDREN: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn lock_children() -> std::sync::MutexGuard<'static, Vec<u32>> {
    CHILDREN.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Whether `pid` is a live child of this process: a zombie is reaped first, so an exited child does
/// not read as alive. Mirrors Python's `Popen.poll` (which waitpid(WNOHANG)s internally).
fn alive(pid: u32) -> bool {
    unsafe {
        let mut status = 0;
        let reaped = waitpid(pid as i32, &mut status, WNOHANG);
        if reaped == pid as i32 {
            return false; // exited and reaped here
        }
        if reaped == 0 {
            return true; // still running
        }
        false // -1: no such child (gone or reaped elsewhere)
    }
}

fn remember(child: &Child) {
    let mut children = lock_children();
    children.retain(|&pid| alive(pid));
    children.push(child.id());
}

// ---------------------------------------------------------------------------
// popen
// ---------------------------------------------------------------------------

/// Configure `command` with its own process group, `PR_SET_PDEATHSIG = SIGKILL`, and default
/// `SIGPIPE`/`SIGXFSZ` dispositions. Must be spawned from [`run_on_anchor`] so the death signal
/// attaches to the long-lived anchor thread.
pub fn configure_child(command: &mut std::process::Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Its own process group, so a terminal Ctrl+C reaches the server only.
        command.process_group(0);
        let parent = std::process::id() as i32;
        unsafe {
            command.pre_exec(move || {
                // Tie the child's death to the thread that forked it (the anchor), then drop the
                // dispositions the server's runtime set that must not reach the child.
                prctl(PR_SET_PDEATHSIG, SIGKILL as ::libc::c_ulong, 0, 0, 0);
                signal(SIGPIPE, SIG_DFL);
                signal(SIGXFSZ, SIG_DFL);
                // The parent died between fork and prctl: the death signal will never fire, so end
                // the child here rather than orphan it.
                if getppid() != parent {
                    kill(getpid(), SIGKILL);
                }
                Ok(())
            });
        }
    }
    #[cfg(not(unix))]
    let _ = command;
}

/// Run a spawn closure on the long-lived anchor thread and return its result.
pub fn run_on_anchor<T: Send + 'static>(
    job: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> io::Result<T> {
    let anchor = the_anchor();
    let (reply_tx, reply_rx) = mpsc::channel();
    anchor
        .tx
        .send(Box::new(move || {
            let _ = reply_tx.send(job());
        }))
        .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "the engine anchor is gone"))?;
    reply_rx.recv().map_err(|_| {
        io::Error::new(io::ErrorKind::BrokenPipe, "the engine anchor ended without answering")
    })?
}

/// Spawn `command` via the long-lived anchor thread with its own process group, `PR_SET_PDEATHSIG = SIGKILL`,
/// and default `SIGPIPE`/`SIGXFSZ` dispositions, without registering it in `CHILDREN` (for callers like
/// `SubprocessPipe` that own reaping directly).
pub fn spawn_anchored(mut command: std::process::Command) -> io::Result<Child> {
    configure_child(&mut command);
    run_on_anchor(move || command.spawn())
}

/// `subprocess.Popen` for a process that must not outlive the server: the child gets its own process
/// group and (on Linux) `PR_SET_PDEATHSIG = SIGKILL`, and is started by the anchor thread. The
/// command's `pre_exec` is owned by this function — a caller that sets its own is overwritten.
///
/// A program [`popen`] cannot find is reported here as the spawn error it is (`io::ErrorKind::NotFound`),
/// the same `FileNotFoundError` Python's `Popen` raises; there is no wrapper to swallow it.
pub fn popen(command: std::process::Command) -> io::Result<Child> {
    let child = spawn_anchored(command)?;
    remember(&child);
    Ok(child)
}

// ---------------------------------------------------------------------------
// reap
// ---------------------------------------------------------------------------

/// End every process started through [`popen`] that still runs: terminate, then kill after `grace`
/// seconds each. The server's stop path calls it last, so no engine outlives a server that reports
/// itself stopped, whichever engine object held it. Returns how many were still running.
pub fn reap(grace_secs: f64) -> usize {
    let pids: Vec<u32> = {
        let mut children = lock_children();
        children.retain(|&pid| alive(pid));
        children.clone()
    };

    for &pid in &pids {
        unsafe { kill(pid as i32, SIGTERM) };
    }
    for &pid in &pids {
        wait_until_gone(pid, grace_secs);
        if alive(pid) {
            unsafe { kill(pid as i32, SIGKILL) };
            wait_until_gone(pid, grace_secs);
        }
    }
    pids.len()
}

fn wait_until_gone(pid: u32, grace_secs: f64) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs_f64(grace_secs);
    while alive(pid) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

// ---------------------------------------------------------------------------
// Whether Popen would find the program (Python's _runnable)
// ---------------------------------------------------------------------------

/// Whether the command would find `args[0]`. If not, the caller starts it anyway and the spawn
/// reports the error itself; this is the check Python used to decide whether to wrap the command in
/// its death-signal interpreter (a wrapper over a missing program exits 1 with a message nobody
/// reads), kept here so a caller can pre-check and so the search mirrors Python's exactly: a program
/// with a separator is resolved under `cwd`, a bare name is searched in the caller's `PATH` (falling
/// back to [`DEFAULT_PATH`]) with relative entries resolved under `cwd`. An `executable` override
/// bypasses the search (it is run directly), so this reports false for it.
pub fn runnable(
    args: &[String],
    cwd: Option<&Path>,
    env: Option<&[(String, String)]>,
    executable: Option<&Path>,
) -> bool {
    if executable.is_some() {
        return false;
    }
    let Some(prog) = args.first() else { return false };
    if prog.contains('/') {
        let full = if prog.starts_with('/') {
            PathBuf::from(prog)
        } else {
            match cwd {
                Some(cwd) => cwd.join(prog),
                None => PathBuf::from(prog),
            }
        };
        return is_executable(&full);
    }
    let env_path = std::env::var("PATH").ok();
    let path = match env {
        Some(env) => env
            .iter()
            .find(|(key, _)| key == "PATH")
            .map(|(_, value)| value.clone())
            .or_else(|| env_path.clone()),
        None => env_path,
    }
    .unwrap_or_else(|| DEFAULT_PATH.to_string());

    let dirs: Vec<String> = path.split(':').map(|entry| resolve_entry(cwd, entry)).collect();
    which(prog, &dirs.join(":")).is_some()
}

/// `os.path.join(cwd or "", entry) or "."`: an absolute entry is itself, a relative one resolves
/// under `cwd`, and an empty result is the current directory.
fn resolve_entry(cwd: Option<&Path>, entry: &str) -> String {
    let entry_path = Path::new(entry);
    let joined = if entry_path.is_absolute() {
        entry.to_string()
    } else {
        match cwd {
            Some(cwd) => cwd.join(entry_path).to_string_lossy().into_owned(),
            None if entry.is_empty() => String::new(),
            None => entry.to_string(),
        }
    };
    if joined.is_empty() {
        ".".to_string()
    } else {
        joined
    }
}

fn which(prog: &str, path: &str) -> Option<PathBuf> {
    for dir in path.split(':') {
        let dir = if dir.is_empty() { "." } else { dir };
        let candidate = Path::new(dir).join(prog);
        if is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    match path.metadata() {
        Ok(metadata) => metadata.is_file() && (metadata.permissions().mode() & 0o111) != 0,
        Err(_) => false,
    }
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

#[cfg(test)]
#[path = "../test/test_lifeline.rs"]
mod tests;
