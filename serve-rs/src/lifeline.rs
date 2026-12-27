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
mod libc {
    #![allow(dead_code)]
    use std::os::raw::{c_int, c_ulong};

    extern "C" {
        /// `int prctl(int option, unsigned long arg2, ...)` — set the parent-death signal.
        pub fn prctl(option: c_int, arg2: c_ulong, arg3: c_ulong, arg4: c_ulong, arg5: c_ulong) -> c_int;
        pub fn kill(pid: c_int, sig: c_int) -> c_int;
        pub fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
        pub fn getppid() -> c_int;
        pub fn getpid() -> c_int;
        /// `signal(signum, SIG_DFL)` resets a disposition the runtime ignored back to the default.
        pub fn signal(signum: c_int, handler: c_int) -> c_int;
    }

    pub const PR_SET_PDEATHSIG: c_int = 1;
    pub const SIGKILL: c_int = 9;
    pub const SIGTERM: c_int = 15;
    pub const SIGPIPE: c_int = 13;
    pub const SIGXFSZ: c_int = 25;
    pub const SIG_DFL: c_int = 0;
    pub const WNOHANG: c_int = 1;
}

#[cfg(unix)]
use libc::{getppid, getpid, kill, prctl, signal, waitpid, PR_SET_PDEATHSIG, SIG_DFL, SIGKILL, SIGPIPE, SIGTERM, SIGXFSZ, WNOHANG};

/// `os.defpath`: the PATH Popen falls back to when neither the caller's env nor the process has one.
const DEFAULT_PATH: &str = ":/bin:/usr/bin";

// ---------------------------------------------------------------------------
// The anchor thread: every start is made here, so the death signal's parent is it
// ---------------------------------------------------------------------------

type SpawnJob = (std::process::Command, mpsc::Sender<io::Result<Child>>);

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
                for (mut command, reply) in rx {
                    let _ = reply.send(command.spawn());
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

/// `subprocess.Popen` for a process that must not outlive the server: the child gets its own process
/// group and (on Linux) `PR_SET_PDEATHSIG = SIGKILL`, and is started by the anchor thread. The
/// command's `pre_exec` is owned by this function — a caller that sets its own is overwritten.
///
/// A program [`popen`] cannot find is reported here as the spawn error it is (`io::ErrorKind::NotFound`),
/// the same `FileNotFoundError` Python's `Popen` raises; there is no wrapper to swallow it.
pub fn popen(mut command: std::process::Command) -> io::Result<Child> {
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
                prctl(PR_SET_PDEATHSIG, SIGKILL as std::os::raw::c_ulong, 0, 0, 0);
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

    let anchor = the_anchor();
    let (reply_tx, reply_rx) = mpsc::channel();
    anchor
        .tx
        .send((command, reply_tx))
        .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "the engine anchor is gone"))?;
    let child = reply_rx.recv().map_err(|_| {
        io::Error::new(io::ErrorKind::BrokenPipe, "the engine anchor ended without answering")
    })?;
    let child = child?;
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
mod tests {
    use std::sync::Mutex as TestMutex;

    use super::*;

    /// The anchor and the children registry are process-global; serialise the tests that start real
    /// processes so one test's children are not reaped by another's.
    static TEST_LOCK: TestMutex<()> = TestMutex::new(());

    fn guard() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn sh(script: &str) -> std::process::Command {
        let mut command = std::process::Command::new("/bin/sh");
        command.arg("-c").arg(script);
        command
    }

    /// A file that is executable by its mode bits, for the `runnable` tests.
    fn make_executable(dir: &Path, name: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let path = dir.join(name);
        std::fs::write(&path, "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        path
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("basalt-lifeline-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // -- reap ---------------------------------------------------------------

    #[test]
    fn reap_ends_a_child_that_ignores_terminate() {
        let _guard = guard();
        // Traps SIGTERM so it survives terminate(), and sleeps long enough that only kill ends it.
        let child = popen(sh("trap '' TERM; sleep 600")).expect("start the stubborn child");
        std::thread::sleep(std::time::Duration::from_millis(200));

        assert!(reap(1.0) >= 1);
        assert!(!alive(child.id()));
        // Nothing is left running, so the next reap has nothing to end.
        assert_eq!(reap(1.0), 0);
    }

    #[test]
    fn reap_ends_a_child_and_counts_it() {
        let _guard = guard();
        let _child = popen(sh("sleep 600")).expect("start a child");
        assert!(reap(1.0) >= 1);
        assert_eq!(reap(1.0), 0);
    }

    // -- the child's process group and signals ------------------------------

    #[test]
    fn the_child_has_its_own_process_group() {
        let _guard = guard();
        let child = popen(sh("sleep 600")).expect("start a child");
        // process_group(0) makes the child its own group leader: its pgid is its pid, and it differs
        // from the server's group.
        let child_group = unsafe { libc_group(child.id()) };
        let server_group = unsafe { libc_group(0) };
        assert_eq!(child_group, child.id() as i32, "the child is not its own group leader");
        assert_ne!(child_group, server_group);
        reap(1.0);
    }

    #[cfg(unix)]
    unsafe fn libc_group(pid: u32) -> i32 {
        extern "C" {
            fn getpgid(pid: i32) -> i32;
        }
        getpgid(pid as i32)
    }

    #[test]
    fn the_child_sees_the_callers_environment_and_exit_status() {
        let _guard = guard();
        let mut command = sh("echo \"HOME=$HOME A=$1\"; exit 7");
        command.arg("sh").arg("a b");
        command.env_clear();
        command.env("PATH", "/bin:/usr/bin");
        command.env("HOME", "/x y");
        command.stdout(std::process::Stdio::piped());

        let mut child = popen(command).expect("start the child");
        let mut out = String::new();
        use std::io::Read;
        child.stdout.take().unwrap().read_to_string(&mut out).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.code(), Some(7));
        assert!(out.contains("HOME=/x y A=a b"), "{out:?}");
    }

    #[test]
    fn the_child_does_not_inherit_the_ignored_sigpipe() {
        let _guard = guard();
        // The Rust runtime ignores SIGPIPE; an ignored disposition survives exec, so the child must
        // have it reset. SigIgn in /proc/<pid>/status bit 12 (SIGPIPE - 1) must be clear.
        let child = popen(sh("sleep 600")).expect("start a child");
        let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
        let sig_ign = status
            .lines()
            .find(|line| line.starts_with("SigIgn:"))
            .and_then(|line| line.split_whitespace().last())
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .unwrap_or(0);
        assert_eq!(sig_ign & (1 << (libc::SIGPIPE - 1)), 0, "SIGPIPE reached the child still ignored");
        reap(1.0);
    }

    // -- the spawn reports a missing program --------------------------------

    #[test]
    fn a_missing_binary_raises_from_popen_itself() {
        let _guard = guard();
        let err = popen(std::process::Command::new("/no/such/engine")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }

    // -- the anchor thread --------------------------------------------------

    #[test]
    fn repeated_starts_all_work_through_the_one_anchor() {
        let _guard = guard();
        let mut pids = Vec::new();
        for _ in 0..3 {
            let child = popen(sh("sleep 600")).expect("start a child");
            pids.push(child.id());
        }
        assert_eq!(pids.len(), 3);
        for pid in pids {
            assert!(alive(pid));
        }
        assert!(reap(1.0) >= 3);
    }

    // -- runnable -----------------------------------------------------------

    #[test]
    fn runnable_searches_the_caller_env_path() {
        let dir = temp_dir("runnable");
        make_executable(&dir, "my-engine");

        let env = vec![("PATH".to_string(), dir.to_string_lossy().into_owned())];
        assert!(runnable(&words(&["my-engine"]), None, Some(&env), None));

        // A name that is not in the caller's PATH is not runnable, even if the process PATH has it.
        assert!(!runnable(&words(&["definitely-not-here"]), None, Some(&env), None));

        // An executable override is run directly, so the search is skipped.
        assert!(!runnable(&words(&["my-engine"]), None, Some(&env), Some(Path::new("/bin/true"))));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn runnable_resolves_a_path_under_cwd() {
        let dir = temp_dir("relpath");
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        make_executable(&bin, "my-engine");

        let env = vec![("PATH".to_string(), format!("bin{}", std::path::MAIN_SEPARATOR))];
        // A relative PATH entry resolves under cwd before the search.
        assert!(runnable(&words(&["my-engine"]), Some(&dir), Some(&env), None));

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn runnable_checks_a_program_given_with_a_separator() {
        let dir = temp_dir("abspath");
        let bin = dir.join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let prog = make_executable(&bin, "my-engine"); // dir/bin/my-engine

        // An absolute, executable path is runnable without any PATH search.
        assert!(runnable(&words(&[&prog.to_string_lossy()]), None, None, None));
        // A relative path resolves under cwd.
        assert!(runnable(&words(&["bin/my-engine"]), Some(&dir), None, None));
        // A missing one is not.
        assert!(!runnable(&words(&[&dir.join("nope").to_string_lossy()]), None, None, None));

        std::fs::remove_dir_all(&dir).ok();
    }

    fn words(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }
}