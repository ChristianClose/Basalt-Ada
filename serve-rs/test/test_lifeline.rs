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
    let mut child = popen(sh("trap '' TERM; sleep 600")).expect("start the stubborn child");
    std::thread::sleep(std::time::Duration::from_millis(200));

    assert!(reap(1.0) >= 1);
    assert!(!alive(child.id()));
    let _ = child.wait();
    // Nothing is left running, so the next reap has nothing to end.
    assert_eq!(reap(1.0), 0);
}

#[test]
fn reap_ends_a_child_and_counts_it() {
    let _guard = guard();
    let mut child = popen(sh("sleep 600")).expect("start a child");
    assert!(reap(1.0) >= 1);
    let _ = child.wait();
    assert_eq!(reap(1.0), 0);
}

// -- the child's process group and signals ------------------------------

#[test]
fn the_child_has_its_own_process_group() {
    let _guard = guard();
    let mut child = popen(sh("sleep 600")).expect("start a child");
    // process_group(0) makes the child its own group leader: its pgid is its pid, and it differs
    // from the server's group.
    let child_group = unsafe { libc_group(child.id()) };
    let server_group = unsafe { libc_group(0) };
    assert_eq!(child_group, child.id() as i32, "the child is not its own group leader");
    assert_ne!(child_group, server_group);
    reap(1.0);
    let _ = child.wait();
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
    let mut child = popen(sh("sleep 600")).expect("start a child");
    let status = std::fs::read_to_string(format!("/proc/{}/status", child.id())).unwrap();
    let sig_ign = status
        .lines()
        .find(|line| line.starts_with("SigIgn:"))
        .and_then(|line| line.split_whitespace().last())
        .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        .unwrap_or(0);
    assert_eq!(sig_ign & (1 << (::libc::SIGPIPE - 1)), 0, "SIGPIPE reached the child still ignored");
    reap(1.0);
    let _ = child.wait();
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
    let mut children = Vec::new();
    for _ in 0..3 {
        let child = popen(sh("sleep 600")).expect("start a child");
        children.push(child);
    }
    assert_eq!(children.len(), 3);
    for child in &children {
        assert!(alive(child.id()));
    }
    assert!(reap(1.0) >= 3);
    for mut child in children {
        let _ = child.wait();
    }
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
