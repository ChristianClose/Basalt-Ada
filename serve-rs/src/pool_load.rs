//! Cold pool startup and memory admission.
//!
//! Python: `serve/pool_load.py`. Two decisions and one parallel start:
//! - [`cgroup_remaining_mib`] — the smallest memory headroom across the process's cgroup v2
//!   hierarchy, so a cold start does not oversell a capped container.
//! - [`parallel_loads_admitted`] — whether the RAM budget admits loading every replica of a new
//!   model at once (else the loads run serially).
//! - [`load_replicas_parallel`] — start every replica at once and register each for the router's
//!   rollback, so a failing replica still ends the ones that already entered.
//!
//! Python's tests are the authority (`serve/tests/test_pool_load.py`). Deviations from Python:
//! - `ThreadPoolExecutor` becomes `std::thread::scope`; the executor joining before errors escape
//!   becomes the scoped threads joining before the first error is returned.
//! - `sys.platform.startswith("linux")` becomes `cfg!(target_os = "linux")`;
//!   `sys.stderr.isatty()` becomes `std::io::stderr().is_terminal()`; `os.path.exists`/`getsize`
//!   become `std::fs::metadata`.
//! - The file reads and the admission environment are injectable seams
//!   ([`cgroup_remaining_with`], [`parallel_loads_admitted_with`]) — the test seams Python's
//!   `mock.patch` stands in for. The production wrappers read the real process.

#![allow(dead_code)] // staged: the router's _swap that drives these is not ported yet.

use std::path::{Component, Path, PathBuf};

const CGROUP_ROOT: &str = "/sys/fs/cgroup";
const BYTES_PER_MIB: u64 = 1048576;

/// The smallest remaining headroom across the process's cgroup v2 hierarchy, in MiB, over the
/// injectable file reads. `read` returns a file's text (`None` when unreadable); `exists` tests a
/// path. `None` means "no v2 controller / unknown" (Python's `None`, which leaves the host figure
/// unbound); `Some(0)` means "zero headroom" (Python's `0`, which binds every start serial). Python's
/// `_cgroup_remaining_mib`.
pub fn cgroup_remaining_with(
    read: &dyn Fn(&Path) -> Option<String>,
    exists: &dyn Fn(&Path) -> bool,
) -> Option<u64> {
    // The process's cgroup v2 path, from /proc/self/cgroup's "0::" line. A read failure keeps
    // starts serial (Python's `except (OSError, ValueError): return 0`); a missing "0::" line means
    // there is no v2 controller to bound by (Python's `return None`).
    let text = match read(Path::new("/proc/self/cgroup")) {
        Some(t) => t,
        None => return Some(0),
    };
    let rel = match text
        .lines()
        .find_map(|line| line.strip_prefix("0::"))
        .map(|rest| rest.trim_start_matches('/'))
    {
        Some(r) => r,
        None => return None,
    };
    let rel_path = Path::new(rel);
    if rel_path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Some(0);
    }
    let root = PathBuf::from(CGROUP_ROOT);
    let mut current = root.join(rel_path);
    let mut caps: Vec<u64> = Vec::new();
    loop {
        let mem_max = current.join("memory.max");
        // Walk from the process's cgroup up to the root; at the root, read only if it has a limit.
        if !(current != root || exists(&mem_max)) {
            break;
        }
        let limit_text = match read(&mem_max) {
            Some(t) => t,
            None => return Some(0),
        };
        let limit = limit_text.trim();
        if limit != "max" {
            let limit_val: u64 = match limit.parse() {
                Ok(v) => v,
                Err(_) => return Some(0),
            };
            let used_text = match read(&current.join("memory.current")) {
                Some(t) => t,
                None => return Some(0),
            };
            let used: u64 = match used_text.trim().parse() {
                Ok(v) => v,
                Err(_) => return Some(0),
            };
            caps.push(limit_val.saturating_sub(used) / BYTES_PER_MIB);
        }
        if current == root {
            break;
        }
        match current.parent() {
            Some(p) => current = p.to_path_buf(),
            None => break,
        }
    }
    if caps.is_empty() {
        None
    } else {
        Some(caps.into_iter().min().unwrap())
    }
}

/// [`cgroup_remaining_with`] over the real `/sys/fs/cgroup`. Python's `_cgroup_remaining_mib`.
pub fn cgroup_remaining_mib() -> Option<u64> {
    cgroup_remaining_with(
        &|p| std::fs::read_to_string(p).ok(),
        &|p| p.exists(),
    )
}

/// A replica (or the model being loaded) as the pool-load machinery sees it. Python reaches
/// `before_load`, `engine.model_path`, `model_path` and `model` off the Service by attribute; the
/// Rust seam makes them explicit so the decisions are testable without a Service. The router's
/// Service implements this when p4-router-service lands.
pub trait PoolReplica: Send + Sync {
    /// The model's alias (Python's `model`) — used as a last-resort path candidate.
    fn model(&self) -> &str {
        ""
    }
    /// The model file the caller named (Python's `model_path`).
    fn model_path(&self) -> Option<&str> {
        None
    }
    /// The replica's pre-load hook, when it has one (Python's truthy `before_load`).
    fn before_load(&self) -> bool {
        false
    }
    /// The engine's model file (Python's `engine.model_path`).
    fn engine_model_path(&self) -> Option<&str> {
        None
    }
    /// Start this replica (Python's `replica.load`); the error string is what the router prints.
    fn load(&self) -> Result<(), String> {
        Ok(())
    }
}

/// The environment [`parallel_loads_admitted_with`] reads, so the decision is testable. Python reads
/// these from the process; the production wrapper fills them from the live system.
#[derive(Clone)]
pub struct AdmissionEnv {
    /// `available_ram_mib()` — the host's free RAM in MiB, or `None` when unknown.
    pub available_ram_mib: Option<u64>,
    /// [`cgroup_remaining_mib()`] — the cgroup cap in MiB, or `None` when there is no cap.
    pub cgroup_remaining_mib: Option<u64>,
    /// Whether stderr is a terminal (Python's `sys.stderr.isatty()`); a terminal forces serial loads.
    pub stderr_is_tty: bool,
}

/// Budget a private pack for every replica: parallel loading is admitted only on a non-terminal
/// Linux host, with no replica holding a `before_load` hook, a model file that exists, and enough
/// RAM for one private copy per replica under both the host figure and any cgroup cap. Python's
/// `parallel_loads_admitted`.
pub fn parallel_loads_admitted_with(
    new: &(dyn PoolReplica + Send + Sync),
    replicas: &[&(dyn PoolReplica + Send + Sync)],
    env: &AdmissionEnv,
) -> bool {
    if replicas.len() < 2 || !cfg!(target_os = "linux") || env.stderr_is_tty {
        return false;
    }
    if replicas.iter().any(|r| r.before_load()) {
        return false;
    }
    // A Service's model is its alias, not the file: the path lives on the engine (or the caller).
    // The first candidate that exists on disk decides the per-replica size.
    let candidates: [Option<&str>; 3] = [
        replicas[0].engine_model_path(),
        new.model_path(),
        Some(new.model()),
    ];
    let mut each: Option<u64> = None;
    for path in candidates.into_iter().flatten() {
        if path.is_empty() {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(path) {
            each = Some(meta.len());
            break;
        }
    }
    let each = match each {
        Some(e) => e,
        None => return false,
    };
    let mut avail = env.available_ram_mib;
    if let Some(capped) = env.cgroup_remaining_mib {
        avail = Some(avail.map_or(capped, |a| a.min(capped)));
    }
    let needed = each.saturating_mul(replicas.len() as u64);
    avail.map_or(false, |a| a.saturating_mul(BYTES_PER_MIB) >= needed)
}

/// [`parallel_loads_admitted_with`] over the live process. Python's `parallel_loads_admitted`.
pub fn parallel_loads_admitted(
    new: &(dyn PoolReplica + Send + Sync),
    replicas: &[&(dyn PoolReplica + Send + Sync)],
) -> bool {
    use std::io::IsTerminal;
    parallel_loads_admitted_with(
        new,
        replicas,
        &AdmissionEnv {
            available_ram_mib: crate::service_sleep::available_ram_mib(),
            cgroup_remaining_mib: cgroup_remaining_mib(),
            stderr_is_tty: std::io::stderr().is_terminal(),
        },
    )
}

/// Start every replica at once, registering each in `loaded` for the router's usual rollback: a
/// replica that entered stays in `loaded` even when another fails, so the caller can `swap_out` all
/// of them. The threads join before the first error escapes (Python's executor joining before
/// `future.result()` re-raises). Python's `load_replicas_parallel`.
pub fn load_replicas_parallel<'a>(
    replicas: &[&'a (dyn PoolReplica + Send + Sync)],
    loaded: &mut Vec<&'a (dyn PoolReplica + Send + Sync)>,
) -> Result<(), String> {
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(replicas.len());
        for replica in replicas {
            loaded.push(*replica);
            handles.push(scope.spawn(move || replica.load()));
        }
        let mut first_err: Option<String> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some("the replica's load panicked".to_string());
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// test_pool_load.py's `FakeReplica`, trimmed to what the admission check reads.
    #[derive(Default)]
    struct FakeService {
        model: String,
        model_path: Option<String>,
        before_load: bool,
        engine_model_path: Option<String>,
    }
    impl PoolReplica for FakeService {
        fn model(&self) -> &str {
            &self.model
        }
        fn model_path(&self) -> Option<&str> {
            self.model_path.as_deref()
        }
        fn before_load(&self) -> bool {
            self.before_load
        }
        fn engine_model_path(&self) -> Option<&str> {
            self.engine_model_path.as_deref()
        }
    }

    /// A replica whose `load()` blocks until every replica has entered (or a deadline passes), so
    /// serial loads time out instead of overlapping — Python's
    /// `test_parallel_pool_load_overlaps_and_rolls_back`, whose `threading.Barrier.wait(timeout=…)`
    /// does the same. `std::sync::Barrier` has no timeout in this toolchain, so the gate is an
    /// atomic counter spun on with a deadline.
    struct FakeLoader {
        name: &'static str,
        entered: Arc<AtomicUsize>,
        parties: usize,
        fail: bool,
    }
    impl PoolReplica for FakeLoader {
        fn load(&self) -> Result<(), String> {
            self.entered.fetch_add(1, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_secs(5);
            while self.entered.load(Ordering::SeqCst) < self.parties {
                if Instant::now() >= deadline {
                    return Err(format!("{} timed out: the loads did not overlap", self.name));
                }
                std::thread::yield_now();
            }
            if self.fail {
                Err(format!("{} failed", self.name))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn nested_cgroup_headroom() {
        // test_pool_load.py::test_nested_cgroup: a "max" leaf is skipped, the parent's finite cap
        // (8 GiB limit, 3 GiB used) binds at 5120 MiB.
        let read = |p: &Path| -> Option<String> {
            Some(match p.to_str().unwrap_or("") {
                "/proc/self/cgroup" => "0::/parent/leaf".to_string(),
                "/sys/fs/cgroup/parent/leaf/memory.max" => "max".to_string(),
                "/sys/fs/cgroup/parent/memory.max" => (8u64 << 30).to_string(),
                "/sys/fs/cgroup/parent/memory.current" => (3u64 << 30).to_string(),
                _ => return None,
            })
        };
        let exists = |_p: &Path| false;
        assert_eq!(cgroup_remaining_with(&read, &exists), Some(5120));
        // a read failure (PermissionError) keeps starts serial: 0, not "unknown"
        let denied = |_p: &Path| -> Option<String> { None };
        assert_eq!(cgroup_remaining_with(&denied, &exists), Some(0));
        // no "0::" line at all: there is no v2 controller to bound by
        let empty = |_p: &Path| -> Option<String> { Some(String::new()) };
        assert_eq!(cgroup_remaining_with(&empty, &exists), None);
    }

    #[test]
    fn parallel_loads_admission() {
        // test_pool_load.py::test_parallel_loads_admission
        let dir = std::env::temp_dir();
        let path = dir.join("pool_load_test_model.bin");
        std::fs::write(&path, vec![b'x'; 1024]).unwrap();
        let new = FakeService {
            model: path.to_str().unwrap().to_string(),
            ..Default::default()
        };
        let primary = FakeService::default();
        let replica = FakeService::default();
        let env = AdmissionEnv {
            available_ram_mib: Some(10u64.pow(9)),
            cgroup_remaining_mib: None,
            stderr_is_tty: false,
        };
        assert!(parallel_loads_admitted_with(&new, &[&primary, &replica], &env));

        // a before_load hook forces the serial path
        let hooked = FakeService {
            before_load: true,
            ..Default::default()
        };
        assert!(!parallel_loads_admitted_with(&new, &[&primary, &hooked], &env));

        // no RAM
        let no_ram = AdmissionEnv {
            available_ram_mib: Some(0),
            ..env.clone()
        };
        assert!(!parallel_loads_admitted_with(&new, &[&primary, &replica], &no_ram));

        // a finite cgroup cap binds even when the host reports plenty
        let capped = AdmissionEnv {
            cgroup_remaining_mib: Some(0),
            ..env.clone()
        };
        assert!(!parallel_loads_admitted_with(&new, &[&primary, &replica], &capped));

        // A private fallback must fit even if a shared complement was expected: a 6 GiB model, two
        // replicas, needs 12288 MiB exactly.
        let sparse = dir.join("pool_load_test_sparse.bin");
        std::fs::File::create(&sparse).unwrap().set_len(6u64 << 30).unwrap();
        let shared_new = FakeService {
            model: sparse.to_str().unwrap().to_string(),
            ..Default::default()
        };
        let just_enough = AdmissionEnv {
            available_ram_mib: Some(12288),
            cgroup_remaining_mib: None,
            stderr_is_tty: false,
        };
        assert!(parallel_loads_admitted_with(&shared_new, &[&primary, &replica], &just_enough));
        let one_mib_short = AdmissionEnv {
            available_ram_mib: Some(12287),
            ..just_enough.clone()
        };
        assert!(!parallel_loads_admitted_with(&shared_new, &[&primary, &replica], &one_mib_short));

        std::fs::remove_file(&path).ok();
        std::fs::remove_file(&sparse).ok();
    }

    #[test]
    fn parallel_pool_load_overlaps_and_registers_for_rollback() {
        // test_pool_load.py::test_parallel_pool_load_overlaps_and_rolls_back, minus the Router._swap
        // that owns the swap_out rollback: the loads overlap, every replica enters `loaded`, and a
        // failure's error escapes.
        let entered = Arc::new(AtomicUsize::new(0));
        let a = FakeLoader { name: "a", entered: Arc::clone(&entered), parties: 2, fail: false };
        let b = FakeLoader { name: "b", entered: Arc::clone(&entered), parties: 2, fail: false };
        let mut loaded: Vec<&(dyn PoolReplica + Send + Sync)> = Vec::new();
        assert!(load_replicas_parallel(&[&a, &b], &mut loaded).is_ok());
        assert_eq!(loaded.len(), 2);

        let entered2 = Arc::new(AtomicUsize::new(0));
        let a2 = FakeLoader { name: "a", entered: Arc::clone(&entered2), parties: 2, fail: false };
        let b2 = FakeLoader { name: "b", entered: Arc::clone(&entered2), parties: 2, fail: true };
        let mut loaded2: Vec<&(dyn PoolReplica + Send + Sync)> = Vec::new();
        let result = load_replicas_parallel(&[&a2, &b2], &mut loaded2);
        assert!(result.unwrap_err().contains("b failed"));
        assert_eq!(loaded2.len(), 2); // every entered replica is rolled back by the caller
    }
}