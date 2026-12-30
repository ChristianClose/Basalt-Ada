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
