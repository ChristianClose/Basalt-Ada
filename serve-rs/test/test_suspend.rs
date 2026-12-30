use super::*;
use std::sync::Mutex;

/// A fake driver: records every call in order and hands back queued `CUresult`s (the last one
/// repeats once the queue runs out), so the sequencing and the error text can be pinned down.
struct Fake {
    calls: Mutex<Vec<String>>,
    results: Vec<i32>,
}

impl Fake {
    fn new(results: &[i32]) -> Fake {
        Fake {
            calls: Mutex::new(Vec::new()),
            results: results.to_vec(),
        }
    }

    fn record(&self, name: &str) -> i32 {
        let mut calls = self.calls.lock().unwrap();
        calls.push(name.to_string());
        let idx = calls.len() - 1;
        self.results
            .get(idx)
            .copied()
            .unwrap_or_else(|| *self.results.last().unwrap())
    }

    fn seq(&self) -> String {
        self.calls.lock().unwrap().join(",")
    }
}

impl Checkpoint for Fake {
    fn lock(&self, _pid: i32) -> i32 {
        self.record("lock")
    }
    fn checkpoint(&self, _pid: i32) -> i32 {
        self.record("checkpoint")
    }
    fn restore(&self, _pid: i32) -> i32 {
        self.record("restore")
    }
    fn unlock(&self, _pid: i32) -> i32 {
        self.record("unlock")
    }
}

#[test]
fn a_successful_suspend_locks_then_checkpoints_and_leaves_the_engine_locked() {
    let cu = Fake::new(&[0, 0]);
    assert_eq!(suspend_with(&cu, 4242), None);
    assert_eq!(cu.seq(), "lock,checkpoint");
}

#[test]
fn a_lock_that_fails_reports_it_and_touches_nothing_else() {
    let cu = Fake::new(&[7]);
    assert_eq!(
        suspend_with(&cu, 1),
        Some("the driver could not lock the engine (CUresult 7)".to_string())
    );
    assert_eq!(cu.seq(), "lock");
}

#[test]
fn a_failed_checkpoint_unlocks_again_so_the_engine_is_not_left_locked() {
    let cu = Fake::new(&[0, 5]);
    assert_eq!(
        suspend_with(&cu, 1),
        Some("the driver could not save the engine's GPU state (CUresult 5)".to_string())
    );
    assert_eq!(cu.seq(), "lock,checkpoint,unlock");
}

#[test]
fn a_successful_resume_restores_then_unlocks() {
    let cu = Fake::new(&[0, 0]);
    assert_eq!(resume_with(&cu, 4242), None);
    assert_eq!(cu.seq(), "restore,unlock");
}

#[test]
fn a_failed_restore_reports_it_and_does_not_unlock() {
    let cu = Fake::new(&[3]);
    assert_eq!(
        resume_with(&cu, 1),
        Some("the driver could not restore the engine's GPU state (CUresult 3)".to_string())
    );
    assert_eq!(cu.seq(), "restore");
}

#[test]
fn a_failed_unlock_reports_it_after_a_successful_restore() {
    let cu = Fake::new(&[0, 9]);
    assert_eq!(
        resume_with(&cu, 1),
        Some("the driver could not unlock the engine (CUresult 9)".to_string())
    );
    assert_eq!(cu.seq(), "restore,unlock");
}
