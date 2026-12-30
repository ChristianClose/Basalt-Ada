use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Mirrors `test_startup.py::Lazily` / `test_loading.py`: the value is built on first use and the
/// builder runs exactly once, no matter how many times `get` is called.
#[test]
fn builds_once_on_first_use() {
    let builds = Arc::new(AtomicUsize::new(0));
    let lazy = Lazy::new({
        let builds = Arc::clone(&builds);
        move || {
            builds.fetch_add(1, Ordering::SeqCst);
            42usize
        }
    });
    assert!(!lazy.built());
    assert_eq!(*lazy.get(), 42);
    assert!(lazy.built());
    // Further gets reuse the built value; the builder is not run again.
    assert_eq!(*lazy.get(), 42);
    assert_eq!(*lazy.get(), 42);
    assert_eq!(builds.load(Ordering::SeqCst), 1);
}

/// `built` reports the pre-build state and flips only after the first `get`.
#[test]
fn built_is_false_until_first_get() {
    let lazy = Lazy::new(|| 7usize);
    assert!(!lazy.built());
    assert_eq!(*lazy.get(), 7);
    assert!(lazy.built());
}

/// Whichever thread asks first builds it; all of them see the same value and the builder runs once.
#[test]
fn concurrent_gets_build_once() {
    let builds = Arc::new(AtomicUsize::new(0));
    let lazy = Arc::new(Lazy::new({
        let builds = Arc::clone(&builds);
        move || {
            builds.fetch_add(1, Ordering::SeqCst);
            99usize
        }
    }));
    let handles: Vec<_> = (0..8)
        .map(|_| {
            let lazy = Arc::clone(&lazy);
            std::thread::spawn(move || *lazy.get())
        })
        .collect();
    let results: Vec<usize> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(results.iter().all(|&v| v == 99), "divergent values: {results:?}");
    assert_eq!(builds.load(Ordering::SeqCst), 1);
}