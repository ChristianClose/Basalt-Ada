//! A value built on first use, once, by whichever thread asks first — a port of `serve/util/lazy.py`.
//!
//! Python's `Lazy` is textbook double-checked locking: `get` checks a `done` flag, takes a lock, re-checks,
//! then builds. Rust's [`OnceLock`] is exactly that pattern, so the built value lives in one. The builder
//! itself is kept in a separate `Mutex<Option<F>>` and consumed by the first build, which keeps `get`'s
//! no-argument signature (Python stores `self._make` and clears it after building for the same reason).

#![allow(dead_code)] // TODO(p4-router-service): server.py builds its tokenizer/template through it.

use std::sync::{Mutex, OnceLock};

/// A value built on first use, once, by whichever thread asks first.
pub struct Lazy<T, F>
where
    F: FnOnce() -> T,
{
    /// The builder, consumed by the first [`Lazy::get`].
    make: Mutex<Option<F>>,
    /// The built value.
    value: OnceLock<T>,
}

impl<T, F> Lazy<T, F>
where
    F: FnOnce() -> T,
{
    /// Wrap `make`; nothing is built until the first [`Lazy::get`].
    pub fn new(make: F) -> Self {
        Self {
            make: Mutex::new(Some(make)),
            value: OnceLock::new(),
        }
    }

    /// The built value, building it on the first call.
    ///
    /// Mirrors `Lazy.get`: the fast path is `OnceLock`'s own initialized check; the builder is taken out
    /// of its slot exactly once, and — like Python — is held while it runs, so a builder that re-enters
    /// `get` deadlocks rather than recursing.
    pub fn get(&self) -> &T {
        self.value.get_or_init(|| {
            self.make
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
                .expect("Lazy::get ran the builder more than once")()
        })
    }

    /// Whether the value has been built yet.
    pub fn built(&self) -> bool {
        self.value.get().is_some()
    }
}

#[cfg(test)]
mod tests {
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
}