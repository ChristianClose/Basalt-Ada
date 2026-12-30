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
#[path = "../test/test_lazy.rs"]
mod tests;