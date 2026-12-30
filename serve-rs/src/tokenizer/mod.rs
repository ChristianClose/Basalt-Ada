//! Byte-level BPE and SentencePiece tokenization, pre-tokenization, and streaming UTF-8 decoding.
#![allow(dead_code)]

#[allow(unused_imports)]
use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, RwLock};
#[allow(unused_imports)]
use fancy_regex::Regex as FancyRegex;
#[allow(unused_imports)]
use regex::Regex;
#[allow(unused_imports)]
use crate::model_file::ModelFile;

mod decode;
mod bpe;
mod pretok;
mod encode;

#[allow(unused_imports)]
pub use decode::*;
#[allow(unused_imports)]
pub use bpe::*;
#[allow(unused_imports)]
pub use pretok::*;
#[allow(unused_imports)]
pub use encode::*;

/// A `System` allocator wrapper that counts allocations on the current thread while enabled.
/// Test-build only (`#[cfg(test)]`): the release binary keeps `System` untouched. It exists so
/// `rank_lookups_do_not_allocate_strings` can prove the BPE hot path stopped allocating per
/// rank lookup.
#[cfg(test)]
mod counting_alloc {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ENABLED: Cell<bool> = const { Cell::new(false) };
        static COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub struct CountingAlloc;

    unsafe impl GlobalAlloc for CountingAlloc {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.alloc(layout)
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            System.dealloc(ptr, layout);
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.realloc(ptr, layout, new_size)
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if ENABLED.with(|e| e.get()) {
                COUNT.with(|c| c.set(c.get() + 1));
            }
            System.alloc_zeroed(layout)
        }
    }

    /// Starts counting on this thread, resetting the count to zero.
    pub fn enable() {
        ENABLED.with(|e| e.set(true));
        COUNT.with(|c| c.set(0));
    }

    /// Stops counting and returns the allocations made since `enable`.
    pub fn count_and_disable() -> usize {
        ENABLED.with(|e| e.set(false));
        COUNT.with(|c| c.get())
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOC: counting_alloc::CountingAlloc = counting_alloc::CountingAlloc;

#[cfg(test)]
#[path = "../../test/test_tokenizer.rs"]
mod tests;
