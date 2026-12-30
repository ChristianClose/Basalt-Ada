//! Run independent engine probes at once — a port of `serve/util/parallel.py`.
//!
//! [`parallel_map`] applies `f` to every item on at most as many threads as there are CPUs, keeps the
//! results in the order of `items`, and — once all have finished — surfaces the first exception in that
//! order (a lower-index failure wins even if a later one failed first in time). This is the engine's
//! flag-probe / model-plan fan-out: every distinct probe runs concurrently so start-up is not serialized.
//!
//! The worker count is split out into [`parallel_map_with`] so the bounded/order/error behaviour is
//! unit-testable without patching the machine's CPU count (Python's tests mock `os.cpu_count`).

#![allow(dead_code)] // TODO(p6-startup): the engine flag probes + model plans consume it.

use std::thread::available_parallelism;

/// `[f(x) for x in items]`, run on at most as many threads as there are CPUs; the results keep the
/// order of `items`, and the first exception (in that order) is raised once all have finished.
pub fn parallel_map<T, U, E, F>(f: F, items: &[T]) -> Result<Vec<U>, E>
where
    F: Fn(&T) -> Result<U, E> + Sync,
    T: Sync,
    U: Send,
    E: Send,
{
    let workers = available_parallelism().map(|n| n.get()).unwrap_or(1);
    parallel_map_with(f, items, workers)
}

/// [`parallel_map`] with an explicit worker count (the testable core; Python hides this behind
/// `os.cpu_count`). `workers` is clamped to `[1, items.len()]`.
pub fn parallel_map_with<T, U, E, F>(f: F, items: &[T], workers: usize) -> Result<Vec<U>, E>
where
    F: Fn(&T) -> Result<U, E> + Sync,
    T: Sync,
    U: Send,
    E: Send,
{
    // Fewer than two items: nothing to fan out, and a sequential map already raises in order.
    if items.len() < 2 {
        let mut out = Vec::with_capacity(items.len());
        for x in items {
            out.push(f(x)?);
        }
        return Ok(out);
    }

    let workers = workers.clamp(1, items.len());
    let chunk_size = items.len().div_ceil(workers);
    // Share `f` by reference: every worker reads it through one `&F`, which is why `F: Sync` is enough
    // (the closure's own captures are shared, not cloned per thread).
    let f = &f;

    // Each worker owns one contiguous slice and returns its results; joining the handles in chunk order
    // reassembles the output in `items` order. Every slice runs to completion (map does not short-circuit),
    // so a failure in an early item does not stop a later one — matching "raised once all have finished".
    let mut results: Vec<Result<U, E>> = Vec::with_capacity(items.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in items.chunks(chunk_size) {
            handles.push(scope.spawn(move || chunk.iter().map(|x| f(x)).collect::<Vec<Result<U, E>>>()));
        }
        for handle in handles {
            results.extend(handle.join().expect("parallel_map worker panicked"));
        }
    });

    // Surface the first failure in index order; if every item succeeded, hand back the values.
    let mut out = Vec::with_capacity(results.len());
    for result in results {
        out.push(result?);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "../test/test_parallel.rs"]
mod tests;
