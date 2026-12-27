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
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::time::Duration;

    /// The probe's work: counts how many run at once (to prove the fan-out is real and bounded), then
    /// doubles the item — mirroring `test_startup.py::Probes::test_parallel_map_keeps_order_and_is_bounded`.
    #[test]
    fn keeps_order_and_is_bounded() {
        let state = Arc::new(Mutex::new((0usize, 0usize))); // (live, peak)
        let work = |x: &usize| -> Result<usize, String> {
            {
                let mut s = state.lock().unwrap();
                s.0 += 1;
                if s.1 < s.0 {
                    s.1 = s.0;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
            state.lock().unwrap().0 -= 1;
            Ok(x * 2)
        };
        let items: Vec<usize> = (0..12).collect();
        let out = parallel_map_with(work, &items, 3).unwrap();
        assert_eq!(out, (0..12).map(|x| x * 2).collect::<Vec<_>>());
        let peak = state.lock().unwrap().1;
        assert!(peak <= 3, "peak {peak} exceeds the worker bound");
        assert!(peak > 1, "peak {peak} shows the probes did not run at once");
    }

    /// Mirrors `test_startup.py::Probes::test_parallel_map_raises_the_first_error_in_order`: items 2 and 4
    /// both fail, but the LOWER index's error is the one surfaced, and only after everything has run.
    #[test]
    fn raises_the_first_error_in_order() {
        let ran = Arc::new(AtomicUsize::new(0));
        let work = |x: &usize| -> Result<usize, String> {
            ran.fetch_add(1, Ordering::SeqCst);
            if *x == 2 || *x == 4 {
                Err(format!("bad {x}"))
            } else {
                Ok(*x)
            }
        };
        let items: Vec<usize> = (0..6).collect();
        let err = parallel_map_with(work, &items, 3).unwrap_err();
        assert_eq!(err, "bad 2");
        // Every item still ran even though an early one failed.
        assert_eq!(ran.load(Ordering::SeqCst), 6);
    }

    /// A single-item list takes the sequential path and still returns the value.
    #[test]
    fn a_single_item_is_mapped_sequentially() {
        let work = |x: &usize| -> Result<usize, String> { Ok(x * 2) };
        assert_eq!(parallel_map_with(work, &[21], 4).unwrap(), vec![42]);
        assert_eq!(parallel_map_with(work, &[] as &[usize], 4).unwrap(), Vec::<usize>::new());
    }

    /// The production entry point uses the machine's parallelism and keeps order.
    #[test]
    fn parallel_map_uses_machine_parallelism_and_keeps_order() {
        let work = |x: &usize| -> Result<usize, String> { Ok(x * 2) };
        let items: Vec<usize> = (0..64).collect();
        let out = parallel_map(work, &items).unwrap();
        assert_eq!(out, (0..64).map(|x| x * 2).collect::<Vec<_>>());
    }
}