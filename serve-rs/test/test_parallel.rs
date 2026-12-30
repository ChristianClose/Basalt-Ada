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
