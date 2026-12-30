use super::*;
use std::collections::HashMap;

/// A fake GPU-memory source: a fixed process list per GPU + a command-name function, standing in
/// for NVML + `/proc` (Python mocks `vram.processes` + `vram._command`).
struct Fake {
    rows: HashMap<u32, Vec<(u32, Option<u64>)>>,
}
impl Fake {
    fn new(rows: &[(u32, Vec<(u32, Option<u64>)>)]) -> Fake {
        Fake {
            rows: rows.iter().cloned().collect(),
        }
    }
}
impl GpuMemory for Fake {
    fn processes(&self, index: u32) -> Vec<(u32, Option<u64>)> {
        self.rows.get(&index).cloned().unwrap_or_default()
    }
    fn command(&self, pid: u32) -> String {
        format!("cmd{pid}")
    }
}

const GIB: u64 = 1 << 30;

/// test_vram.py::ProcessMemory::test_a_listed_process_sums_its_cards
#[test]
fn a_listed_process_sums_its_cards() {
    let src = Fake::new(&[
        (0, vec![(10, Some(3 * GIB)), (7, Some(1 * GIB))]),
        (1, vec![(7, Some(2 * GIB))]),
    ]);
    let by = process_by_gpu_with(&src, 7, &[0, 1]).unwrap();
    assert_eq!(by.get(&0), Some(&1024));
    assert_eq!(by.get(&1), Some(&2048));
    assert_eq!(process_mib_with(&src, 7, &[0, 1]), Some(3072));
}

/// test_vram.py::ProcessMemory::test_an_unlisted_process_is_unknown_not_zero
#[test]
fn an_unlisted_process_is_unknown_not_zero() {
    let src = Fake::new(&[(0, vec![(10, Some(3 * GIB))])]);
    assert_eq!(process_by_gpu_with(&src, 7, &[0]), None);
    assert_eq!(process_mib_with(&src, 7, &[0]), None);
    let empty = Fake::new(&[(0, vec![])]);
    assert_eq!(process_mib_with(&empty, 7, &[0]), None);
}

/// test_vram.py::ProcessMemory::test_an_unreadable_amount_is_unknown
#[test]
fn an_unreadable_amount_is_unknown() {
    let src = Fake::new(&[(0, vec![(7, None)])]);
    assert_eq!(process_mib_with(&src, 7, &[0]), None);
}

/// test_vram.py::ProcessMemory::test_holders_say_when_a_size_is_unreadable
#[test]
fn holders_say_when_a_size_is_unreadable() {
    let src = Fake::new(&[(0, vec![(7, None), (8, Some(2 * GIB))])]);
    let text = holders_with(&src, &[0], None, u32::MAX);
    assert_eq!(
        text,
        "pid 7 (cmd7) an unreadable amount on GPU 0; pid 8 (cmd8) 2.0 GiB on GPU 0"
    );
}

/// holders skip the ignored pid and the sampler's own pid.
#[test]
fn holders_skip_the_ignored_and_own_pid() {
    let src = Fake::new(&[(0, vec![(7, Some(GIB)), (8, Some(GIB)), (9, Some(GIB))])]);
    // ignore 7, self pid 8 -> only 9 remains
    let text = holders_with(&src, &[0], Some(7), 8);
    assert_eq!(text, "pid 9 (cmd9) 1.0 GiB on GPU 0");
    // ignore nothing, self pid 9 -> 7 and 8 remain
    let text = holders_with(&src, &[0], None, 9);
    assert_eq!(text, "pid 7 (cmd7) 1.0 GiB on GPU 0; pid 8 (cmd8) 1.0 GiB on GPU 0");
}

/// test_vram.py::ProcessMemory::test_the_not_available_marker_reads_as_unknown
#[test]
fn the_not_available_marker_reads_as_unknown() {
    assert_eq!(NOT_AVAILABLE, u64::MAX);
}

/// The command-line parser: the first three NUL-separated words, empties dropped.
#[test]
fn command_takes_the_first_three_words() {
    assert_eq!(command_in("python\0-m\0foo\0bar\0", 1), "python -m foo");
    // empty / only separators -> "pid N"
    assert_eq!(command_in("", 5), "pid 5");
    assert_eq!(command_in("\0\0\0", 6), "pid 6");
    // the first three slots, then empties dropped
    assert_eq!(command_in("a\0\0b\0c\0", 9), "a b");
}

/// The 80-character cut, by characters not bytes.
#[test]
fn command_cuts_to_eighty_characters() {
    let long = "x".repeat(100);
    assert_eq!(command_in(&format!("{long}\0\0\0"), 1).chars().count(), 80);
    let wide = "é".repeat(90);
    assert_eq!(command_in(&format!("{wide}\0"), 1).chars().count(), 80);
}

// ---- live NVML (this host carries an NVML GPU); they pass trivially without one ----

fn nvml_here() -> bool {
    Nvml::new(0).ok()
}

/// The reader opens GPU 0 and reports the card's memory on a machine with an NVML GPU.
#[test]
fn the_reader_sees_a_real_gpu() {
    if !nvml_here() {
        return;
    }
    let nv = Nvml::new(0);
    assert!(nv.ok());
    let (total, free, _used) = nv.memory_info().expect("memory info");
    assert!(total > 0);
    assert!(free <= total);
    let _ = nv.compute_processes();
}

/// gpu_count + free_mib + processes agree with the reader on a real GPU.
#[test]
fn gpu_count_and_free_mib_read_the_card() {
    if !nvml_here() {
        return;
    }
    assert!(gpu_count() >= 1);
    assert!(free_mib(0).is_some());
    let _ = processes(0);
}

/// command() of a live pid returns a non-empty string (its own cmdline).
#[test]
fn command_of_a_live_pid() {
    let me = std::process::id();
    assert!(!command(me).is_empty());
}
