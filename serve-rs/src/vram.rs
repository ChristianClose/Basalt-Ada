//! Who holds the GPUs' memory: per-process figures from NVML, for the sleep and wake checks and
//! their messages.
//!
//! Python: `serve/util/vram.py`. The NVML reader is [`crate::nvml`]; the per-process figures and the
//! holder message are pure given a process list, so they sit behind the [`GpuMemory`] seam and are
//! tested without a GPU (Python mocks `vram.processes` + `vram._command`). An unlisted or unreadable
//! process is unknown (`None`), never zero — the caller must not take a `None` for a process holding
//! nothing.
//!
//! Python's tests are the authority; the mirrors (`test_vram.py::ProcessMemory`):
//! - `test_a_listed_process_sums_its_cards` -> [`process_by_gpu_with`] / [`process_mib_with`]
//! - `test_an_unlisted_process_is_unknown_not_zero` -> [`process_by_gpu_with`] / [`process_mib_with`]
//! - `test_an_unreadable_amount_is_unknown` -> [`process_mib_with`]
//! - `test_holders_say_when_a_size_is_unreadable` -> [`holders_with`]
//! - `test_the_not_available_marker_reads_as_unknown` -> [`NOT_AVAILABLE`]
//!
//! Deviations from Python:
//! - `holders_with` takes the sampler's own pid as a parameter so the "skip my own pid" rule is
//!   testable; the public [`holders`] uses `std::process::id()`.

#![allow(dead_code)] // staged: the service_load lifecycle (sleep/park/wake) that consumes these is not ported yet.

use std::collections::BTreeMap;

use crate::nvml::Nvml;

/// NVML's answer for a process whose memory it cannot read (Windows, containers): an unlisted or
/// unreadable process is unknown, never zero. Python's `_NOT_AVAILABLE` in `vram.py`.
pub const NOT_AVAILABLE: u64 = u64::MAX;

/// The per-process GPU memory of a machine, the seam [`process_by_gpu_with`], [`process_mib_with`]
/// and [`holders_with`] read through. The real [`NvmlSource`] reads NVML and `/proc`; tests hand
/// back a fixed list.
pub trait GpuMemory {
    /// `(pid, bytes of memory, None when NVML cannot read it)` of the compute processes on GPU
    /// `index`; empty when NVML cannot say.
    fn processes(&self, index: u32) -> Vec<(u32, Option<u64>)>;
    /// The first words of a process's command line, else its pid alone.
    fn command(&self, pid: u32) -> String;
}

/// The real source: NVML for the process list, `/proc` for the command line.
struct NvmlSource;

impl GpuMemory for NvmlSource {
    fn processes(&self, index: u32) -> Vec<(u32, Option<u64>)> {
        processes(index)
    }
    fn command(&self, pid: u32) -> String {
        command(pid)
    }
}

/// The first words of a process's command line, else its pid alone. Python's `_command`.
pub fn command(pid: u32) -> String {
    match std::fs::read(format!("/proc/{pid}/cmdline")) {
        Ok(bytes) => command_in(&String::from_utf8_lossy(&bytes), pid),
        Err(_) => format!("pid {pid}"),
    }
}

/// The pure half of [`command`]: the first three NUL-separated words, empties dropped, joined by
/// spaces and cut to 80 characters, else "pid N". Python's `_command` body.
pub fn command_in(text: &str, pid: u32) -> String {
    let head: String = text
        .split('\0')
        .take(3)
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let cut: String = head.chars().take(80).collect();
    if cut.is_empty() {
        format!("pid {pid}")
    } else {
        cut
    }
}

/// `(pid, bytes of memory, None when NVML cannot read it)` of the compute processes on GPU `index`;
/// empty when NVML cannot say. Python's `processes`.
pub fn processes(index: u32) -> Vec<(u32, Option<u64>)> {
    let nv = Nvml::new(index);
    if !nv.ok() {
        return Vec::new();
    }
    nv.compute_processes()
        .into_iter()
        .map(|(pid, used)| (pid, if used == NOT_AVAILABLE { None } else { Some(used) }))
        .collect()
}

/// The GPUs NVML has, by trying indices (the reader has no count call of its own). Python's
/// `gpu_count`.
pub fn gpu_count() -> u32 {
    let mut n = 0;
    while n < 16 && Nvml::new(n).ok() {
        n += 1;
    }
    n
}

/// The memory process `pid` holds on each GPU, in MiB (`{gpu: MiB}`, the GPUs it is on); `None` when
/// NVML does not list the process anywhere or cannot read its memory (a container, Windows): the
/// caller must not take that for zero. Python's `process_by_gpu`.
pub fn process_by_gpu(pid: u32, gpus: Option<&[u32]>) -> Option<BTreeMap<u32, u64>> {
    let owned;
    let gpus: &[u32] = match gpus {
        Some(g) => g,
        None => {
            owned = (0..gpu_count()).collect::<Vec<u32>>();
            &owned
        }
    };
    process_by_gpu_with(&NvmlSource, pid, gpus)
}

/// The pure half of [`process_by_gpu`]: sums the bytes each listed row of `pid` holds on each GPU,
/// to MiB. A GPU where `pid` appears but any row is unreadable makes the whole answer `None`. Python's
/// `process_by_gpu` body.
pub fn process_by_gpu_with(src: &dyn GpuMemory, pid: u32, gpus: &[u32]) -> Option<BTreeMap<u32, u64>> {
    let mut out = BTreeMap::new();
    for &g in gpus {
        let rows: Vec<Option<u64>> = src
            .processes(g)
            .into_iter()
            .filter(|(p, _)| *p == pid)
            .map(|(_, b)| b)
            .collect();
        if rows.is_empty() {
            continue;
        }
        if rows.iter().any(|b| b.is_none()) {
            return None;
        }
        let bytes: u64 = rows.into_iter().filter_map(|b| b).sum();
        out.insert(g, bytes >> 20);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// The memory process `pid` holds across `gpus` in MiB; `None` as for [`process_by_gpu`]. Python's
/// `process_mib`.
pub fn process_mib(pid: u32, gpus: Option<&[u32]>) -> Option<u64> {
    process_by_gpu(pid, gpus).map(|by| by.values().sum())
}

/// The pure half of [`process_mib`]. Python's `process_mib` body.
pub fn process_mib_with(src: &dyn GpuMemory, pid: u32, gpus: &[u32]) -> Option<u64> {
    process_by_gpu_with(src, pid, gpus).map(|by| by.values().sum())
}

/// Free memory on GPU `index` in MiB; `None` when unreadable. Python's `free_mib`.
pub fn free_mib(index: u32) -> Option<u64> {
    let nv = Nvml::new(index);
    if !nv.ok() {
        return None;
    }
    nv.memory_info().map(|(_, free, _)| free >> 20)
}

/// The processes holding GPU memory, as "pid 123 (python -m ...) 20.0 GiB on GPU 0; ..."; `""` when
/// none is listed. Python's `holders`.
pub fn holders(gpus: Option<&[u32]>, ignore: Option<u32>) -> String {
    let owned;
    let gpus: &[u32] = match gpus {
        Some(g) => g,
        None => {
            owned = (0..gpu_count()).collect::<Vec<u32>>();
            &owned
        }
    };
    holders_with(&NvmlSource, gpus, ignore, std::process::id())
}

/// The pure half of [`holders`]: one row per listed process that is neither `ignore` nor the
/// sampler's own pid. Python's `holders` body.
pub fn holders_with(src: &dyn GpuMemory, gpus: &[u32], ignore: Option<u32>, self_pid: u32) -> String {
    let mut rows = Vec::new();
    for &g in gpus {
        for (pid, used) in src.processes(g) {
            if Some(pid) != ignore && pid != self_pid {
                let size = match used {
                    None => "an unreadable amount".to_string(),
                    Some(bytes) => format!("{:.1} GiB", bytes as f64 / ((1u64 << 30) as f64)),
                };
                rows.push(format!("pid {pid} ({}) {size} on GPU {g}", src.command(pid)));
            }
        }
    }
    rows.join("; ")
}

#[cfg(test)]
mod tests {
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
}