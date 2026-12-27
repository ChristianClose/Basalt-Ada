//! Whether an engine may be held asleep: the RAM its GPU state would take and the floor that leaves —
//! the faithful Rust port of the pure half of `serve/service_sleep.py`.
//!
//! The `/proc/meminfo` readers:
//! * [`meminfo_mib`] (`meminfo_mib`) — a field of /proc/meminfo in MiB; `None` where there is no such
//!   file, no such field, or a malformed value;
//! * [`available_ram_mib`] (`available_ram_mib`) — MemAvailable, in MiB.
//!
//! Python's tests are the authority; the meminfo readers are exercised directly here (the Python tests
//! mock them out — `test_sleep.py`, `test_pool_load.py`, `test_router_shutdown_races.py`).
//!
//! REMAINS (blocked): the `ServiceSleep` class — `park_refusal` (`park_refusal`) and `_sleep_fits`
//! (`_sleep_fits`) — need `used_vram_mib` + `_gpu_state_mib` + `SLEEP_RAM_MARGIN_MIB` (all in
//! `service_load.py`, unported) and `vram.process_mib` (the NVML FFI, p6-util). The seam that makes the
//! readers testable without the filesystem is [`meminfo_mib_in`], the parse over already-read text.
#![allow(dead_code)] // staged module: the ServiceSleep class is blocked on service_load + vram.

/// Python's `meminfo_mib`: a field of /proc/meminfo in MiB; `None` where there is no such file, no such
/// field, or a malformed value (`OSError`/`ValueError`/`IndexError` all become `None`). The file read is
/// the seam — [`meminfo_mib_in`] parses already-read contents so it tests without the filesystem.
pub fn meminfo_mib(field: &str) -> Option<u64> {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => meminfo_mib_in(&text, field),
        Err(_) => None, // OSError: no such file, or unreadable.
    }
}

/// The parse half of [`meminfo_mib`], over already-read `/proc/meminfo` contents. A line is the field's
/// when it starts with `field:`; the value is the second whitespace-separated token (`int(split()[1])`),
/// and a missing token or a non-number is `None` exactly where Python's `IndexError`/`ValueError` are.
pub fn meminfo_mib_in(text: &str, field: &str) -> Option<u64> {
    let prefix = format!("{field}:");
    for line in text.lines() {
        if line.starts_with(&prefix) {
            // int(line.split()[1]) >> 10 — the kilobyte value is the token right after "field:".
            let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
            return Some(kilobytes >> 10);
        }
    }
    None
}

/// Python's `available_ram_mib`: MemAvailable, in MiB.
pub fn available_ram_mib() -> Option<u64> {
    meminfo_mib("MemAvailable")
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO: &str = "MemTotal:       32768000 kB\n\
                           MemFree:         1234567 kB\n\
                           MemAvailable:   20000000 kB\n\
                           SwapCached:             0 kB\n";

    #[test]
    fn a_field_is_read_in_mebibytes() {
        // 20000000 kB >> 10 = 19531 MiB; the value is the token after "field:".
        assert_eq!(meminfo_mib_in(MEMINFO, "MemAvailable"), Some(19531));
        assert_eq!(meminfo_mib_in(MEMINFO, "MemTotal"), Some(32768000 >> 10));
        assert_eq!(meminfo_mib_in(MEMINFO, "SwapCached"), Some(0));
    }

    #[test]
    fn a_missing_field_is_none() {
        assert_eq!(meminfo_mib_in(MEMINFO, "MemUnavailable"), None);
        assert_eq!(meminfo_mib_in("", "MemAvailable"), None);
    }

    #[test]
    fn a_malformed_value_is_none() {
        // The value glued to the colon makes the second token "kB", which is not a number — Python's
        // int("kB") raises, so the field reads as None rather than as 0.
        assert_eq!(meminfo_mib_in("MemAvailable:20000000 kB\n", "MemAvailable"), None);
        // A field with no value at all: the second token is missing (Python's IndexError).
        assert_eq!(meminfo_mib_in("MemAvailable:\n", "MemAvailable"), None);
        // A non-numeric value.
        assert_eq!(meminfo_mib_in("MemAvailable:       many kB\n", "MemAvailable"), None);
    }

    #[test]
    fn a_field_prefix_must_be_exact() {
        // "MemAvailableFoo:" must not match the "MemAvailable" field (the prefix carries the colon).
        assert_eq!(meminfo_mib_in("MemAvailableFoo:      999 kB\n", "MemAvailable"), None);
        assert_eq!(meminfo_mib_in("MemAvailableFoo:      999 kB\n", "MemAvailableFoo"), Some(999 >> 10));
    }

    #[test]
    fn the_first_matching_line_wins() {
        // A duplicate field line: the first is what Python's loop returns.
        let text = "MemAvailable:       20480 kB\nMemAvailable:       40960 kB\n";
        assert_eq!(meminfo_mib_in(text, "MemAvailable"), Some(20));
    }
}