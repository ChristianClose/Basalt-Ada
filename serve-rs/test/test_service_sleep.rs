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
