//! Hardware readings for GET /metrics, sampled once a second on a background thread.
//!
//! Python: `serve/util/telemetry.py`. The NVML half (`_load_nvml`, `_Nvml`, `THROTTLE_REASONS`,
//! `gpu_reader`) lives in [`nvml`](crate::nvml); this module carries the rest — the sampler's
//! constants and rounding, the /proc CPU/RAM reader ([`CpuRamFallback`]), the machine's card
//! enumeration ([`machine_cards`]), the [`GpuReader`] seam cards are read through, and the
//! [`Telemetry`] sampler itself (sample/record/snapshot/current + the 1 s background thread).
//!
//! Python's tests are the authority (test_metrics.py::PerGpu, test_gpu_history.py,
//! test_config_edit.py::test_the_cards_of_this_machine). The sampler's `now`/`history`/`static` are
//! Python dicts, so they are modelled as `serde_json::Map`/`Value` (the crate's `preserve_order`
//! feature keeps the key order Python's insertion-ordered dicts have). Deviations from Python:
//! - [`r2`] and the card `gib` round halves away from zero (`.round()`); Python's `round` is
//!   banker's rounding. No figure in the tests lands on a half.
//! - `CpuRamFallback` reads `/proc` directly; the pure parsers ([`times_in`], [`ram_in`],
//!   [`cpu_between`], [`cpu_name_in`]) are the test seams Python's file mocks stand in for.
//! - A GPU reader that cannot be read returns default (all-`None`) readings rather than raising;
//!   Python's `read()` raises and `sample()` catches, the figures are the same. Python's defensive
//!   `except` around `g.read()`, `extra()` and `tick()` ("telemetry must never take the server
//!   down") is carried by `catch_unwind`, so a panicking closure degrades the same way.
//! - There is no psutil in Rust: CPU/RAM come from `/proc` (Python's fallback path), the disk read
//!   rate from `/proc/diskstats`, and `cpu_cores` (per-logical-CPU load) is left `None`.
//! - `cpu_name`'s `platform.processor()` fallback is left to the OS; `/proc/cpuinfo` is the live
//!   path on Linux.

#![allow(dead_code)] // staged: the router/service wiring that constructs the sampler is not ported yet.

use crate::nvml::{GpuReadings, Nvml};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// How many samples of history are kept — one second each, so 60 s. Python's `HISTORY`.
pub const HISTORY: usize = 60;

/// The per-card figures the sampler copies out of a reader's `read()`. Python's `GPU_KEYS`.
pub const GPU_KEYS: [&str; 14] = [
    "util",
    "mem_used",
    "mem_total",
    "temp",
    "power",
    "power_limit",
    "pcie_gen",
    "pcie_gen_max",
    "pcie_width",
    "pcie_rx_mb",
    "pcie_tx_mb",
    "sm_clock",
    "mem_clock",
    "throttle",
];

/// The server's own speeds, kept as history. Python's `SERIES`.
pub const SERIES: [&str; 3] = ["tok_s", "prefill_tok_s_mean", "disk_read_mb"];

/// The per-card figures kept as history. Python's `GPU_SERIES`.
pub const GPU_SERIES: [&str; 6] = ["util", "power", "temp", "mem_used", "pcie_rx_mb", "pcie_tx_mb"];

/// Round to two decimal places — every history value passes through this. Python's `_r2`.
pub fn r2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

// ---------------------------------------------------------------------------
// The CPU's name
// ---------------------------------------------------------------------------

/// The pure half of `_cpu_name`: the first `model name` line's value, trimmed.
pub fn cpu_name_in(text: &str) -> Option<String> {
    for line in text.lines() {
        if line.starts_with("model name") {
            if let Some((_key, value)) = line.split_once(':') {
                return Some(value.trim().to_string());
            }
        }
    }
    None
}

/// The CPU's marketing name; `/proc/cpuinfo` on Linux. Python's `_cpu_name`.
pub fn cpu_name() -> Option<String> {
    std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| cpu_name_in(&t))
}

// ---------------------------------------------------------------------------
// CPU / RAM without psutil
// ---------------------------------------------------------------------------

/// The pure half of `_CpuRamFallback._times`: the first `/proc/stat` line's idle+iowait and total
/// jiffies. A line with fewer than five numeric fields (or none at all) is `None`.
pub fn times_in(text: &str) -> Option<(u64, u64)> {
    let first = text.lines().next()?;
    let mut fields = Vec::new();
    for word in first.split_whitespace().skip(1) {
        fields.push(word.parse::<u64>().ok()?);
    }
    if fields.len() < 5 {
        return None;
    }
    let idle = fields[3] + fields[4];
    let total: u64 = fields.iter().sum();
    Some((idle, total))
}

/// The pure half of `_CpuRamFallback.cpu`: the busy share between two `/proc/stat` readings, as a
/// percentage clamped to [0, 100]; `None` when no ticks passed between them. Python's `cpu`.
pub fn cpu_between(prev: (u64, u64), cur: (u64, u64)) -> Option<f64> {
    let d_total = cur.1 as f64 - prev.1 as f64;
    if d_total == 0.0 {
        return None;
    }
    let pct = 100.0 * (1.0 - (cur.0 as f64 - prev.0 as f64) / d_total);
    Some(pct.max(0.0).min(100.0))
}

/// The pure half of `_CpuRamFallback.ram`: (RAM used, total RAM) in bytes from `/proc/meminfo`;
/// `(None, None)` when either figure is missing. Python's `ram`.
pub fn ram_in(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total: Option<u64> = None;
    let mut avail: Option<u64> = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let kb: Option<u64> = value.split_whitespace().next().and_then(|x| x.parse().ok());
        match key.trim() {
            "MemTotal" => total = kb,
            "MemAvailable" => avail = kb,
            _ => {}
        }
    }
    match (total, avail) {
        (Some(t), Some(a)) => {
            let t = t * 1024;
            let a = a * 1024;
            (Some(t - a), Some(t))
        }
        _ => (None, None),
    }
}

/// CPU load and RAM read straight from `/proc`. Python's `_CpuRamFallback`.
pub struct CpuRamFallback {
    prev: Option<(u64, u64)>,
}

/// Read `/proc/stat`'s first line as (idle+iowait, total) jiffies. Python's `_times`.
fn read_times() -> Option<(u64, u64)> {
    std::fs::read_to_string("/proc/stat").ok().and_then(|t| times_in(&t))
}

impl CpuRamFallback {
    /// Python's `_CpuRamFallback.__init__`: prime the previous `/proc/stat` reading so the first
    /// [`cpu`](CpuRamFallback::cpu) call measures from now.
    pub fn new() -> CpuRamFallback {
        CpuRamFallback { prev: read_times() }
    }

    /// The overall CPU load percentage since the last call. Python's `cpu`.
    pub fn cpu(&mut self) -> Option<f64> {
        let cur = read_times();
        let prev = self.prev.take();
        self.prev = cur;
        match (prev, cur) {
            (Some(p), Some(c)) => cpu_between(p, c),
            _ => None,
        }
    }

    /// (RAM used, total RAM) in bytes. Python's `ram`.
    pub fn ram(&self) -> (Option<u64>, Option<u64>) {
        match std::fs::read_to_string("/proc/meminfo") {
            Ok(text) => ram_in(&text),
            Err(_) => (None, None),
        }
    }
}

// ---------------------------------------------------------------------------
// The GPU reader seam
// ---------------------------------------------------------------------------

/// A card the sampler can read. Python's `gpu_reader` / `_Nvml` public surface; the test factories
/// (test_metrics.py's `FakeGpu`) stand in for NVML. `Send` so the sampler can hand its cards to the
/// background sampling thread.
pub trait GpuReader: Send {
    fn ok(&self) -> bool;
    fn name(&self) -> Option<String>;
    fn read(&self) -> GpuReadings;
    fn driver_version(&self) -> Option<String>;
    fn cuda_version(&self) -> Option<String>;
    fn bus_id(&self) -> Option<String>;
}

impl GpuReader for Nvml {
    fn ok(&self) -> bool {
        Nvml::ok(self)
    }
    fn name(&self) -> Option<String> {
        Nvml::name(self)
    }
    fn read(&self) -> GpuReadings {
        Nvml::read(self)
    }
    fn driver_version(&self) -> Option<String> {
        Nvml::driver_version(self)
    }
    fn cuda_version(&self) -> Option<String> {
        Nvml::cuda_version(self)
    }
    fn bus_id(&self) -> Option<String> {
        Nvml::bus_id(self)
    }
}

/// The default reader: card `index`'s NVML readings. Python's `gpu_reader`.
pub fn gpu_reader(index: u32) -> Box<dyn GpuReader> {
    Box::new(Nvml::new(index))
}

// ---------------------------------------------------------------------------
// The machine's cards
// ---------------------------------------------------------------------------

/// One card a `gpu` setting can name: its position in the list, its trimmed name, its size. Python's
/// `machine_cards` row.
#[derive(Debug, Clone, PartialEq)]
pub struct CardInfo {
    pub index: u32,
    pub name: String,
    pub gib: Option<u64>,
}

/// The pure half of `machine_cards`: the card numbers to read. `None` (-> no cards) when the
/// environment named them by UUID or left them empty; `0..count` when `CUDA_VISIBLE_DEVICES` is
/// unset and NVML is asked how many cards there are. Python's `machine_cards` head.
pub fn visible_numbers(visible: Option<&str>, count: u32) -> Option<Vec<u32>> {
    match visible {
        None => Some((0..count).collect()),
        Some(v) => {
            let parts: Vec<&str> = v.split(',').collect();
            let all_digits = !parts.is_empty()
                && parts.iter().all(|x| {
                    let t = x.trim();
                    !t.is_empty() && t.chars().all(|c| c.is_ascii_digit())
                });
            if all_digits {
                Some(parts.iter().map(|x| x.trim().parse().unwrap_or(0)).collect())
            } else {
                None
            }
        }
    }
}

/// The pure half of `machine_cards`: read each numbered card through `factory`, keeping the ones
/// that are ok, trimming the vendor prefixes and rounding the size to GiB. Python's `machine_cards`
/// body.
pub fn machine_cards_in<F>(numbers: &[u32], factory: F) -> Vec<CardInfo>
where
    F: Fn(u32) -> Box<dyn GpuReader>,
{
    let mut out = Vec::new();
    for (place, &number) in numbers.iter().enumerate() {
        let card = factory(number);
        if card.ok() {
            let total = card.read().mem_total;
            let base = card.name().unwrap_or_else(|| "GPU".to_string());
            let name = base.strip_prefix("NVIDIA ").unwrap_or(&base);
            let name = name.strip_prefix("GeForce ").unwrap_or(name);
            let gib = total
                .filter(|&t| t != 0)
                .map(|t| ((t as f64) / (1u64 << 30) as f64).round() as u64);
            out.push(CardInfo {
                index: place as u32,
                name: name.to_string(),
                gib,
            });
        }
    }
    out
}

/// Every card a `gpu` setting can name, in use or not; `[]` when they are not known. Python's
/// `machine_cards`.
pub fn machine_cards(factory: impl Fn(u32) -> Box<dyn GpuReader>) -> Vec<CardInfo> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let count = if visible.is_none() {
        crate::nvml::device_count()
    } else {
        0
    };
    match visible_numbers(visible.as_deref(), count) {
        Some(numbers) => machine_cards_in(&numbers, factory),
        None => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// The sampler's pure helpers
// ---------------------------------------------------------------------------

/// Round a JSON number the way `_r2` rounds a history value: floats to two places, anything else
/// (ints, null) unchanged. Python's `_r2`.
fn r2_value(v: &Value) -> Value {
    if let Value::Number(n) = v {
        if n.is_f64() {
            if let Some(f) = n.as_f64() {
                return serde_json::Number::from_f64(r2(f))
                    .map(Value::Number)
                    .unwrap_or(Value::Null);
            }
        }
    }
    v.clone()
}

/// Push `v` onto a bounded history deque, dropping the oldest past `HISTORY`. Python's
/// `deque(maxlen=HISTORY)`.
fn push_hist<T>(dq: &mut VecDeque<T>, v: T) {
    if dq.len() == HISTORY {
        dq.pop_front();
    }
    dq.push_back(v);
}

fn opt_u32(v: Option<u32>) -> Value {
    v.map(|x| Value::from(x as u64)).unwrap_or(Value::Null)
}
fn opt_u64(v: Option<u64>) -> Value {
    v.map(Value::from).unwrap_or(Value::Null)
}
fn opt_f64(v: Option<f64>) -> Value {
    v.and_then(serde_json::Number::from_f64)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

/// The pure half of `_cpu_name`'s `cores` figure: the physical core count, from the unique
/// (physical id, core id) pairs in `/proc/cpuinfo`. There is no psutil `cpu_count(logical=False)`
/// in Rust, so this is the /proc equivalent; `None` when the file carries no such pairs.
pub fn physical_cores_in(text: &str) -> Option<u32> {
    let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
    let mut phys: Option<String> = None;
    let mut core: Option<String> = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let v = value.trim();
        match key.trim() {
            "physical id" => {
                phys = Some(v.to_string());
                core = None;
            }
            "core id" => core = Some(v.to_string()),
            _ => {}
        }
        if let (Some(p), Some(c)) = (&phys, &core) {
            seen.insert((p.clone(), c.clone()));
        }
    }
    if seen.is_empty() {
        None
    } else {
        Some(seen.len() as u32)
    }
}

/// The pure half of the page-cache figure: `Cached` from `/proc/meminfo`, in bytes. Python reads
/// it from psutil's `virtual_memory().cached`; there is no psutil here, so it comes from /proc.
pub fn ram_cached_in(text: &str) -> Option<u64> {
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key.trim() == "Cached" {
            return value
                .split_whitespace()
                .next()
                .and_then(|x| x.parse::<u64>().ok())
                .map(|kb| kb * 1024);
        }
    }
    None
}

/// Whether a `/proc/diskstats` device name is a partition (so the whole disk is counted, not it).
/// `nvme0n1p1` / `mmcblk0p1` end in `p<digits>`; `sda1` / `vdb2` / `xvda1` are a device prefix +
/// a letter + digits. `nvme0n1` / `sda` / `mmcblk0` are whole disks.
fn is_partition(name: &str) -> bool {
    let last_is_digit = name
        .as_bytes()
        .last()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(false);
    if !last_is_digit {
        return false;
    }
    let base = name.trim_end_matches(|c: char| c.is_ascii_digit());
    if base.ends_with('p') {
        return true;
    }
    for prefix in ["xvd", "sd", "vd", "hd"] {
        if let Some(rest) = name.strip_prefix(prefix) {
            let b = rest.as_bytes();
            if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1..].iter().all(|c| c.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

/// The pure half of the disk source: total bytes read across the real block devices in
/// `/proc/diskstats`. Field 6 (0-based) is sectors read; a sector is 512 bytes. Partitions and
/// virtual devices (loop/ram/zram/dm-/sr) are skipped so each disk counts once. `None` when the
/// file lists no real device. Python reads this from psutil's `disk_io_counters().read_bytes`.
pub fn diskstats_read_bytes_in(text: &str) -> Option<u64> {
    let mut total: u64 = 0;
    let mut found = false;
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 6 {
            continue;
        }
        let name = f[2];
        if name.starts_with("loop")
            || name.starts_with("ram")
            || name.starts_with("zram")
            || name.starts_with("dm-")
            || name.starts_with("sr")
        {
            continue;
        }
        if is_partition(name) {
            continue;
        }
        let sectors: u64 = f[5].parse().ok()?;
        total = total.saturating_add(sectors.saturating_mul(512));
        found = true;
    }
    if found {
        Some(total)
    } else {
        None
    }
}

/// The disk's total read bytes from `/proc/diskstats`.
fn proc_disk_read_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/diskstats").ok().and_then(|t| diskstats_read_bytes_in(&t))
}

/// Seconds since first use, monotonic (Python's `time.monotonic`).
fn monotonic_now() -> f64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static BASE: OnceLock<Instant> = OnceLock::new();
    let base = BASE.get_or_init(Instant::now);
    base.elapsed().as_secs_f64()
}

/// The pure half of `_disk`: the read rate in MB/s between two counters, clamped at 0 (a counter
/// that wrapped reads as 0). The new previous reading comes back alongside so the caller keeps it;
/// `None` on the first call or when the clock did not advance. Python's `_disk` body.
pub fn disk_rate(prev: Option<(f64, u64)>, t: f64, bytes: u64) -> (Option<(f64, u64)>, Option<f64>) {
    let next = Some((t, bytes));
    match prev {
        None => (next, None),
        Some(p) if t <= p.0 => (next, None),
        Some(p) => {
            let rate = ((bytes as f64 - p.1 as f64) / (t - p.0) / (1u64 << 20) as f64).max(0.0);
            (next, Some(rate))
        }
    }
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

type ExtraFn = Arc<dyn Fn() -> Map<String, Value> + Send + Sync>;
type TickFn = Arc<dyn Fn() + Send + Sync>;

/// The per-server-speed history (`SERIES`), one bounded deque each.
#[derive(Default)]
struct Hist {
    tok_s: VecDeque<Value>,
    prefill_tok_s_mean: VecDeque<Value>,
    disk_read_mb: VecDeque<Value>,
}

/// One card's per-figure history (`GPU_SERIES`), in that order so the snapshot keeps Python's key
/// order.
#[derive(Default)]
struct GpuHist {
    util: VecDeque<Value>,
    power: VecDeque<Value>,
    temp: VecDeque<Value>,
    mem_used: VecDeque<Value>,
    pcie_rx_mb: VecDeque<Value>,
    pcie_tx_mb: VecDeque<Value>,
}

impl GpuHist {
    fn pairs(&self) -> [(&str, &VecDeque<Value>); 6] {
        [
            ("util", &self.util),
            ("power", &self.power),
            ("temp", &self.temp),
            ("mem_used", &self.mem_used),
            ("pcie_rx_mb", &self.pcie_rx_mb),
            ("pcie_tx_mb", &self.pcie_tx_mb),
        ]
    }
    fn pairs_mut(&mut self) -> [(&str, &mut VecDeque<Value>); 6] {
        [
            ("util", &mut self.util),
            ("power", &mut self.power),
            ("temp", &mut self.temp),
            ("mem_used", &mut self.mem_used),
            ("pcie_rx_mb", &mut self.pcie_rx_mb),
            ("pcie_tx_mb", &mut self.pcie_tx_mb),
        ]
    }
}

/// The sampler's mutable state, guarded by one mutex (Python's `self.lock` + the attributes).
struct Inner {
    gpus: Vec<(u32, Box<dyn GpuReader>)>,
    fallback: CpuRamFallback,
    now: Value,
    hist: Hist,
    slot_hist: VecDeque<Vec<Value>>,
    gpu_hist: BTreeMap<u32, GpuHist>,
    mem_peak: BTreeMap<u32, u64>,
    disk_prev: Option<(f64, u64)>,
}

/// The `now` dict before the first sample: the sample's keys, all empty. Python's `__init__`.
fn initial_now() -> Value {
    let mut m = Map::new();
    m.insert("gpus".into(), Value::Array(vec![]));
    m.insert("cpu".into(), Value::Null);
    m.insert("cpu_cores".into(), Value::Null);
    m.insert("ram_used".into(), Value::Null);
    m.insert("ram_total".into(), Value::Null);
    m.insert("ram_cached".into(), Value::Null);
    m.insert("disk_read_mb".into(), Value::Null);
    Value::Object(m)
}

/// One card's readings as the `{index, *GPU_KEYS}` object a sample carries.
fn gpu_reading_value(index: u32, r: &GpuReadings) -> Value {
    let mut m = Map::new();
    m.insert("index".into(), Value::from(index as u64));
    m.insert("util".into(), opt_u32(r.util));
    m.insert("mem_used".into(), opt_u64(r.mem_used));
    m.insert("mem_total".into(), opt_u64(r.mem_total));
    m.insert("temp".into(), opt_u32(r.temp));
    m.insert("power".into(), opt_f64(r.power));
    m.insert("power_limit".into(), opt_f64(r.power_limit));
    m.insert("pcie_gen".into(), opt_u32(r.pcie_gen));
    m.insert("pcie_gen_max".into(), opt_u32(r.pcie_gen_max));
    m.insert("pcie_width".into(), opt_u32(r.pcie_width));
    m.insert("pcie_rx_mb".into(), opt_f64(r.pcie_rx_mb));
    m.insert("pcie_tx_mb".into(), opt_f64(r.pcie_tx_mb));
    m.insert("sm_clock".into(), opt_u32(r.sm_clock));
    m.insert("mem_clock".into(), opt_u32(r.mem_clock));
    m.insert(
        "throttle".into(),
        r.throttle.clone().map(Value::from).unwrap_or(Value::Null),
    );
    Value::Object(m)
}

/// The GPU + CPU/RAM/disk half of a sample (no `extra`). Python's `sample` body.
fn sample_base(st: &mut Inner) -> Value {
    let mut s = Map::new();
    let gpus: Vec<Value> = st
        .gpus
        .iter()
        .map(|(i, g)| {
            // Python: `try: r = g.read() except Exception: r = {}` — a card that panics reads as
            // nothing, and telemetry never takes the server down over it.
            let readings =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| g.read())).unwrap_or_default();
            gpu_reading_value(*i, &readings)
        })
        .collect();
    s.insert("gpus".into(), Value::Array(gpus));
    let cpu = st.fallback.cpu();
    let (ram_used, ram_total) = st.fallback.ram();
    let ram_cached = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| ram_cached_in(&t));
    s.insert("cpu".into(), opt_f64(cpu));
    s.insert("cpu_cores".into(), Value::Null);
    s.insert("ram_used".into(), opt_u64(ram_used));
    s.insert("ram_total".into(), opt_u64(ram_total));
    s.insert("ram_cached".into(), opt_u64(ram_cached));
    let disk_read_mb = match proc_disk_read_bytes() {
        Some(bytes) => {
            let (next, rate) = disk_rate(st.disk_prev.take(), monotonic_now(), bytes);
            st.disk_prev = next;
            rate
        }
        None => None,
    };
    s.insert("disk_read_mb".into(), opt_f64(disk_read_mb));
    Value::Object(s)
}

/// Fold `extra`'s keys into the sample (Python's `s.update(self.extra())`).
fn apply_extra(s: &mut Value, extra: &Option<ExtraFn>) {
    if let Some(extra) = extra {
        // Python: `try: s.update(self.extra()) except Exception: pass`.
        let map = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| extra())).ok();
        if let (Some(map), Some(obj)) = (map, s.as_object_mut()) {
            obj.extend(map);
        }
    }
}

/// Make sample `s` the current reading and add it to the history. Python's `record`.
fn record_once(st: &mut Inner, mut s: Value) {
    // each reading carries its card's high-water mark
    if let Some(gpus) = s.get_mut("gpus").and_then(Value::as_array_mut) {
        for g in gpus.iter_mut() {
            let index = g.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some(mem_used) = g.get("mem_used").and_then(Value::as_u64) {
                let peak = st.mem_peak.entry(index).or_insert(0);
                *peak = (*peak).max(mem_used);
            }
            if let Some(peak) = st.mem_peak.get(&index).copied() {
                if let Some(gobj) = g.as_object_mut() {
                    gobj.insert("mem_used_peak".into(), Value::from(peak));
                }
            }
        }
    }
    // the server's speeds + the disk rate become history
    let null = Value::Null;
    push_hist(&mut st.hist.tok_s, r2_value(s.get("tok_s").unwrap_or(&null)));
    push_hist(
        &mut st.hist.prefill_tok_s_mean,
        r2_value(s.get("prefill_tok_s_mean").unwrap_or(&null)),
    );
    push_hist(
        &mut st.hist.disk_read_mb,
        r2_value(s.get("disk_read_mb").unwrap_or(&null)),
    );
    // one series per slot; a sample from before a slot existed is None
    if s.get("slot_tok_s").is_some() {
        let rates: Vec<Value> = s
            .get("slot_tok_s")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(r2_value).collect())
            .unwrap_or_default();
        push_hist(&mut st.slot_hist, rates);
    }
    // each card's figures become history
    if let Some(gpus) = s.get("gpus").and_then(Value::as_array) {
        for g in gpus {
            let index = g.get("index").and_then(Value::as_u64).unwrap_or(0) as u32;
            if let Some(h) = st.gpu_hist.get_mut(&index) {
                for (key, dq) in h.pairs_mut() {
                    push_hist(dq, r2_value(g.get(key).unwrap_or(&null)));
                }
            }
        }
    }
    st.now = s;
}

/// Hardware readings for GET /metrics, sampled once a second on a background thread. Python's
/// `Telemetry`. `extra()` returns the server's own speeds; `gpu_indices` are the engine's cards
/// (NVML numbering); `tick()` runs after each sample.
pub struct Telemetry {
    st: Arc<Mutex<Inner>>,
    extra: Option<ExtraFn>,
    tick: Option<TickFn>,
    static_: Value,
    stopped: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Telemetry {
    /// The production sampler: card `index`'s NVML readings. Python's `Telemetry(...)` with the
    /// default `gpu_factory=gpu_reader`.
    pub fn start(
        gpu_indices: Option<Vec<u32>>,
        extra: Option<ExtraFn>,
        tick: Option<TickFn>,
    ) -> Telemetry {
        Telemetry::build(gpu_indices, extra, tick, |i| gpu_reader(i))
    }

    /// Build a sampler with an explicit card factory (the test seam Python's `gpu_factory` is).
    pub fn build(
        gpu_indices: Option<Vec<u32>>,
        extra: Option<ExtraFn>,
        tick: Option<TickFn>,
        gpu_factory: impl Fn(u32) -> Box<dyn GpuReader>,
    ) -> Telemetry {
        // dict.fromkeys(gpu_indices or [0]): dedupe, first-occurrence order
        let indices: Vec<u32> = {
            let src: Vec<u32> = gpu_indices.unwrap_or_else(|| vec![0]);
            let mut out: Vec<u32> = Vec::new();
            for i in src {
                if !out.contains(&i) {
                    out.push(i);
                }
            }
            out
        };
        let gpus: Vec<(u32, Box<dyn GpuReader>)> = indices
            .into_iter()
            .map(|i| (i, gpu_factory(i)))
            .filter(|(_, g)| g.ok())
            .collect();

        // the machine's details, read once
        let first = gpus.first().map(|(_, g)| g.as_ref());
        let static_gpus: Vec<Value> = gpus
            .iter()
            .map(|(i, g)| {
                let mut m = Map::new();
                m.insert("index".into(), Value::from(*i as u64));
                m.insert("name".into(), g.name().map(Value::from).unwrap_or(Value::Null));
                m.insert("bus".into(), g.bus_id().map(Value::from).unwrap_or(Value::Null));
                Value::Object(m)
            })
            .collect();
        let physical_cores =
            std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| physical_cores_in(&t));
        let mut static_ = Map::new();
        static_.insert("gpus".into(), Value::Array(static_gpus));
        static_.insert("cpu_name".into(), cpu_name().map(Value::from).unwrap_or(Value::Null));
        static_.insert("cores".into(), opt_u32(physical_cores));
        static_.insert(
            "threads".into(),
            Value::from(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0) as u64),
        );
        static_.insert(
            "driver".into(),
            first.and_then(|g| g.driver_version()).map(Value::from).unwrap_or(Value::Null),
        );
        static_.insert(
            "cuda".into(),
            first.and_then(|g| g.cuda_version()).map(Value::from).unwrap_or(Value::Null),
        );
        let static_ = Value::Object(static_);

        let gpu_hist: BTreeMap<u32, GpuHist> = gpus.iter().map(|(i, _)| (*i, GpuHist::default())).collect();
        let inner = Inner {
            gpus,
            fallback: CpuRamFallback::new(),
            now: initial_now(),
            hist: Hist::default(),
            slot_hist: VecDeque::new(),
            gpu_hist,
            mem_peak: BTreeMap::new(),
            disk_prev: None,
        };

        let st = Arc::new(Mutex::new(inner));
        let stopped = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));

        // the background sampling thread, holding Arc clones of the shared pieces
        let (thread_st, thread_extra, thread_tick, thread_stopped, thread_wake) = (
            Arc::clone(&st),
            extra.clone(),
            tick.clone(),
            Arc::clone(&stopped),
            Arc::clone(&wake),
        );
        let thread = std::thread::spawn(move || {
            while !thread_stopped.load(Ordering::SeqCst) {
                {
                    let mut st = thread_st.lock().unwrap_or_else(|e| e.into_inner());
                    let mut s = sample_base(&mut st);
                    apply_extra(&mut s, &thread_extra);
                    record_once(&mut st, s);
                }
                if let Some(t) = &thread_tick {
                    // Python: `try: self.tick() except Exception: pass`.
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| t()));
                }
                let guard = thread_wake.0.lock().unwrap_or_else(|e| e.into_inner());
                if !thread_stopped.load(Ordering::SeqCst) {
                    let _ = thread_wake.1.wait_timeout(guard, Duration::from_secs(1));
                }
            }
        });

        Telemetry {
            st,
            extra,
            tick,
            static_,
            stopped,
            wake,
            thread: Mutex::new(Some(thread)),
        }
    }

    /// End the sampling thread; the readings taken so far stay readable. Python's `stop`.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        let _guard = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
        self.wake.1.notify_all();
    }

    /// Whether [`stop`](Telemetry::stop) has been called. Python's `stopped`.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }

    /// Wait for the sampling thread to end (tests + graceful shutdown).
    pub fn join(&self) {
        if let Some(h) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }

    /// One sample: the GPU + CPU/RAM/disk readings plus `extra`'s speeds. Python's `sample`.
    pub fn sample(&self) -> Value {
        let mut s = {
            let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
            sample_base(&mut st)
        };
        apply_extra(&mut s, &self.extra);
        s
    }

    /// Make a sample the current reading and add it to the history. Python's `record`.
    pub fn record(&self, s: Value) {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        record_once(&mut st, s);
    }

    /// The latest readings and machine details, without the chart history. Python's `current`.
    pub fn current(&self) -> (Value, Value) {
        let st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        (st.now.clone(), self.static_.clone())
    }

    /// The full snapshot: the current reading, the chart history, and the machine's details.
    /// Python's `snapshot`.
    pub fn snapshot(&self) -> Value {
        let st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        let mut now = Map::new();
        if let Some(now_obj) = st.now.as_object() {
            for (k, v) in now_obj {
                if SERIES.iter().any(|&s| s == k.as_str()) || k == "slot_tok_s" {
                    continue;
                }
                now.insert(k.clone(), v.clone());
            }
        }
        now.insert(
            "disk_read_mb".into(),
            st.now.get("disk_read_mb").cloned().unwrap_or(Value::Null),
        );
        let mut hist = Map::new();
        hist.insert(
            "tok_s".into(),
            Value::Array(st.hist.tok_s.iter().cloned().collect()),
        );
        hist.insert(
            "prefill_tok_s_mean".into(),
            Value::Array(st.hist.prefill_tok_s_mean.iter().cloned().collect()),
        );
        // the read rate's last 60 s, beside its reading
        now.insert(
            "disk_hist".into(),
            Value::Array(st.hist.disk_read_mb.iter().cloned().collect()),
        );
        // one series per slot, oldest first; a sample from before a slot existed is None
        let n = st.slot_hist.iter().map(|x| x.len()).max().unwrap_or(0);
        let mut slot_series: Vec<Value> = Vec::new();
        for j in 0..n {
            let series: Vec<Value> = st
                .slot_hist
                .iter()
                .map(|x| if j < x.len() { x[j].clone() } else { Value::Null })
                .collect();
            slot_series.push(Value::Array(series));
        }
        hist.insert("slot_tok_s".into(), Value::Array(slot_series));
        let mut gpus_hist: Vec<Value> = Vec::new();
        for (index, h) in &st.gpu_hist {
            let mut gm = Map::new();
            gm.insert("index".into(), Value::from(*index as u64));
            for (key, dq) in h.pairs() {
                gm.insert(key.to_string(), Value::Array(dq.iter().cloned().collect()));
            }
            gpus_hist.push(Value::Object(gm));
        }
        hist.insert("gpus".into(), Value::Array(gpus_hist));

        let mut out = Map::new();
        out.insert("now".into(), Value::Object(now));
        out.insert("history".into(), Value::Object(hist));
        out.insert("static".into(), self.static_.clone());
        Value::Object(out)
    }
}

#[cfg(test)]
#[path = "../test/test_telemetry.rs"]
mod tests;
