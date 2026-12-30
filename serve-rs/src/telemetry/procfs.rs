#[allow(unused_imports)]
use super::*;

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
    pub(super) prev: Option<(u64, u64)>,
}

/// Read `/proc/stat`'s first line as (idle+iowait, total) jiffies. Python's `_times`.
pub(super) fn read_times() -> Option<(u64, u64)> {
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
pub(super) fn r2_value(v: &Value) -> Value {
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
pub(super) fn push_hist<T>(dq: &mut VecDeque<T>, v: T) {
    if dq.len() == HISTORY {
        dq.pop_front();
    }
    dq.push_back(v);
}

pub(super) fn opt_u32(v: Option<u32>) -> Value {
    v.map(|x| Value::from(x as u64)).unwrap_or(Value::Null)
}
pub(super) fn opt_u64(v: Option<u64>) -> Value {
    v.map(Value::from).unwrap_or(Value::Null)
}
pub(super) fn opt_f64(v: Option<f64>) -> Value {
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
pub(super) fn is_partition(name: &str) -> bool {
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
pub(super) fn proc_disk_read_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/diskstats").ok().and_then(|t| diskstats_read_bytes_in(&t))
}

/// Seconds since first use, monotonic (Python's `time.monotonic`).
pub(super) fn monotonic_now() -> f64 {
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

