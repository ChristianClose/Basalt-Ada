//! The GPU's NVML reader: who holds the GPUs' memory, read through the NVIDIA Management Library.
//!
//! Python: `serve/util/telemetry.py` (`_load_nvml`, `_Nvml`, `THROTTLE_REASONS`, `gpu_reader`) — the
//! NVML half of telemetry, which `serve/util/vram.py` imports. NVML (`libnvidia-ml.so.1`) is loaded
//! at runtime (Python's `ctypes.CDLL`), the same way `suspend.rs` loads the CUDA driver: a machine
//! without the driver simply reports no readings. This module carries the whole `_Nvml` reader — the
//! device handle, the per-process figures and the memory info that [`vram`](crate::vram) needs, plus
//! the `/metrics` sampling methods (`read`, `name`, `driver_version`, `cuda_version`, `bus_id`,
//! `throttle`) and the pure formatters they rest on (`format_cuda_version`, `throttle_reasons`). The
//! `Telemetry` sampler that consumes them is the next port; until it lands these are staged.
//!
//! Python's tests are the authority for the figures; the reader itself is verified live (this host
//! carries an NVML GPU). Deviations from Python:
//! - Python retries a transient `nvmlInit` failure on the next call; this caches the first result
//!   (a `OnceLock`), matching `suspend.rs`'s driver load.
//! - Non-Linux reports NVML unavailable (Windows' `nvml.dll` path is deferred; the live install is
//!   Linux).

#![allow(dead_code)] // staged: vram.rs and the telemetry port consume this.

use std::os::raw::{c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// The NVML structs (ABI mirrors of nvml.h)
// ---------------------------------------------------------------------------

/// `nvmlMemory_t` — the device's memory, in bytes.
#[repr(C)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

/// `nvmlMemory_v2_t` — the device's memory with a reserved field. `version` must carry
/// `sizeof(struct) | (2 << 24)` or NVML rejects it.
#[repr(C)]
struct NvmlMemoryV2 {
    version: c_uint,
    total: u64,
    reserved: u64,
    free: u64,
    used: u64,
}

/// `nvmlProcessInfo_v3_t` — one compute process on a device. The `_v2` variant leaves
/// `compute_instance` untouched, so one layout serves both `_v3` and `_v2` (Python passes the same
/// struct to both).
#[repr(C)]
struct NvmlProcessInfo {
    pid: c_uint,
    used: u64,
    gpu_instance: c_uint,
    compute_instance: c_uint,
}

/// `nvmlUtilization_t` — the card's utilization, in percent.
#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

/// `nvmlPciInfo_t` — the card's PCI address.
#[repr(C)]
struct NvmlPciInfo {
    bus_id_legacy: [c_char; 16],
    domain: c_uint,
    bus: c_uint,
    device: c_uint,
    pci_device_id: c_uint,
    pci_subsystem_id: c_uint,
    bus_id: [c_char; 32],
}

/// One card's readings for `/metrics` — the `GPU_KEYS` shape. `None` for anything NVML cannot read;
/// telemetry never takes the server down over a missing figure.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuReadings {
    pub util: Option<u32>,
    pub mem_used: Option<u64>,
    pub mem_total: Option<u64>,
    pub temp: Option<u32>,
    pub power: Option<f64>,
    pub power_limit: Option<f64>,
    pub pcie_gen: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width: Option<u32>,
    pub pcie_rx_mb: Option<f64>,
    pub pcie_tx_mb: Option<f64>,
    pub sm_clock: Option<u32>,
    pub mem_clock: Option<u32>,
    pub throttle: Option<String>,
}

// ---------------------------------------------------------------------------
// Pure formatters (testable without a GPU)
// ---------------------------------------------------------------------------

/// NVML's clock event reasons that hold the clocks down (an idle card's low clocks and a set
/// application clock are not). Python's `THROTTLE_REASONS`.
pub const THROTTLE_REASONS: [(u64, &str); 6] = [
    (0x4, "power cap"),
    (0x8, "hardware slowdown"),
    (0x10, "sync boost"),
    (0x20, "thermal"),
    (0x40, "hardware thermal"),
    (0x80, "power brake"),
];

/// The pure half of `_Nvml.throttle`: the names of the set reason bits, `", "`-joined; `None` when
/// NVML cannot say.
pub fn throttle_reasons(bits: Option<u64>) -> Option<String> {
    let bits = bits?;
    let names: Vec<&str> = THROTTLE_REASONS
        .iter()
        .filter(|(bit, _)| bits & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    Some(names.join(", "))
}

/// The pure half of `_Nvml.cuda_version`: NVML's encoded CUDA version (e.g. `13030`) as
/// `"major.minor"` (`"13.3"`).
pub fn format_cuda_version(v: i32) -> String {
    format!("{}.{}", v / 1000, (v % 1000) / 10)
}

/// A fixed NVML char buffer as a Rust string: the bytes up to the first NUL, lossily decoded
/// (Python's `buf.value.decode(errors="replace")`).
fn nvml_str(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// Resolve and call an NVML `fn(dev, *mut c_uint) -> c_int` symbol, returning its `u32` out param
/// (Python's `_uint(fn)` with no extra argument).
#[cfg(target_os = "linux")]
unsafe fn call_u32(lib: *mut c_void, dev: *mut c_void, name: &str) -> Option<u32> {
    type F = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
    let f: F = std::mem::transmute(ffi::sym(lib, name)?);
    let mut v: c_uint = 0;
    if f(dev, &mut v) == 0 {
        Some(v)
    } else {
        None
    }
}

/// Resolve and call an NVML `fn(dev, c_uint, *mut c_uint) -> c_int` symbol with an extra selector
/// (sensor / clock / throughput type). Python's `_uint(fn, c_uint(n))`.
#[cfg(target_os = "linux")]
unsafe fn call_u32_sel(lib: *mut c_void, dev: *mut c_void, name: &str, sel: c_uint) -> Option<u32> {
    type F = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
    let f: F = std::mem::transmute(ffi::sym(lib, name)?);
    let mut v: c_uint = 0;
    if f(dev, sel, &mut v) == 0 {
        Some(v)
    } else {
        None
    }
}

/// Resolve and call an NVML `fn(dev, *mut u64) -> c_int` symbol, returning its `u64` out param
/// (Python's `_ull(fn)`).
#[cfg(target_os = "linux")]
unsafe fn call_u64(lib: *mut c_void, dev: *mut c_void, name: &str) -> Option<u64> {
    type F = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
    let f: F = std::mem::transmute(ffi::sym(lib, name)?);
    let mut v: u64 = 0;
    if f(dev, &mut v) == 0 {
        Some(v)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// The shared library, loaded once per process
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod ffi {
    #![allow(dead_code)]
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int, c_void};

    extern "C" {
        /// `void *dlopen(const char *filename, int flags)` — load the NVML shared object.
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        /// `void *dlsym(void *handle, const char *symbol)` — resolve one entry point.
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// Bind lazily; the entry points are only called once `nvmlInit` succeeds.
    pub const RTLD_LAZY: c_int = 1;

    /// Resolve one symbol to its raw entry point, or `None` when NVML does not export it. The caller
    /// transmutes the pointer to the concrete function type it needs (the way `suspend.rs` binds the
    /// driver's entry points).
    pub unsafe fn sym(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let ptr = dlsym(handle, c.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(ptr)
        }
    }
}

/// `libnvidia-ml.so.1`, initialized once; null when NVML is unavailable or `nvmlInit` fails.
/// Python's `_load_nvml`. The handle is stored as a `usize` so the `OnceLock` static is `Send`/`Sync`
/// (a raw pointer is not).
#[cfg(target_os = "linux")]
fn lib_handle() -> *mut c_void {
    static LIB: OnceLock<usize> = OnceLock::new();
    *LIB.get_or_init(load_nvml) as *mut c_void
}

/// Python's `_load_nvml` body: try each library name, then `nvmlInit_v2`/`nvmlInit`; 0 when the
/// library is absent or init fails.
#[cfg(target_os = "linux")]
fn load_nvml() -> usize {
    use std::ffi::CString;
    unsafe {
        let mut handle = std::ptr::null_mut();
        for name in ["libnvidia-ml.so.1", "libnvidia-ml.so"] {
            let Ok(c) = CString::new(name) else { continue };
            let h = ffi::dlopen(c.as_ptr(), ffi::RTLD_LAZY);
            if !h.is_null() {
                handle = h;
                break;
            }
        }
        if handle.is_null() {
            return 0;
        }
        // nvmlInit_v2, else nvmlInit
        type InitFn = unsafe extern "C" fn() -> c_int;
        let init = ffi::sym(handle, "nvmlInit_v2").or_else(|| ffi::sym(handle, "nvmlInit"));
        match init {
            Some(ptr) => {
                let f: InitFn = std::mem::transmute(ptr);
                if f() == 0 {
                    handle as usize
                } else {
                    0
                }
            }
            None => 0,
        }
    }
}

/// The number of NVIDIA devices NVML sees, without opening any of them. Python's `machine_cards`
/// enumerates with `nvmlDeviceGetCount_v2` (else `nvmlDeviceGetCount`); 0 when NVML is absent or
/// cannot say.
#[cfg(target_os = "linux")]
pub fn device_count() -> u32 {
    let lib = lib_handle();
    if lib.is_null() {
        return 0;
    }
    unsafe {
        type F = unsafe extern "C" fn(*mut c_uint) -> c_int;
        for name in ["nvmlDeviceGetCount_v2", "nvmlDeviceGetCount"] {
            if let Some(ptr) = ffi::sym(lib, name) {
                let f: F = std::mem::transmute(ptr);
                let mut count: c_uint = 0;
                if f(&mut count) == 0 {
                    return count;
                }
            }
        }
    }
    0
}

#[cfg(not(target_os = "linux"))]
pub fn device_count() -> u32 {
    0
}

#[cfg(not(target_os = "linux"))]
fn lib_handle() -> *mut c_void {
    std::ptr::null_mut()
}

// ---------------------------------------------------------------------------
// The reader
// ---------------------------------------------------------------------------

/// One GPU's NVML reader. Python's `_Nvml` — the whole reader: the device handle, the per-process
/// and memory figures [`vram`](crate::vram) needs, and the `/metrics` sampling methods.
pub struct Nvml {
    lib: *mut c_void,
    dev: *mut c_void,
}

/// The two raw pointers are NVML handles into a library that is loaded once and never closed
/// ([`lib_handle`](crate::nvml)); NVML itself serialises calls internally, so a reader is safe to
/// move between threads and to share behind `&`. This lets the telemetry sampler hand its cards to
/// the background sampling thread.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

#[cfg(target_os = "linux")]
impl Nvml {
    /// Open GPU `index`: load NVML, then take the device handle. Python's `_Nvml(index)`.
    pub fn new(index: u32) -> Nvml {
        let lib = lib_handle();
        let mut dev = std::ptr::null_mut();
        if !lib.is_null() {
            unsafe {
                type GetHandleFn = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
                let get = ffi::sym(lib, "nvmlDeviceGetHandleByIndex_v2")
                    .or_else(|| ffi::sym(lib, "nvmlDeviceGetHandleByIndex"));
                if let Some(ptr) = get {
                    let f: GetHandleFn = std::mem::transmute(ptr);
                    if f(index, &mut dev) == 0 && !dev.is_null() {
                        // the handle is kept; the library is never closed
                    } else {
                        dev = std::ptr::null_mut();
                    }
                }
            }
        }
        Nvml { lib, dev }
    }

    /// Whether NVML and this device are both available. Python's `ok()`.
    pub fn ok(&self) -> bool {
        !self.lib.is_null() && !self.dev.is_null()
    }

    /// `(pid, bytes of memory)` for the compute processes on this device — `used` is the raw NVML
    /// figure, so a process whose memory it cannot read carries [`NOT_AVAILABLE`](crate::vram::NOT_AVAILABLE).
    /// Python's `vram.processes` does the `None` mapping; this hands back the figures. Empty when
    /// NVML cannot say.
    pub fn compute_processes(&self) -> Vec<(u32, u64)> {
        if !self.ok() {
            return Vec::new();
        }
        let mut out = Vec::new();
        unsafe {
            for name in [
                "nvmlDeviceGetComputeRunningProcesses_v3",
                "nvmlDeviceGetComputeRunningProcesses_v2",
            ] {
                type GetProcFn = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfo) -> c_int;
                let ptr = match ffi::sym(self.lib, name) {
                    Some(p) => p,
                    None => continue,
                };
                let f: GetProcFn = std::mem::transmute(ptr);
                let mut count: c_uint = 64;
                let mut arr: [NvmlProcessInfo; 64] = std::mem::zeroed();
                if f(self.dev, &mut count, arr.as_mut_ptr()) == 0 {
                    for info in arr.iter().take(count as usize) {
                        out.push((info.pid, info.used));
                    }
                    return out;
                }
            }
        }
        out
    }

    /// The device's memory `(total, free, used)` in bytes; `None` when unreadable. Python's
    /// `free_mib` reads `free` from `nvmlDeviceGetMemoryInfo`.
    pub fn memory_info(&self) -> Option<(u64, u64, u64)> {
        if !self.ok() {
            return None;
        }
        unsafe {
            type MemFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
            if let Some(ptr) = ffi::sym(self.lib, "nvmlDeviceGetMemoryInfo") {
                let f: MemFn = std::mem::transmute(ptr);
                let mut m: NvmlMemory = std::mem::zeroed();
                if f(self.dev, &mut m) == 0 {
                    return Some((m.total, m.free, m.used));
                }
            }
        }
        None
    }

    /// The card's name. Python's `name()`.
    pub fn name(&self) -> Option<String> {
        if self.lib.is_null() {
            return None;
        }
        unsafe {
            type F = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
            if let Some(ptr) = ffi::sym(self.lib, "nvmlDeviceGetName") {
                let f: F = std::mem::transmute(ptr);
                let mut buf = [0u8; 96];
                if f(self.dev, buf.as_mut_ptr() as *mut c_char, 96) == 0 {
                    return Some(nvml_str(&buf));
                }
            }
        }
        None
    }

    /// The driver's version. Python's `driver_version()`.
    pub fn driver_version(&self) -> Option<String> {
        if self.lib.is_null() {
            return None;
        }
        unsafe {
            type F = unsafe extern "C" fn(*mut c_char, c_uint) -> c_int;
            if let Some(ptr) = ffi::sym(self.lib, "nvmlSystemGetDriverVersion") {
                let f: F = std::mem::transmute(ptr);
                let mut buf = [0u8; 96];
                if f(buf.as_mut_ptr() as *mut c_char, 96) == 0 {
                    return Some(nvml_str(&buf));
                }
            }
        }
        None
    }

    /// The newest CUDA the driver supports, as "13.3". Python's `cuda_version()`.
    pub fn cuda_version(&self) -> Option<String> {
        if self.lib.is_null() {
            return None;
        }
        unsafe {
            type F = unsafe extern "C" fn(*mut c_int) -> c_int;
            for name in ["nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion"] {
                if let Some(ptr) = ffi::sym(self.lib, name) {
                    let f: F = std::mem::transmute(ptr);
                    let mut v: c_int = 0;
                    if f(&mut v) == 0 {
                        return Some(format_cuda_version(v));
                    }
                }
            }
        }
        None
    }

    /// The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by.
    /// Python's `bus_id()`.
    pub fn bus_id(&self) -> Option<String> {
        if self.lib.is_null() {
            return None;
        }
        unsafe {
            type F = unsafe extern "C" fn(*mut c_void, *mut NvmlPciInfo) -> c_int;
            let ptr = ffi::sym(self.lib, "nvmlDeviceGetPciInfo_v3")
                .or_else(|| ffi::sym(self.lib, "nvmlDeviceGetPciInfo"))?;
            let f: F = std::mem::transmute(ptr);
            let mut p: NvmlPciInfo = std::mem::zeroed();
            if f(self.dev, &mut p) == 0 {
                return Some(format!("{:04x}:{:02x}:{:02x}.0", p.domain, p.bus, p.device));
            }
        }
        None
    }

    /// Why the clocks are held down now, in words (`""` when nothing holds them); `None` when NVML
    /// cannot say. Python's `throttle()`.
    pub fn throttle(&self) -> Option<String> {
        if self.lib.is_null() {
            return None;
        }
        let bits = unsafe {
            call_u64(self.lib, self.dev, "nvmlDeviceGetCurrentClocksEventReasons")
                .or_else(|| call_u64(self.lib, self.dev, "nvmlDeviceGetCurrentClocksThrottleReasons"))
        };
        throttle_reasons(bits)
    }

    /// The card's readings for `/metrics`. Python's `read()`: memory prefers the v2 struct (which
    /// excludes the driver-reserved region) and falls back to v1; every figure is `None` when NVML
    /// cannot read it, and nothing here raises.
    pub fn read(&self) -> GpuReadings {
        let mut out = GpuReadings::default();
        if self.lib.is_null() {
            return out;
        }
        unsafe {
            type UtilFn = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
            if let Some(ptr) = ffi::sym(self.lib, "nvmlDeviceGetUtilizationRates") {
                let f: UtilFn = std::mem::transmute(ptr);
                let mut u: NvmlUtilization = std::mem::zeroed();
                if f(self.dev, &mut u) == 0 {
                    out.util = Some(u.gpu);
                }
            }
            // memory: prefer v2, fall back to v1 (Python's mem_ok dance)
            let mut mem: Option<(u64, u64)> = None; // (used, total)
            type MemV2Fn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemoryV2) -> c_int;
            if let Some(ptr) = ffi::sym(self.lib, "nvmlDeviceGetMemoryInfo_v2") {
                let f: MemV2Fn = std::mem::transmute(ptr);
                let mut m2: NvmlMemoryV2 = std::mem::zeroed();
                m2.version = std::mem::size_of::<NvmlMemoryV2>() as c_uint | (2 << 24);
                if f(self.dev, &mut m2) == 0 {
                    mem = Some((m2.used, m2.total));
                }
            }
            if mem.is_none() {
                type MemFn = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
                if let Some(ptr) = ffi::sym(self.lib, "nvmlDeviceGetMemoryInfo") {
                    let f: MemFn = std::mem::transmute(ptr);
                    let mut m: NvmlMemory = std::mem::zeroed();
                    if f(self.dev, &mut m) == 0 {
                        mem = Some((m.used, m.total));
                    }
                }
            }
            if let Some((used, total)) = mem {
                out.mem_used = Some(used);
                out.mem_total = Some(total);
            }
            out.temp = call_u32_sel(self.lib, self.dev, "nvmlDeviceGetTemperature", 0); // NVML_TEMPERATURE_GPU
            out.power = call_u32(self.lib, self.dev, "nvmlDeviceGetPowerUsage").map(|mw| mw as f64 / 1000.0);
            out.power_limit =
                call_u32(self.lib, self.dev, "nvmlDeviceGetEnforcedPowerLimit").map(|mw| mw as f64 / 1000.0);
            out.pcie_gen = call_u32(self.lib, self.dev, "nvmlDeviceGetCurrPcieLinkGeneration");
            out.pcie_gen_max = call_u32(self.lib, self.dev, "nvmlDeviceGetMaxPcieLinkGeneration");
            out.pcie_width = call_u32(self.lib, self.dev, "nvmlDeviceGetCurrPcieLinkWidth");
            out.pcie_rx_mb =
                call_u32_sel(self.lib, self.dev, "nvmlDeviceGetPcieThroughput", 1).map(|kb| kb as f64 / 1024.0);
            out.pcie_tx_mb =
                call_u32_sel(self.lib, self.dev, "nvmlDeviceGetPcieThroughput", 0).map(|kb| kb as f64 / 1024.0);
            out.sm_clock = call_u32_sel(self.lib, self.dev, "nvmlDeviceGetClockInfo", 1); // NVML_CLOCK_SM, MHz
            out.mem_clock = call_u32_sel(self.lib, self.dev, "nvmlDeviceGetClockInfo", 2); // NVML_CLOCK_MEM
            out.throttle = self.throttle();
        }
        out
    }
}

#[cfg(not(target_os = "linux"))]
impl Nvml {
    pub fn new(_index: u32) -> Nvml {
        Nvml {
            lib: std::ptr::null_mut(),
            dev: std::ptr::null_mut(),
        }
    }
    pub fn ok(&self) -> bool {
        false
    }
    pub fn compute_processes(&self) -> Vec<(u32, u64)> {
        Vec::new()
    }
    pub fn memory_info(&self) -> Option<(u64, u64, u64)> {
        None
    }
    pub fn name(&self) -> Option<String> {
        None
    }
    pub fn driver_version(&self) -> Option<String> {
        None
    }
    pub fn cuda_version(&self) -> Option<String> {
        None
    }
    pub fn bus_id(&self) -> Option<String> {
        None
    }
    pub fn throttle(&self) -> Option<String> {
        None
    }
    pub fn read(&self) -> GpuReadings {
        GpuReadings::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_version_decodes_nvml_encoding() {
        // NVML packs CUDA as major*1000 + minor*10; 13030 is CUDA 13.3.
        assert_eq!(format_cuda_version(13030), "13.3");
        assert_eq!(format_cuda_version(12080), "12.8");
        assert_eq!(format_cuda_version(12020), "12.2");
    }

    #[test]
    fn throttle_names_the_set_reason_bits() {
        assert_eq!(throttle_reasons(Some(0x20)).as_deref(), Some("thermal"));
        assert_eq!(
            throttle_reasons(Some(0x4 | 0x80)).as_deref(),
            Some("power cap, power brake")
        );
        // nothing holding the clocks down is an empty string, not None
        assert_eq!(throttle_reasons(Some(0)).as_deref(), Some(""));
        // NVML unable to say is None
        assert_eq!(throttle_reasons(None), None);
    }

    #[test]
    fn nvml_str_stops_at_the_nul() {
        assert_eq!(
            nvml_str(b"NVIDIA GeForce RTX 4080 SUPER\0\0"),
            "NVIDIA GeForce RTX 4080 SUPER"
        );
        assert_eq!(nvml_str(&[0u8; 4]), "");
        // an unterminated buffer yields all of it (lenient, like Python's decode)
        assert_eq!(nvml_str(b"abc"), "abc");
    }

    #[test]
    fn the_nvml_memory_v2_struct_is_forty_bytes() {
        // Python's test_nvml_abi_assertions pins this: the v2 layout must stay 40 bytes or the
        // version tag NVML reads is wrong.
        assert_eq!(std::mem::size_of::<NvmlMemoryV2>(), 40);
    }

    #[test]
    fn the_reader_sees_a_real_gpu() {
        let nv = Nvml::new(0);
        if !nv.ok() {
            return; // no GPU or no driver on this host
        }
        // The reader must produce the figures telemetry expects, live.
        let readings = nv.read();
        assert!(
            readings.mem_total.unwrap_or(0) > 0,
            "a live card must report its total memory, got {readings:?}"
        );
        assert!(nv.name().is_some(), "a live card must report its name");
        assert!(nv.cuda_version().is_some(), "a live driver must report CUDA");
        assert!(nv.driver_version().is_some(), "a live driver must report its version");
        assert!(nv.throttle().is_some(), "a live card must report its clock reasons");
    }
}