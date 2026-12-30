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

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct NvmlSyms {
    device_count: Option<unsafe extern "C" fn(*mut c_uint) -> c_int>,
    get_handle: Option<unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int>,
    compute_procs_v3: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfo) -> c_int>,
    compute_procs_v2: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfo) -> c_int>,
    mem_v1: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int>,
    mem_v2: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlMemoryV2) -> c_int>,
    util: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int>,
    name: Option<unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int>,
    driver_version: Option<unsafe extern "C" fn(*mut c_char, c_uint) -> c_int>,
    cuda_version: Option<unsafe extern "C" fn(*mut c_int) -> c_int>,
    pci_info: Option<unsafe extern "C" fn(*mut c_void, *mut NvmlPciInfo) -> c_int>,
    throttle: Option<unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int>,
    temp: Option<unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int>,
    power: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    power_limit: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    pcie_gen: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    pcie_gen_max: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    pcie_width: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    pcie_throughput: Option<unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int>,
    clock: Option<unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int>,
}

#[cfg(target_os = "linux")]
unsafe fn sym_fn<F: Copy>(lib: *mut c_void, name: &str) -> Option<F> {
    let ptr = ffi::sym(lib, name)?;
    Some(std::mem::transmute_copy(&ptr))
}

#[cfg(target_os = "linux")]
fn nvml_syms(lib: *mut c_void) -> Option<&'static NvmlSyms> {
    if lib.is_null() {
        return None;
    }
    static SYMS: OnceLock<NvmlSyms> = OnceLock::new();
    Some(SYMS.get_or_init(|| unsafe {
        NvmlSyms {
            device_count: sym_fn(lib, "nvmlDeviceGetCount_v2").or_else(|| sym_fn(lib, "nvmlDeviceGetCount")),
            get_handle: sym_fn(lib, "nvmlDeviceGetHandleByIndex_v2")
                .or_else(|| sym_fn(lib, "nvmlDeviceGetHandleByIndex")),
            compute_procs_v3: sym_fn(lib, "nvmlDeviceGetComputeRunningProcesses_v3"),
            compute_procs_v2: sym_fn(lib, "nvmlDeviceGetComputeRunningProcesses_v2"),
            mem_v1: sym_fn(lib, "nvmlDeviceGetMemoryInfo"),
            mem_v2: sym_fn(lib, "nvmlDeviceGetMemoryInfo_v2"),
            util: sym_fn(lib, "nvmlDeviceGetUtilizationRates"),
            name: sym_fn(lib, "nvmlDeviceGetName"),
            driver_version: sym_fn(lib, "nvmlSystemGetDriverVersion"),
            cuda_version: sym_fn(lib, "nvmlSystemGetCudaDriverVersion_v2")
                .or_else(|| sym_fn(lib, "nvmlSystemGetCudaDriverVersion")),
            pci_info: sym_fn(lib, "nvmlDeviceGetPciInfo_v3").or_else(|| sym_fn(lib, "nvmlDeviceGetPciInfo")),
            throttle: sym_fn(lib, "nvmlDeviceGetCurrentClocksEventReasons")
                .or_else(|| sym_fn(lib, "nvmlDeviceGetCurrentClocksThrottleReasons")),
            temp: sym_fn(lib, "nvmlDeviceGetTemperature"),
            power: sym_fn(lib, "nvmlDeviceGetPowerUsage"),
            power_limit: sym_fn(lib, "nvmlDeviceGetEnforcedPowerLimit"),
            pcie_gen: sym_fn(lib, "nvmlDeviceGetCurrPcieLinkGeneration"),
            pcie_gen_max: sym_fn(lib, "nvmlDeviceGetMaxPcieLinkGeneration"),
            pcie_width: sym_fn(lib, "nvmlDeviceGetCurrPcieLinkWidth"),
            pcie_throughput: sym_fn(lib, "nvmlDeviceGetPcieThroughput"),
            clock: sym_fn(lib, "nvmlDeviceGetClockInfo"),
        }
    }))
}

#[cfg(target_os = "linux")]
unsafe fn call_u32_fn(
    f: Option<unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int>,
    dev: *mut c_void,
) -> Option<u32> {
    let f = f?;
    let mut v: c_uint = 0;
    if f(dev, &mut v) == 0 { Some(v) } else { None }
}

#[cfg(target_os = "linux")]
unsafe fn call_u32_sel_fn(
    f: Option<unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int>,
    dev: *mut c_void,
    sel: c_uint,
) -> Option<u32> {
    let f = f?;
    let mut v: c_uint = 0;
    if f(dev, sel, &mut v) == 0 { Some(v) } else { None }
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
    let Some(syms) = nvml_syms(lib_handle()) else {
        return 0;
    };
    if let Some(f) = syms.device_count {
        let mut count: c_uint = 0;
        if unsafe { f(&mut count) } == 0 {
            return count;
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
        if let Some(syms) = nvml_syms(lib) {
            if let Some(f) = syms.get_handle {
                if unsafe { f(index, &mut dev) } != 0 {
                    dev = std::ptr::null_mut();
                }
            }
        }
        Nvml { lib, dev }
    }

    /// Whether NVML and this device are both available. Python's `ok()`.
    pub fn ok(&self) -> bool {
        !self.lib.is_null() && !self.dev.is_null()
    }

    pub fn compute_processes(&self) -> Vec<(u32, u64)> {
        if !self.ok() {
            return Vec::new();
        }
        let mut out = Vec::new();
        if let Some(syms) = nvml_syms(self.lib) {
            for f in [syms.compute_procs_v3, syms.compute_procs_v2].into_iter().flatten() {
                unsafe {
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
        }
        out
    }

    pub fn memory_info(&self) -> Option<(u64, u64, u64)> {
        if !self.ok() {
            return None;
        }
        let f = nvml_syms(self.lib).and_then(|s| s.mem_v1)?;
        unsafe {
            let mut m: NvmlMemory = std::mem::zeroed();
            if f(self.dev, &mut m) == 0 {
                return Some((m.total, m.free, m.used));
            }
        }
        None
    }

    pub fn name(&self) -> Option<String> {
        if !self.ok() {
            return None;
        }
        let f = nvml_syms(self.lib).and_then(|s| s.name)?;
        unsafe {
            let mut buf = [0u8; 96];
            if f(self.dev, buf.as_mut_ptr() as *mut c_char, 96) == 0 {
                return Some(nvml_str(&buf));
            }
        }
        None
    }

    pub fn driver_version(&self) -> Option<String> {
        let f = nvml_syms(self.lib).and_then(|s| s.driver_version)?;
        unsafe {
            let mut buf = [0u8; 96];
            if f(buf.as_mut_ptr() as *mut c_char, 96) == 0 {
                return Some(nvml_str(&buf));
            }
        }
        None
    }

    pub fn cuda_version(&self) -> Option<String> {
        let f = nvml_syms(self.lib).and_then(|s| s.cuda_version)?;
        unsafe {
            let mut v: c_int = 0;
            if f(&mut v) == 0 {
                return Some(format_cuda_version(v));
            }
        }
        None
    }

    pub fn bus_id(&self) -> Option<String> {
        if !self.ok() {
            return None;
        }
        let f = nvml_syms(self.lib).and_then(|s| s.pci_info)?;
        unsafe {
            let mut p: NvmlPciInfo = std::mem::zeroed();
            if f(self.dev, &mut p) == 0 {
                return Some(format!("{:04x}:{:02x}:{:02x}.0", p.domain, p.bus, p.device));
            }
        }
        None
    }

    pub fn throttle(&self) -> Option<String> {
        if !self.ok() {
            return None;
        }
        let f = nvml_syms(self.lib).and_then(|s| s.throttle)?;
        let bits = unsafe {
            let mut v: u64 = 0;
            if f(self.dev, &mut v) == 0 { Some(v) } else { None }
        };
        throttle_reasons(bits)
    }

    pub fn read(&self) -> GpuReadings {
        let mut out = GpuReadings::default();
        if !self.ok() {
            return out;
        }
        let Some(syms) = nvml_syms(self.lib) else {
            return out;
        };
        unsafe {
            if let Some(f) = syms.util {
                let mut u: NvmlUtilization = std::mem::zeroed();
                if f(self.dev, &mut u) == 0 {
                    out.util = Some(u.gpu);
                }
            }
            let mut mem: Option<(u64, u64)> = None;
            if let Some(f) = syms.mem_v2 {
                let mut m2: NvmlMemoryV2 = std::mem::zeroed();
                m2.version = std::mem::size_of::<NvmlMemoryV2>() as c_uint | (2 << 24);
                if f(self.dev, &mut m2) == 0 {
                    mem = Some((m2.used, m2.total));
                }
            }
            if mem.is_none() {
                if let Some(f) = syms.mem_v1 {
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
            out.temp = call_u32_sel_fn(syms.temp, self.dev, 0);
            out.power = call_u32_fn(syms.power, self.dev).map(|mw| mw as f64 / 1000.0);
            out.power_limit = call_u32_fn(syms.power_limit, self.dev).map(|mw| mw as f64 / 1000.0);
            out.pcie_gen = call_u32_fn(syms.pcie_gen, self.dev);
            out.pcie_gen_max = call_u32_fn(syms.pcie_gen_max, self.dev);
            out.pcie_width = call_u32_fn(syms.pcie_width, self.dev);
            out.pcie_rx_mb = call_u32_sel_fn(syms.pcie_throughput, self.dev, 1).map(|kb| kb as f64 / 1024.0);
            out.pcie_tx_mb = call_u32_sel_fn(syms.pcie_throughput, self.dev, 0).map(|kb| kb as f64 / 1024.0);
            out.sm_clock = call_u32_sel_fn(syms.clock, self.dev, 1);
            out.mem_clock = call_u32_sel_fn(syms.clock, self.dev, 2);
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
#[path = "../test/test_nvml.rs"]
mod tests;
