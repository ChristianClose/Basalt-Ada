//! Suspending a running engine's GPU state with the driver's process checkpoint.
//!
//! The CUDA driver can lock a process, move the contents of its GPU memory to host memory and release the VRAM, then put
//! them back at the same addresses (cuCheckpointProcessLock / Checkpoint / Restore / Unlock). A sleeping engine keeps its
//! process, its RAM copy of the experts, its conversations and its learned placement, and holds no VRAM. The driver offers
//! this on Linux only; elsewhere `available()` is false and the server unloads instead.
//!
//! Python: `serve/engine/suspend.py`. The four checkpoint entry points live in `libcuda.so.1`, which is loaded at runtime
//! (Python's `ctypes.CDLL`); a machine without the driver simply reports `available() == false`. The call sequencing and
//! the error text are pure and sit behind the [`Checkpoint`] seam so they are tested without a GPU.

#![allow(dead_code)] // TODO(p4-engine-control): available/suspend/resume drive EngineControl's sleep/wake.

use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// The driver seam
// ---------------------------------------------------------------------------

/// The four process-checkpoint entry points of the CUDA driver, each returning a `CUresult`
/// (0 = success). Splitting them out lets [`suspend_with`] and [`resume_with`] be tested against a
/// fake driver, with no GPU present.
pub trait Checkpoint {
    /// `cuCheckpointProcessLock` — lock the process so its GPU state can be moved.
    fn lock(&self, pid: i32) -> i32;
    /// `cuCheckpointProcessCheckpoint` — move the GPU state to host memory and release the VRAM.
    fn checkpoint(&self, pid: i32) -> i32;
    /// `cuCheckpointProcessRestore` — put the GPU state back at the same addresses.
    fn restore(&self, pid: i32) -> i32;
    /// `cuCheckpointProcessUnlock` — let the process run on the host again.
    fn unlock(&self, pid: i32) -> i32;
}

/// Lock `pid` and move its GPU state to host memory; `None` on success, else why not (the process
/// runs on). A failed checkpoint unlocks again, so the engine is not left locked.
pub fn suspend_with(cu: &dyn Checkpoint, pid: i32) -> Option<String> {
    let rc = cu.lock(pid);
    if rc != 0 {
        return Some(format!("the driver could not lock the engine (CUresult {rc})"));
    }
    let rc = cu.checkpoint(pid);
    if rc != 0 {
        cu.unlock(pid);
        return Some(format!("the driver could not save the engine's GPU state (CUresult {rc})"));
    }
    None
}

/// Put `pid`'s GPU state back and unlock it; `None` on success, else why not.
pub fn resume_with(cu: &dyn Checkpoint, pid: i32) -> Option<String> {
    let rc = cu.restore(pid);
    if rc != 0 {
        return Some(format!("the driver could not restore the engine's GPU state (CUresult {rc})"));
    }
    let rc = cu.unlock(pid);
    if rc != 0 {
        return Some(format!("the driver could not unlock the engine (CUresult {rc})"));
    }
    None
}

// ---------------------------------------------------------------------------
// The real driver: libcuda.so.1, loaded at runtime
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
mod cuda {
    #![allow(dead_code)]
    use std::os::raw::{c_char, c_int, c_void};

    extern "C" {
        /// `void *dlopen(const char *filename, int flags)` — load the driver shared object.
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        /// `void *dlsym(void *handle, const char *symbol)` — resolve one entry point.
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    /// Bind lazily; the entry points are only called after `cuInit` succeeds.
    pub const RTLD_LAZY: c_int = 1;

    /// `CUresult fn(int pid, void *params)` — the checkpoint entry points; `params` is always NULL
    /// here, matching Python's `argtypes = [c_int, c_void_p]` with a `None` second argument.
    pub type CudaFn = unsafe extern "C" fn(c_int, *mut c_void) -> c_int;

    /// Resolve one symbol to a [`CudaFn`], or `None` when the driver does not export it.
    pub unsafe fn symbol(handle: *mut c_void, name: &str) -> Option<CudaFn> {
        let c = std::ffi::CString::new(name).ok()?;
        let ptr = dlsym(handle, c.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, CudaFn>(ptr))
        }
    }
}

#[cfg(target_os = "linux")]
struct Driver {
    lock: cuda::CudaFn,
    checkpoint: cuda::CudaFn,
    restore: cuda::CudaFn,
    unlock: cuda::CudaFn,
}

#[cfg(target_os = "linux")]
impl Checkpoint for Driver {
    fn lock(&self, pid: i32) -> i32 {
        unsafe { (self.lock)(pid, std::ptr::null_mut()) }
    }
    fn checkpoint(&self, pid: i32) -> i32 {
        unsafe { (self.checkpoint)(pid, std::ptr::null_mut()) }
    }
    fn restore(&self, pid: i32) -> i32 {
        unsafe { (self.restore)(pid, std::ptr::null_mut()) }
    }
    fn unlock(&self, pid: i32) -> i32 {
        unsafe { (self.unlock)(pid, std::ptr::null_mut()) }
    }
}

/// Load `libcuda.so.1` and resolve the checkpoint entry points, once. `None` when the driver is
/// absent or `cuInit` fails — Python's `_driver()`. The `dlopen` handle is deliberately not kept:
/// it is never closed, so the library and every pointer resolved from it stay for the process.
#[cfg(target_os = "linux")]
fn load_driver() -> Option<Driver> {
    use std::ffi::CString;
    use std::os::raw::c_uint;

    unsafe {
        let path = CString::new("libcuda.so.1").ok()?;
        let handle = cuda::dlopen(path.as_ptr(), cuda::RTLD_LAZY);
        if handle.is_null() {
            return None;
        }
        let lock = cuda::symbol(handle, "cuCheckpointProcessLock")?;
        let checkpoint = cuda::symbol(handle, "cuCheckpointProcessCheckpoint")?;
        let restore = cuda::symbol(handle, "cuCheckpointProcessRestore")?;
        let unlock = cuda::symbol(handle, "cuCheckpointProcessUnlock")?;

        let init_name = CString::new("cuInit").ok()?;
        let init_ptr = cuda::dlsym(handle, init_name.as_ptr());
        if init_ptr.is_null() {
            return None;
        }
        type InitFn = unsafe extern "C" fn(c_uint) -> i32;
        let init: InitFn = std::mem::transmute(init_ptr);
        if init(0) != 0 {
            return None;
        }
        Some(Driver {
            lock,
            checkpoint,
            restore,
            unlock,
        })
    }
}

/// Elsewhere the driver offers no process checkpoint, so the engine is unloaded instead.
#[cfg(not(target_os = "linux"))]
struct Driver;

#[cfg(not(target_os = "linux"))]
impl Checkpoint for Driver {
    fn lock(&self, _pid: i32) -> i32 {
        1
    }
    fn checkpoint(&self, _pid: i32) -> i32 {
        1
    }
    fn restore(&self, _pid: i32) -> i32 {
        1
    }
    fn unlock(&self, _pid: i32) -> i32 {
        1
    }
}

#[cfg(not(target_os = "linux"))]
fn load_driver() -> Option<Driver> {
    None
}

/// The driver, initialized once; `None` when this machine cannot checkpoint a process.
fn driver() -> Option<&'static Driver> {
    static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
    DRIVER.get_or_init(load_driver).as_ref()
}

/// Whether the driver can suspend a process here.
pub fn available() -> bool {
    driver().is_some()
}

/// Lock `pid` and move its GPU state to host memory; `None` on success, else why not.
pub fn suspend(pid: i32) -> Option<String> {
    match driver() {
        None => Some("the driver cannot suspend a process here".to_string()),
        Some(cu) => suspend_with(cu, pid),
    }
}

/// Put `pid`'s GPU state back and unlock it; `None` on success, else why not.
pub fn resume(pid: i32) -> Option<String> {
    match driver() {
        None => Some("the driver cannot resume a process here".to_string()),
        Some(cu) => resume_with(cu, pid),
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// A fake driver: records every call in order and hands back queued `CUresult`s (the last one
    /// repeats once the queue runs out), so the sequencing and the error text can be pinned down.
    struct Fake {
        calls: Mutex<Vec<String>>,
        results: Vec<i32>,
    }

    impl Fake {
        fn new(results: &[i32]) -> Fake {
            Fake {
                calls: Mutex::new(Vec::new()),
                results: results.to_vec(),
            }
        }

        fn record(&self, name: &str) -> i32 {
            let mut calls = self.calls.lock().unwrap();
            calls.push(name.to_string());
            let idx = calls.len() - 1;
            self.results
                .get(idx)
                .copied()
                .unwrap_or_else(|| *self.results.last().unwrap())
        }

        fn seq(&self) -> String {
            self.calls.lock().unwrap().join(",")
        }
    }

    impl Checkpoint for Fake {
        fn lock(&self, _pid: i32) -> i32 {
            self.record("lock")
        }
        fn checkpoint(&self, _pid: i32) -> i32 {
            self.record("checkpoint")
        }
        fn restore(&self, _pid: i32) -> i32 {
            self.record("restore")
        }
        fn unlock(&self, _pid: i32) -> i32 {
            self.record("unlock")
        }
    }

    #[test]
    fn a_successful_suspend_locks_then_checkpoints_and_leaves_the_engine_locked() {
        let cu = Fake::new(&[0, 0]);
        assert_eq!(suspend_with(&cu, 4242), None);
        assert_eq!(cu.seq(), "lock,checkpoint");
    }

    #[test]
    fn a_lock_that_fails_reports_it_and_touches_nothing_else() {
        let cu = Fake::new(&[7]);
        assert_eq!(
            suspend_with(&cu, 1),
            Some("the driver could not lock the engine (CUresult 7)".to_string())
        );
        assert_eq!(cu.seq(), "lock");
    }

    #[test]
    fn a_failed_checkpoint_unlocks_again_so_the_engine_is_not_left_locked() {
        let cu = Fake::new(&[0, 5]);
        assert_eq!(
            suspend_with(&cu, 1),
            Some("the driver could not save the engine's GPU state (CUresult 5)".to_string())
        );
        assert_eq!(cu.seq(), "lock,checkpoint,unlock");
    }

    #[test]
    fn a_successful_resume_restores_then_unlocks() {
        let cu = Fake::new(&[0, 0]);
        assert_eq!(resume_with(&cu, 4242), None);
        assert_eq!(cu.seq(), "restore,unlock");
    }

    #[test]
    fn a_failed_restore_reports_it_and_does_not_unlock() {
        let cu = Fake::new(&[3]);
        assert_eq!(
            resume_with(&cu, 1),
            Some("the driver could not restore the engine's GPU state (CUresult 3)".to_string())
        );
        assert_eq!(cu.seq(), "restore");
    }

    #[test]
    fn a_failed_unlock_reports_it_after_a_successful_restore() {
        let cu = Fake::new(&[0, 9]);
        assert_eq!(
            resume_with(&cu, 1),
            Some("the driver could not unlock the engine (CUresult 9)".to_string())
        );
        assert_eq!(cu.seq(), "restore,unlock");
    }
}