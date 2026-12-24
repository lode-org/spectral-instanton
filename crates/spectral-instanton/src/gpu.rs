//! Runtime-loaded CUDA / cuSOLVER / cuBLAS GPU accelerator with zero compile-time
//! CUDA link dependencies.
//!
//! Mirrors the runtime `dlopen` architecture in `GPRidge` (`CusolverEigh.cpp`):
//! `libnvJitLink`, `libcublas`, `libcublasLt`, `libcudart`, and `libcusolver`
//! (supporting CUDA 13.x, 12.x, and 11.x sonames) are loaded lazily via
//! `libloading`, with process-lifetime cached `cusolverDnHandle_t` and
//! `cublasHandle_t` contexts and grow-only device scratch buffers.
//!
//! When no CUDA runtime or GPU device is available, [`gpu_available`] returns
//! `false` and every operation returns an error or falls back transparently to
//! the CPU backend.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::{Mutex, OnceLock};

use libloading::Library;
use ndarray::{Array1, Array2, ArrayView2};

use crate::error::SiError;

const CUDA_SUCCESS: c_int = 0;
const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;

const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

const CUSOLVER_STATUS_SUCCESS: c_int = 0;
const CUSOLVER_EIG_MODE_NOVECTOR: c_int = 0;
const CUSOLVER_EIG_MODE_VECTOR: c_int = 1;

const CUBLAS_STATUS_SUCCESS: c_int = 0;
const CUBLAS_FILL_MODE_LOWER: c_int = 0;
const CUBLAS_FILL_MODE_UPPER: c_int = 1;
const CUBLAS_OP_N: c_int = 0;

/// Minimum matrix order `n` where GPU `cusolverDnDsyevd` / `cusolverDnDpotrf`
/// amortizes host-device transfer overhead.
pub const MIN_GPU_DENSE_ORDER: usize = 128;

/// Static device telemetry reported in Cap'n Proto provenance records.
#[derive(Debug, Clone, Default)]
pub struct GpuDeviceInfo {
    pub available: bool,
    pub device_id: i32,
    pub device_name: String,
    pub compute_cap_major: i32,
    pub compute_cap_minor: i32,
    pub multiprocessor_count: i32,
    pub total_memory_bytes: u64,
    pub free_memory_bytes: u64,
    pub peak_scratch_bytes: u64,
    pub driver_version: i32,
    pub runtime_version: i32,
    pub cuda_soname: String,
    pub cusolver_soname: String,
    pub cublas_soname: String,
}

type CudaMallocFn = unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int;
type CudaFreeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CudaMemcpyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int;
type CudaDeviceSynchronizeFn = unsafe extern "C" fn() -> c_int;
type CudaGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CudaSetDeviceFn = unsafe extern "C" fn(c_int) -> c_int;
type CudaDeviceGetAttributeFn = unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int;
type CudaMemGetInfoFn = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type CudaDriverGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;
type CudaRuntimeGetVersionFn = unsafe extern "C" fn(*mut c_int) -> c_int;

type CuInitFn = unsafe extern "C" fn(u32) -> c_int;
type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

type CusolverDnCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CusolverDnDsyevdBufferSizeFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    *const f64,
    c_int,
    *const f64,
    *mut c_int,
) -> c_int;
type CusolverDnDsyevdFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    *mut f64,
    c_int,
    *mut f64,
    *mut f64,
    c_int,
    *mut c_int,
) -> c_int;
type CusolverDnDpotrfBufferSizeFn =
    unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut f64, c_int, *mut c_int) -> c_int;
type CusolverDnDpotrfFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    *mut f64,
    c_int,
    *mut f64,
    c_int,
    *mut c_int,
) -> c_int;

type CublasCreateFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type CublasDgemmFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f64,
    *const f64,
    c_int,
    *const f64,
    c_int,
    *const f64,
    *mut f64,
    c_int,
) -> c_int;
type CublasDsyrkFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f64,
    *const f64,
    c_int,
    *const f64,
    *mut f64,
    c_int,
) -> c_int;

struct DeviceScratch {
    ptr: *mut c_void,
    bytes: usize,
}

// Raw device pointers are only accessed while holding `GpuRuntime.state` Mutex.
unsafe impl Send for DeviceScratch {}

struct GpuMutableState {
    cusolver_ctx: *mut c_void,
    cublas_ctx: *mut c_void,
    buf_a: DeviceScratch,
    buf_b: DeviceScratch,
    buf_c: DeviceScratch,
    buf_w: DeviceScratch,
    buf_work: DeviceScratch,
    buf_info: DeviceScratch,
    peak_scratch_bytes: u64,
}

unsafe impl Send for GpuMutableState {}

impl GpuMutableState {
    fn new() -> Self {
        Self {
            cusolver_ctx: std::ptr::null_mut(),
            cublas_ctx: std::ptr::null_mut(),
            buf_a: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            buf_b: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            buf_c: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            buf_w: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            buf_work: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            buf_info: DeviceScratch {
                ptr: std::ptr::null_mut(),
                bytes: 0,
            },
            peak_scratch_bytes: 0,
        }
    }

    fn current_scratch_bytes(&self) -> u64 {
        (self.buf_a.bytes
            + self.buf_b.bytes
            + self.buf_c.bytes
            + self.buf_w.bytes
            + self.buf_work.bytes
            + self.buf_info.bytes) as u64
    }
}

struct GpuRuntime {
    _preload: Vec<Library>,
    _cudart_lib: Library,
    _cusolver_lib: Library,
    _cublas_lib: Option<Library>,
    cuda_malloc: CudaMallocFn,
    cuda_free: CudaFreeFn,
    cuda_memcpy: CudaMemcpyFn,
    cuda_device_sync: CudaDeviceSynchronizeFn,
    cuda_set_device: CudaSetDeviceFn,
    cuda_mem_get_info: Option<CudaMemGetInfoFn>,
    cusolver_create: CusolverDnCreateFn,
    cusolver_dsyevd_buf: CusolverDnDsyevdBufferSizeFn,
    cusolver_dsyevd: CusolverDnDsyevdFn,
    cusolver_dpotrf_buf: Option<CusolverDnDpotrfBufferSizeFn>,
    cusolver_dpotrf: Option<CusolverDnDpotrfFn>,
    cublas_create: Option<CublasCreateFn>,
    cublas_dgemm: Option<CublasDgemmFn>,
    cublas_dsyrk: Option<CublasDsyrkFn>,
    base_info: GpuDeviceInfo,
    state: Mutex<GpuMutableState>,
}

unsafe impl Send for GpuRuntime {}
unsafe impl Sync for GpuRuntime {}

fn open_first_lib(candidates: &[&str]) -> Option<(Library, String)> {
    for &name in candidates {
        #[cfg(unix)]
        let loaded = unsafe {
            libloading::os::unix::Library::open(Some(name), libc::RTLD_LAZY | libc::RTLD_GLOBAL)
                .map(Library::from)
        };
        #[cfg(not(unix))]
        let loaded = unsafe { Library::new(name) };

        if let Ok(lib) = loaded {
            return Some((lib, name.to_string()));
        }
    }
    None
}

fn query_driver_device_name(dev_id: i32) -> Option<String> {
    let (lib, _) = open_first_lib(&["libcuda.so.1", "libcuda.so"])?;
    unsafe {
        let cu_init: CuInitFn = *lib.get(b"cuInit\0").ok()?;
        let cu_dev_get: CuDeviceGetFn = *lib.get(b"cuDeviceGet\0").ok()?;
        let cu_dev_name: CuDeviceGetNameFn = *lib.get(b"cuDeviceGetName\0").ok()?;
        let _ = cu_init(0);
        let mut dev: c_int = 0;
        if cu_dev_get(&mut dev, dev_id) != 0 {
            return None;
        }
        let mut buf = [0_i8; 256];
        if cu_dev_name(buf.as_mut_ptr(), buf.len() as c_int, dev) != 0 {
            return None;
        }
        let s = CStr::from_ptr(buf.as_ptr())
            .to_string_lossy()
            .trim()
            .to_string();
        if s.is_empty() {
            None
        } else {
            Some(s)
        }
    }
}

fn load_gpu_runtime() -> Option<GpuRuntime> {
    // Respect CUDA_VISIBLE_DEVICES="" as explicit CPU-only override.
    if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
        let t = vis.trim();
        if t.is_empty() || t == "-1" || t.eq_ignore_ascii_case("none") {
            return None;
        }
    }

    // Preload nvJitLink & cuBLAS globally with RTLD_LAZY so cuSOLVER resolves
    // matching CUDA 13 / 12 / 11 toolkit libraries cleanly.
    let mut preload = Vec::new();
    for group in [
        &[
            "libnvJitLink.so.13",
            "libnvJitLink.so.12",
            "libnvJitLink.so",
        ][..],
        &["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"][..],
    ] {
        if let Some((lib, _)) = open_first_lib(group) {
            preload.push(lib);
        }
    }

    let (cublas_lib, cublas_soname) = match open_first_lib(&[
        "libcublas.so.13",
        "libcublas.so.12",
        "libcublas.so.11",
        "libcublas.so",
    ]) {
        Some((lib, name)) => (Some(lib), name),
        None => (None, String::new()),
    };

    let (cudart_lib, cuda_soname) = open_first_lib(&[
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so",
        "libcudart.so.11.0",
        "libcudart.so.11",
    ])?;

    let (cusolver_lib, cusolver_soname) = open_first_lib(&[
        "libcusolver.so.13",
        "libcusolver.so.12",
        "libcusolver.so.11",
        "libcusolver.so",
    ])?;

    unsafe {
        let cuda_malloc: CudaMallocFn = *cudart_lib.get(b"cudaMalloc\0").ok()?;
        let cuda_free: CudaFreeFn = *cudart_lib.get(b"cudaFree\0").ok()?;
        let cuda_memcpy: CudaMemcpyFn = *cudart_lib.get(b"cudaMemcpy\0").ok()?;
        let cuda_device_sync: CudaDeviceSynchronizeFn =
            *cudart_lib.get(b"cudaDeviceSynchronize\0").ok()?;
        let cuda_get_dev_count: CudaGetDeviceCountFn =
            *cudart_lib.get(b"cudaGetDeviceCount\0").ok()?;
        let cuda_set_device: CudaSetDeviceFn = *cudart_lib.get(b"cudaSetDevice\0").ok()?;
        let cuda_dev_attr: Option<CudaDeviceGetAttributeFn> = cudart_lib
            .get::<CudaDeviceGetAttributeFn>(b"cudaDeviceGetAttribute\0")
            .ok()
            .map(|s| *s);
        let cuda_mem_get_info: Option<CudaMemGetInfoFn> = cudart_lib
            .get::<CudaMemGetInfoFn>(b"cudaMemGetInfo\0")
            .ok()
            .map(|s| *s);
        let cuda_drv_ver: Option<CudaDriverGetVersionFn> = cudart_lib
            .get::<CudaDriverGetVersionFn>(b"cudaDriverGetVersion\0")
            .ok()
            .map(|s| *s);
        let cuda_rt_ver: Option<CudaRuntimeGetVersionFn> = cudart_lib
            .get::<CudaRuntimeGetVersionFn>(b"cudaRuntimeGetVersion\0")
            .ok()
            .map(|s| *s);

        let mut count: c_int = 0;
        if cuda_get_dev_count(&mut count) != CUDA_SUCCESS || count <= 0 {
            return None;
        }
        let dev_id: c_int = 0;
        if cuda_set_device(dev_id) != CUDA_SUCCESS {
            return None;
        }

        let cusolver_create: CusolverDnCreateFn = *cusolver_lib.get(b"cusolverDnCreate\0").ok()?;
        let cusolver_dsyevd_buf: CusolverDnDsyevdBufferSizeFn =
            *cusolver_lib.get(b"cusolverDnDsyevd_bufferSize\0").ok()?;
        let cusolver_dsyevd: CusolverDnDsyevdFn = *cusolver_lib.get(b"cusolverDnDsyevd\0").ok()?;
        let cusolver_dpotrf_buf: Option<CusolverDnDpotrfBufferSizeFn> = cusolver_lib
            .get::<CusolverDnDpotrfBufferSizeFn>(b"cusolverDnDpotrf_bufferSize\0")
            .ok()
            .map(|s| *s);
        let cusolver_dpotrf: Option<CusolverDnDpotrfFn> = cusolver_lib
            .get::<CusolverDnDpotrfFn>(b"cusolverDnDpotrf\0")
            .ok()
            .map(|s| *s);

        let (cublas_create, cublas_dgemm, cublas_dsyrk) = if let Some(ref cbl) = cublas_lib {
            (
                cbl.get::<CublasCreateFn>(b"cublasCreate_v2\0")
                    .ok()
                    .map(|s| *s),
                cbl.get::<CublasDgemmFn>(b"cublasDgemm_v2\0")
                    .ok()
                    .map(|s| *s),
                cbl.get::<CublasDsyrkFn>(b"cublasDsyrk_v2\0")
                    .ok()
                    .map(|s| *s),
            )
        } else {
            (None, None, None)
        };

        let mut cc_maj = 0;
        let mut cc_min = 0;
        let mut sm_count = 0;
        if let Some(attr_fn) = cuda_dev_attr {
            let _ = attr_fn(&mut cc_maj, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, dev_id);
            let _ = attr_fn(&mut cc_min, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, dev_id);
            let _ = attr_fn(&mut sm_count, CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, dev_id);
        }
        let mut free_mem: usize = 0;
        let mut total_mem: usize = 0;
        if let Some(mem_fn) = cuda_mem_get_info {
            let _ = mem_fn(&mut free_mem, &mut total_mem);
        }
        let mut driver_version = 0;
        let mut runtime_version = 0;
        if let Some(f) = cuda_drv_ver {
            let _ = f(&mut driver_version);
        }
        if let Some(f) = cuda_rt_ver {
            let _ = f(&mut runtime_version);
        }
        let device_name = query_driver_device_name(dev_id)
            .unwrap_or_else(|| format!("CUDA GPU (cc {cc_maj}.{cc_min})"));

        let base_info = GpuDeviceInfo {
            available: true,
            device_id: dev_id,
            device_name,
            compute_cap_major: cc_maj,
            compute_cap_minor: cc_min,
            multiprocessor_count: sm_count,
            total_memory_bytes: total_mem as u64,
            free_memory_bytes: free_mem as u64,
            peak_scratch_bytes: 0,
            driver_version,
            runtime_version,
            cuda_soname,
            cusolver_soname,
            cublas_soname,
        };

        Some(GpuRuntime {
            _preload: preload,
            _cudart_lib: cudart_lib,
            _cusolver_lib: cusolver_lib,
            _cublas_lib: cublas_lib,
            cuda_malloc,
            cuda_free,
            cuda_memcpy,
            cuda_device_sync,
            cuda_set_device,
            cuda_mem_get_info,
            cusolver_create,
            cusolver_dsyevd_buf,
            cusolver_dsyevd,
            cusolver_dpotrf_buf,
            cusolver_dpotrf,
            cublas_create,
            cublas_dgemm,
            cublas_dsyrk,
            base_info,
            state: Mutex::new(GpuMutableState::new()),
        })
    }
}

fn runtime() -> Option<&'static GpuRuntime> {
    static RT: OnceLock<Option<GpuRuntime>> = OnceLock::new();
    RT.get_or_init(load_gpu_runtime).as_ref()
}

impl GpuRuntime {
    fn reserve(&self, slot: &mut DeviceScratch, bytes: usize) -> Result<*mut c_void, SiError> {
        let need = bytes.max(8);
        if !slot.ptr.is_null() && slot.bytes >= need {
            return Ok(slot.ptr);
        }
        if !slot.ptr.is_null() {
            unsafe {
                let _ = (self.cuda_free)(slot.ptr);
            }
            slot.ptr = std::ptr::null_mut();
            slot.bytes = 0;
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cuda_malloc)(&mut ptr, need) };
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return Err(SiError::runtime(format!(
                "cudaMalloc({need} bytes) failed with rc={rc}"
            )));
        }
        slot.ptr = ptr;
        slot.bytes = need;
        Ok(ptr)
    }

    fn ensure_cusolver(&self, st: &mut GpuMutableState) -> Result<*mut c_void, SiError> {
        if !st.cusolver_ctx.is_null() {
            return Ok(st.cusolver_ctx);
        }
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.cusolver_create)(&mut handle) };
        if rc != CUSOLVER_STATUS_SUCCESS || handle.is_null() {
            return Err(SiError::runtime(format!(
                "cusolverDnCreate failed with rc={rc}"
            )));
        }
        st.cusolver_ctx = handle;
        Ok(handle)
    }

    fn ensure_cublas(&self, st: &mut GpuMutableState) -> Result<*mut c_void, SiError> {
        if !st.cublas_ctx.is_null() {
            return Ok(st.cublas_ctx);
        }
        let create = self
            .cublas_create
            .ok_or_else(|| SiError::runtime("cublasCreate_v2 symbol unavailable"))?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { create(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return Err(SiError::runtime(format!(
                "cublasCreate_v2 failed with rc={rc}"
            )));
        }
        st.cublas_ctx = handle;
        Ok(handle)
    }

    fn record_peak(&self, st: &mut GpuMutableState) {
        let cur = st.current_scratch_bytes();
        if cur > st.peak_scratch_bytes {
            st.peak_scratch_bytes = cur;
        }
    }
}

/// Returns `true` when CUDA runtime, cuSOLVER, and at least one GPU device are usable.
pub fn gpu_available() -> bool {
    runtime().is_some()
}

/// Snapshot of the active CUDA GPU device and high-water scratch pool bytes.
pub fn gpu_device_info() -> GpuDeviceInfo {
    let Some(rt) = runtime() else {
        return GpuDeviceInfo::default();
    };
    let mut info = rt.base_info.clone();
    if let Ok(st) = rt.state.lock() {
        info.peak_scratch_bytes = st.peak_scratch_bytes;
    }
    if let Some(mem_fn) = rt.cuda_mem_get_info {
        let mut free_mem: usize = 0;
        let mut total_mem: usize = 0;
        unsafe {
            if mem_fn(&mut free_mem, &mut total_mem) == CUDA_SUCCESS {
                info.free_memory_bytes = free_mem as u64;
                info.total_memory_bytes = total_mem as u64;
            }
        }
    }
    info
}

/// High-water device bytes allocated in the `spectral-instanton` GPU scratch pool.
pub fn gpu_peak_scratch_bytes() -> u64 {
    runtime()
        .and_then(|rt| rt.state.lock().ok().map(|st| st.peak_scratch_bytes))
        .unwrap_or(0)
}

/// Ascending eigenvalues of a symmetric matrix via `cusolverDnDsyevd`
/// (`CUSOLVER_EIG_MODE_NOVECTOR`).
pub fn gpu_symmetric_eigenvalues_only(matrix: ArrayView2<f64>) -> Result<Array1<f64>, SiError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SiError::value(
            "gpu_symmetric_eigenvalues_only requires a non-empty square matrix",
        ));
    }
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let n_i32 = i32::try_from(n).map_err(|_| SiError::value("matrix dimension exceeds i32"))?;

    // Symmetric matrix is invariant under transpose: row-major contiguous bytes
    // are identically column-major.
    let owned;
    let slice: &[f64] = match matrix.as_slice() {
        Some(s) => s,
        None => {
            owned = matrix.to_owned();
            owned
                .as_slice()
                .ok_or_else(|| SiError::runtime("non-contiguous owned matrix"))?
        }
    };

    let bytes_a = n
        .checked_mul(n)
        .and_then(|c| c.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| SiError::value("matrix byte size overflow"))?;
    let bytes_w = n * std::mem::size_of::<f64>();

    let mut st = rt
        .state
        .lock()
        .map_err(|_| SiError::runtime("poisoned GPU state mutex"))?;
    unsafe {
        let rc = (rt.cuda_set_device)(rt.base_info.device_id);
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
        }
        let handle = rt.ensure_cusolver(&mut st)?;
        let d_a = rt.reserve(&mut st.buf_a, bytes_a)? as *mut f64;
        let d_w = rt.reserve(&mut st.buf_w, bytes_w)? as *mut f64;
        let d_info = rt.reserve(&mut st.buf_info, std::mem::size_of::<c_int>())? as *mut c_int;

        let rc = (rt.cuda_memcpy)(
            d_a as *mut c_void,
            slice.as_ptr() as *const c_void,
            bytes_a,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(A, HtoD) rc={rc}")));
        }

        let mut lwork: c_int = 0;
        let rc = (rt.cusolver_dsyevd_buf)(
            handle,
            CUSOLVER_EIG_MODE_NOVECTOR,
            CUBLAS_FILL_MODE_LOWER,
            n_i32,
            d_a,
            n_i32,
            d_w,
            &mut lwork,
        );
        if rc != CUSOLVER_STATUS_SUCCESS || lwork < 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDsyevd_bufferSize rc={rc} lwork={lwork}"
            )));
        }
        let work_bytes = (lwork.max(1) as usize) * std::mem::size_of::<f64>();
        let d_work = rt.reserve(&mut st.buf_work, work_bytes)? as *mut f64;
        rt.record_peak(&mut st);

        let rc = (rt.cusolver_dsyevd)(
            handle,
            CUSOLVER_EIG_MODE_NOVECTOR,
            CUBLAS_FILL_MODE_LOWER,
            n_i32,
            d_a,
            n_i32,
            d_w,
            d_work,
            lwork,
            d_info,
        );
        if rc != CUSOLVER_STATUS_SUCCESS {
            return Err(SiError::runtime(format!("cusolverDnDsyevd rc={rc}")));
        }
        let rc = (rt.cuda_device_sync)();
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaDeviceSynchronize rc={rc}")));
        }
        let mut dev_info: c_int = 1;
        let rc = (rt.cuda_memcpy)(
            &mut dev_info as *mut c_int as *mut c_void,
            d_info as *const c_void,
            std::mem::size_of::<c_int>(),
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS || dev_info != 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDsyevd info={dev_info} memcpy_rc={rc}"
            )));
        }

        let mut w = vec![0.0_f64; n];
        let rc = (rt.cuda_memcpy)(
            w.as_mut_ptr() as *mut c_void,
            d_w as *const c_void,
            bytes_w,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(W, DtoH) rc={rc}")));
        }
        Ok(Array1::from_vec(w))
    }
}

/// Full symmetric eigendecomposition (ascending eigenvalues + orthonormal column
/// eigenvectors) via `cusolverDnDsyevd` (`CUSOLVER_EIG_MODE_VECTOR`).
pub fn gpu_symmetric_eigh(matrix: ArrayView2<f64>) -> Result<(Array1<f64>, Array2<f64>), SiError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SiError::value(
            "gpu_symmetric_eigh requires a non-empty square matrix",
        ));
    }
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let n_i32 = i32::try_from(n).map_err(|_| SiError::value("matrix dimension exceeds i32"))?;

    let owned;
    let slice: &[f64] = match matrix.as_slice() {
        Some(s) => s,
        None => {
            owned = matrix.to_owned();
            owned
                .as_slice()
                .ok_or_else(|| SiError::runtime("non-contiguous owned matrix"))?
        }
    };

    let bytes_a = n
        .checked_mul(n)
        .and_then(|c| c.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| SiError::value("matrix byte size overflow"))?;
    let bytes_w = n * std::mem::size_of::<f64>();

    let mut st = rt
        .state
        .lock()
        .map_err(|_| SiError::runtime("poisoned GPU state mutex"))?;
    unsafe {
        let rc = (rt.cuda_set_device)(rt.base_info.device_id);
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
        }
        let handle = rt.ensure_cusolver(&mut st)?;
        let d_a = rt.reserve(&mut st.buf_a, bytes_a)? as *mut f64;
        let d_w = rt.reserve(&mut st.buf_w, bytes_w)? as *mut f64;
        let d_info = rt.reserve(&mut st.buf_info, std::mem::size_of::<c_int>())? as *mut c_int;

        let rc = (rt.cuda_memcpy)(
            d_a as *mut c_void,
            slice.as_ptr() as *const c_void,
            bytes_a,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(A, HtoD) rc={rc}")));
        }

        let mut lwork: c_int = 0;
        let rc = (rt.cusolver_dsyevd_buf)(
            handle,
            CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER,
            n_i32,
            d_a,
            n_i32,
            d_w,
            &mut lwork,
        );
        if rc != CUSOLVER_STATUS_SUCCESS || lwork < 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDsyevd_bufferSize rc={rc} lwork={lwork}"
            )));
        }
        let work_bytes = (lwork.max(1) as usize) * std::mem::size_of::<f64>();
        let d_work = rt.reserve(&mut st.buf_work, work_bytes)? as *mut f64;
        rt.record_peak(&mut st);

        let rc = (rt.cusolver_dsyevd)(
            handle,
            CUSOLVER_EIG_MODE_VECTOR,
            CUBLAS_FILL_MODE_LOWER,
            n_i32,
            d_a,
            n_i32,
            d_w,
            d_work,
            lwork,
            d_info,
        );
        if rc != CUSOLVER_STATUS_SUCCESS {
            return Err(SiError::runtime(format!("cusolverDnDsyevd rc={rc}")));
        }
        let rc = (rt.cuda_device_sync)();
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaDeviceSynchronize rc={rc}")));
        }
        let mut dev_info: c_int = 1;
        let rc = (rt.cuda_memcpy)(
            &mut dev_info as *mut c_int as *mut c_void,
            d_info as *const c_void,
            std::mem::size_of::<c_int>(),
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS || dev_info != 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDsyevd info={dev_info} memcpy_rc={rc}"
            )));
        }

        let mut w = vec![0.0_f64; n];
        let mut v_col = vec![0.0_f64; n * n];
        let rc = (rt.cuda_memcpy)(
            w.as_mut_ptr() as *mut c_void,
            d_w as *const c_void,
            bytes_w,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(W, DtoH) rc={rc}")));
        }
        let rc = (rt.cuda_memcpy)(
            v_col.as_mut_ptr() as *mut c_void,
            d_a as *const c_void,
            bytes_a,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(V, DtoH) rc={rc}")));
        }
        // cuSOLVER returns eigenvectors column-major (eigenvector j occupies v_col[j*n..(j+1)*n]).
        // Transpose into row-major so evecs[(i, j)] = component i of eigenvector j.
        let mut evecs = Array2::zeros((n, n));
        for j in 0..n {
            for i in 0..n {
                evecs[(i, j)] = v_col[j * n + i];
            }
        }
        Ok((Array1::from_vec(w), evecs))
    }
}

/// Lower-triangular Cholesky factor `L` (`A = L L^T`) of a row-major symmetric
/// positive-definite matrix `a` via `cusolverDnDpotrf`.
///
/// Exploits zero-transpose duality: row-major symmetric `A` equals column-major
/// `A`, and column-major upper factor `U` (`U^T U = A`) read in row-major order
/// is identically lower-triangular `L = U^T` (`L L^T = A`).
pub fn gpu_cholesky_lower(a_row_major: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
    if n == 0 || a_row_major.len() != n * n {
        return Err(SiError::value("gpu_cholesky_lower: invalid matrix shape"));
    }
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let potrf_buf = rt
        .cusolver_dpotrf_buf
        .ok_or_else(|| SiError::runtime("cusolverDnDpotrf_bufferSize unavailable"))?;
    let potrf = rt
        .cusolver_dpotrf
        .ok_or_else(|| SiError::runtime("cusolverDnDpotrf unavailable"))?;
    let n_i32 = i32::try_from(n).map_err(|_| SiError::value("matrix dimension exceeds i32"))?;
    let bytes_a = n
        .checked_mul(n)
        .and_then(|c| c.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| SiError::value("matrix byte size overflow"))?;

    let mut st = rt
        .state
        .lock()
        .map_err(|_| SiError::runtime("poisoned GPU state mutex"))?;
    unsafe {
        let rc = (rt.cuda_set_device)(rt.base_info.device_id);
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
        }
        let handle = rt.ensure_cusolver(&mut st)?;
        let d_a = rt.reserve(&mut st.buf_a, bytes_a)? as *mut f64;
        let d_info = rt.reserve(&mut st.buf_info, std::mem::size_of::<c_int>())? as *mut c_int;

        let rc = (rt.cuda_memcpy)(
            d_a as *mut c_void,
            a_row_major.as_ptr() as *const c_void,
            bytes_a,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(A, HtoD) rc={rc}")));
        }
        let mut lwork: c_int = 0;
        let rc = potrf_buf(
            handle,
            CUBLAS_FILL_MODE_UPPER,
            n_i32,
            d_a,
            n_i32,
            &mut lwork,
        );
        if rc != CUSOLVER_STATUS_SUCCESS || lwork < 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDpotrf_bufferSize rc={rc} lwork={lwork}"
            )));
        }
        let work_bytes = (lwork.max(1) as usize) * std::mem::size_of::<f64>();
        let d_work = rt.reserve(&mut st.buf_work, work_bytes)? as *mut f64;
        rt.record_peak(&mut st);

        let rc = potrf(
            handle,
            CUBLAS_FILL_MODE_UPPER,
            n_i32,
            d_a,
            n_i32,
            d_work,
            lwork,
            d_info,
        );
        if rc != CUSOLVER_STATUS_SUCCESS {
            return Err(SiError::runtime(format!("cusolverDnDpotrf rc={rc}")));
        }
        let rc = (rt.cuda_device_sync)();
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaDeviceSynchronize rc={rc}")));
        }
        let mut dev_info: c_int = 1;
        let rc = (rt.cuda_memcpy)(
            &mut dev_info as *mut c_int as *mut c_void,
            d_info as *const c_void,
            std::mem::size_of::<c_int>(),
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS || dev_info != 0 {
            return Err(SiError::runtime(format!(
                "cusolverDnDpotrf info={dev_info} memcpy_rc={rc}"
            )));
        }

        let mut l_row = vec![0.0_f64; n * n];
        let rc = (rt.cuda_memcpy)(
            l_row.as_mut_ptr() as *mut c_void,
            d_a as *const c_void,
            bytes_a,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(L, DtoH) rc={rc}")));
        }
        for r in 0..n {
            for c in (r + 1)..n {
                l_row[r * n + c] = 0.0;
            }
        }
        Ok(l_row)
    }
}

/// Row-major dense matrix multiply `C = A * B` (`A: m x k`, `B: k x n`, `C: m x n`)
/// via `cublasDgemm_v2` using zero-transpose row/column duality (`C^T = B^T A^T`).
pub fn gpu_dgemm_row_major(
    a: &[f64],
    b: &[f64],
    m: usize,
    k: usize,
    n: usize,
) -> Result<Vec<f64>, SiError> {
    if a.len() != m * k || b.len() != k * n || m == 0 || k == 0 || n == 0 {
        return Err(SiError::value("gpu_dgemm_row_major: invalid dimensions"));
    }
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let dgemm = rt
        .cublas_dgemm
        .ok_or_else(|| SiError::runtime("cublasDgemm_v2 unavailable"))?;
    let m_i32 = i32::try_from(m).map_err(|_| SiError::value("m exceeds i32"))?;
    let k_i32 = i32::try_from(k).map_err(|_| SiError::value("k exceeds i32"))?;
    let n_i32 = i32::try_from(n).map_err(|_| SiError::value("n exceeds i32"))?;
    let bytes_a = m * k * std::mem::size_of::<f64>();
    let bytes_b = k * n * std::mem::size_of::<f64>();
    let bytes_c = m * n * std::mem::size_of::<f64>();

    let mut st = rt
        .state
        .lock()
        .map_err(|_| SiError::runtime("poisoned GPU state mutex"))?;
    unsafe {
        let rc = (rt.cuda_set_device)(rt.base_info.device_id);
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
        }
        let handle = rt.ensure_cublas(&mut st)?;
        let d_a = rt.reserve(&mut st.buf_a, bytes_a)? as *mut f64;
        let d_b = rt.reserve(&mut st.buf_b, bytes_b)? as *mut f64;
        let d_c = rt.reserve(&mut st.buf_c, bytes_c)? as *mut f64;
        rt.record_peak(&mut st);

        let rc = (rt.cuda_memcpy)(
            d_a as *mut c_void,
            a.as_ptr() as *const c_void,
            bytes_a,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(A, HtoD) rc={rc}")));
        }
        let rc = (rt.cuda_memcpy)(
            d_b as *mut c_void,
            b.as_ptr() as *const c_void,
            bytes_b,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(B, HtoD) rc={rc}")));
        }
        let alpha = 1.0_f64;
        let beta = 0.0_f64;
        let rc = dgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            n_i32,
            m_i32,
            k_i32,
            &alpha,
            d_b,
            n_i32,
            d_a,
            k_i32,
            &beta,
            d_c,
            n_i32,
        );
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(SiError::runtime(format!("cublasDgemm_v2 rc={rc}")));
        }
        let rc = (rt.cuda_device_sync)();
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaDeviceSynchronize rc={rc}")));
        }
        let mut c = vec![0.0_f64; m * n];
        let rc = (rt.cuda_memcpy)(
            c.as_mut_ptr() as *mut c_void,
            d_c as *const c_void,
            bytes_c,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        );
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaMemcpy(C, DtoH) rc={rc}")));
        }
        Ok(c)
    }
}

/// Allocate device memory and copy `data` host-to-device for CUDA `DLPackTensor`.
pub fn gpu_alloc_copy_h2d(data: &[f64]) -> Result<(*mut c_void, i32), SiError> {
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let bytes = data
        .len()
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| SiError::value("CUDA buffer byte size overflow"))?
        .max(8);
    unsafe {
        let rc = (rt.cuda_set_device)(rt.base_info.device_id);
        if rc != CUDA_SUCCESS {
            return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = (rt.cuda_malloc)(&mut ptr, bytes);
        if rc != CUDA_SUCCESS || ptr.is_null() {
            return Err(SiError::runtime(format!(
                "cudaMalloc({bytes}) failed rc={rc}"
            )));
        }
        if !data.is_empty() {
            let rc = (rt.cuda_memcpy)(
                ptr,
                data.as_ptr() as *const c_void,
                data.len() * std::mem::size_of::<f64>(),
                CUDA_MEMCPY_HOST_TO_DEVICE,
            );
            if rc != CUDA_SUCCESS {
                let _ = (rt.cuda_free)(ptr);
                return Err(SiError::runtime(format!("cudaMemcpy HtoD rc={rc}")));
            }
        }
        Ok((ptr, rt.base_info.device_id))
    }
}

/// Copy `len` `f64` elements from CUDA device pointer back to host `Vec<f64>`.
///
/// # Safety
/// `dev_ptr` must point to at least `len * 8` valid bytes on `device_id`.
pub unsafe fn gpu_copy_d2h(
    dev_ptr: *const c_void,
    len: usize,
    device_id: i32,
) -> Result<Vec<f64>, SiError> {
    let rt = runtime().ok_or_else(|| SiError::runtime("no CUDA GPU available"))?;
    let mut out = vec![0.0_f64; len];
    if len == 0 {
        return Ok(out);
    }
    let rc = (rt.cuda_set_device)(device_id);
    if rc != CUDA_SUCCESS {
        return Err(SiError::runtime(format!("cudaSetDevice failed rc={rc}")));
    }
    let rc = (rt.cuda_memcpy)(
        out.as_mut_ptr() as *mut c_void,
        dev_ptr,
        len * std::mem::size_of::<f64>(),
        CUDA_MEMCPY_DEVICE_TO_HOST,
    );
    if rc != CUDA_SUCCESS {
        return Err(SiError::runtime(format!("cudaMemcpy DtoH rc={rc}")));
    }
    Ok(out)
}

/// Free a CUDA device pointer allocated via [`gpu_alloc_copy_h2d`].
///
/// # Safety
/// `dev_ptr` must be a valid device allocation from `cudaMalloc` (or null).
pub unsafe fn gpu_free_raw(dev_ptr: *mut c_void) {
    if dev_ptr.is_null() {
        return;
    }
    if let Some(rt) = runtime() {
        let _ = (rt.cuda_free)(dev_ptr);
    }
}
