//! High-performance computing (HPC) concurrency, OpenMP + Rayon thread pool
//! coordination, dynamic MPI communicator collectives (`OpenMPI` / `MPICH` /
//! in-process multi-rank), and strong/weak scaling solvers for chirped
//! spectral instantons.
//!
//! This module provides:
//! - Deterministic 1D block decomposition ([`block_range`], [`block_owner`],
//!   [`block_counts_displs`]) matching `readcon_core::distrib`.
//! - OpenMP + Rayon thread coordination ([`HpcThreadPool`], [`omp_max_threads`],
//!   [`set_omp_num_threads`], [`active_thread_policy`]) so hybrid MPI + OpenMP +
//!   Rayon runs do not oversubscribe cores while single-thread runs preserve
//!   `THREAD_POLICY == "serial"`.
//! - Dynamic MPI communicator ([`MpiComm`]) that binds `libmpi.so` at runtime
//!   (supporting both OpenMPI global symbol handles and MPICH integer handles)
//!   when launched under `mpirun` / `srun`, and also supports deterministic
//!   in-process multi-rank execution ([`MpiComm::run_in_process_ranks`]) for
//!   standalone multi-rank verification and unit tests.
//! - Strong-scaling parallel chirped Hill solver ([`chirped_cosine_hill_hpc`])
//!   that distributes Lobatto node surface/GP evaluations, $(N D) \times (N D)$
//!   stiffness and physical-metric whitening contractions, symmetric eigensolves,
//!   discrete/continuum Fredholm traces, and WKB pseudodifferential symbol tails
//!   across MPI ranks and OpenMP/Rayon threads while preserving canonical
//!   floating-point summation order (bit-identical to [`crate::chirped_hill::chirped_cosine_hill`]).
//! - Weak-scaling parallel temperature-ladder solver
//!   ([`chirped_temperature_ladder_hpc`]) that distributes a proportional number
//!   of inverse-temperature rungs $\beta_r$ across MPI ranks and threads,
//!   combining Goswami chirped Hill determinants with
//!   [`ChirpedPhaseSpaceKernel`] Bayesian action quadrature.

use std::ffi::{c_char, c_int, c_void};
use std::ops::Range;
use std::sync::{Arc, Barrier, Mutex, OnceLock};
use std::time::Instant;

use libloading::Library;
use ndarray::{Array1, Array2, ArrayView2};
use rayon::prelude::*;

use crate::chirped_hill::{
    chirped_euler_lagrange_residual, free_green, node_symbol, symmetric_eigh, ChirpSchedule,
    ChirpedActionResidual, ChirpedHillConfig, ChirpedHillResult, HillSector, SaddleError,
};
use crate::chirped_kernel::{ChirpedActionQuadrature, ChirpedPhaseSpaceKernel};
use crate::error::SiError;
use crate::pes::Pes;

/// Deterministic contiguous block `[start..end)` assigned to `rank` out of
/// `n_ranks` for `n_items` total items, matching `readcon_core::distrib::block_range`.
#[inline]
pub fn block_range(n_items: usize, n_ranks: usize, rank: usize) -> Range<usize> {
    assert!(n_ranks > 0, "n_ranks must be > 0");
    assert!(rank < n_ranks, "rank must be < n_ranks");
    let base = n_items / n_ranks;
    let rem = n_items % n_ranks;
    let start = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    start..(start + len)
}

/// Node range of one thread with its energies, gradients and Hessians.
type NodeEvaluations = (std::ops::Range<usize>, Vec<f64>, Vec<f64>, Vec<f64>);

/// Rank that owns global item `index` under [`block_range`], matching
/// `readcon_core::distrib::block_owner`.
#[inline]
pub fn block_owner(n_items: usize, n_ranks: usize, index: usize) -> usize {
    assert!(n_ranks > 0, "n_ranks must be > 0");
    assert!(index < n_items, "index must be < n_items");
    let base = n_items / n_ranks;
    let rem = n_items % n_ranks;
    let split = (base + 1) * rem;
    if index < split {
        index / (base + 1)
    } else if base > 0 {
        rem + (index - split) / base
    } else {
        0
    }
}

/// Element counts and displacements for `Allgatherv` when each rank contributes
/// `block_range(n_items, n_ranks, r).len() * stride` elements.
pub fn block_counts_displs(
    n_items: usize,
    n_ranks: usize,
    stride: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut counts = Vec::with_capacity(n_ranks);
    let mut displs = Vec::with_capacity(n_ranks);
    let mut offset = 0;
    for r in 0..n_ranks {
        let len = block_range(n_items, n_ranks, r).len() * stride;
        counts.push(len);
        displs.push(offset);
        offset += len;
    }
    (counts, displs)
}

struct OmpApi {
    _lib: Option<Library>,
    get_max_threads: Option<unsafe extern "C" fn() -> c_int>,
    set_num_threads: Option<unsafe extern "C" fn(c_int)>,
}

fn omp_api() -> &'static OmpApi {
    static OMP: OnceLock<OmpApi> = OnceLock::new();
    OMP.get_or_init(|| {
        for candidate in ["libgomp.so.1", "libomp.so", "libiomp5.so"] {
            if let Ok(lib) = unsafe { Library::new(candidate) } {
                let get_max = unsafe {
                    lib.get::<unsafe extern "C" fn() -> c_int>(b"omp_get_max_threads\0")
                        .ok()
                        .map(|s| *s)
                };
                let set_num = unsafe {
                    lib.get::<unsafe extern "C" fn(c_int)>(b"omp_set_num_threads\0")
                        .ok()
                        .map(|s| *s)
                };
                if get_max.is_some() || set_num.is_some() {
                    return OmpApi {
                        _lib: Some(lib),
                        get_max_threads: get_max,
                        set_num_threads: set_num,
                    };
                }
            }
        }
        OmpApi {
            _lib: None,
            get_max_threads: None,
            set_num_threads: None,
        }
    })
}

/// Query the active OpenMP maximum thread count (from `omp_get_max_threads`
/// if loaded, or `OMP_NUM_THREADS`, defaulting to `1`).
pub fn omp_max_threads() -> usize {
    if let Some(f) = omp_api().get_max_threads {
        let n = unsafe { f() };
        if n > 0 {
            return n as usize;
        }
    }
    std::env::var("OMP_NUM_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1)
}

/// Set the OpenMP team size (`omp_set_num_threads`) when an OpenMP runtime is loaded.
pub fn set_omp_num_threads(n_threads: usize) {
    let clamped = n_threads.max(1).min(i32::MAX as usize) as c_int;
    if let Some(f) = omp_api().set_num_threads {
        unsafe { f(clamped) };
    }
}

/// Canonical provenance string describing the active MPI rank and OpenMP/Rayon
/// thread configuration. Returns `"serial"` when `n_ranks == 1 && n_threads == 1`
/// so default 1-thread CLI workflows remain compatible with `THREAD_POLICY`.
pub fn active_thread_policy(n_ranks: usize, n_threads: usize) -> String {
    if n_ranks <= 1 && n_threads <= 1 {
        crate::THREAD_POLICY.to_string()
    } else if n_ranks > 1 && n_threads > 1 {
        format!("mpi+openmp+rayon(ranks={n_ranks},threads={n_threads})")
    } else if n_ranks > 1 {
        format!("mpi(ranks={n_ranks})")
    } else {
        format!("openmp+rayon(threads={n_threads})")
    }
}

/// Holds the OpenBLAS thread count at a chosen value and restores the earlier
/// one on drop. A process whose BLAS is not OpenBLAS has neither symbol and
/// the guard does nothing.
///
/// The count belongs to the process, not to the calling thread. OpenBLAS
/// reads it while a threaded routine is running, so a scope must not be
/// entered or left while another thread is inside BLAS or LAPACK: that
/// thread's result is then wrong, not merely slower.
pub struct BlasThreadScope {
    restore: Option<(unsafe extern "C" fn(c_int), c_int)>,
}

impl BlasThreadScope {
    pub fn new(n_threads: usize) -> Self {
        type Setter = unsafe extern "C" fn(c_int);
        type Getter = unsafe extern "C" fn() -> c_int;
        // SAFETY: both names are looked up in the images already loaded, and
        // OpenBLAS declares them with exactly these C signatures.
        let (set, get) = unsafe {
            let set = libc::dlsym(libc::RTLD_DEFAULT, c"openblas_set_num_threads".as_ptr());
            let get = libc::dlsym(libc::RTLD_DEFAULT, c"openblas_get_num_threads".as_ptr());
            if set.is_null() || get.is_null() {
                return Self { restore: None };
            }
            (
                std::mem::transmute::<*mut libc::c_void, Setter>(set),
                std::mem::transmute::<*mut libc::c_void, Getter>(get),
            )
        };
        let wanted = n_threads.max(1).min(i32::MAX as usize) as c_int;
        // SAFETY: plain calls into the loaded OpenBLAS.
        let before = unsafe { get() };
        if before == wanted {
            return Self { restore: None };
        }
        unsafe { set(wanted) };
        Self {
            restore: Some((set, before)),
        }
    }
}

impl Drop for BlasThreadScope {
    fn drop(&mut self) {
        if let Some((set, before)) = self.restore {
            // SAFETY: the setter came from the loaded OpenBLAS in `new`.
            unsafe { set(before) };
        }
    }
}

/// Coordinated OpenMP + Rayon thread pool for a single MPI rank or process.
pub struct HpcThreadPool {
    n_threads: usize,
    pool: Option<rayon::ThreadPool>,
}

impl HpcThreadPool {
    /// Build a thread pool with `n_threads` worker threads and synchronize the
    /// process OpenMP runtime (`omp_set_num_threads`) to the same count.
    pub fn new(n_threads: usize) -> Result<Self, SiError> {
        let n_threads = n_threads.max(1);
        set_omp_num_threads(n_threads);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|e| SiError::runtime(format!("rayon ThreadPoolBuilder: {e}")))?;
        Ok(Self {
            n_threads,
            pool: Some(pool),
        })
    }

    /// Lightweight inline execution handle that runs closures on the calling
    /// thread without spawning an OS thread pool or mutating `omp_set_num_threads`.
    #[must_use]
    pub fn inline_single() -> Self {
        Self {
            n_threads: 1,
            pool: None,
        }
    }

    /// Build a thread pool from `RAYON_NUM_THREADS` / `OMP_NUM_THREADS`, or `1`
    /// when neither is set.
    pub fn from_env() -> Result<Self, SiError> {
        let n = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .or_else(|| {
                std::env::var("OMP_NUM_THREADS")
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
            })
            .unwrap_or(1);
        Self::new(n)
    }

    pub fn num_threads(&self) -> usize {
        self.n_threads
    }

    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        match &self.pool {
            Some(pool) => pool.install(op),
            None => op(),
        }
    }
}

/// Shared state for deterministic in-process multi-rank MPI execution.
struct InProcessWorld {
    barrier: Barrier,
    slots: Mutex<Vec<Vec<f64>>>,
}

enum MpiBackend {
    Serial,
    InProcess {
        rank: usize,
        size: usize,
        world: Arc<InProcessWorld>,
    },
    OpenMpi {
        rank: usize,
        size: usize,
        comm_world: *mut c_void,
        datatype_f64: *mut c_void,
        op_sum: *mut c_void,
        allreduce: unsafe extern "C" fn(
            *const c_void,
            *mut c_void,
            c_int,
            *mut c_void,
            *mut c_void,
            *mut c_void,
        ) -> c_int,
        barrier: unsafe extern "C" fn(*mut c_void) -> c_int,
    },
    Mpich {
        rank: usize,
        size: usize,
        allreduce:
            unsafe extern "C" fn(*const c_void, *mut c_void, c_int, c_int, c_int, c_int) -> c_int,
        barrier: unsafe extern "C" fn(c_int) -> c_int,
    },
}

unsafe impl Send for MpiBackend {}
unsafe impl Sync for MpiBackend {}

/// MPI communicator handle supporting `MPI_COMM_WORLD` (via runtime `libmpi.so`
/// for OpenMPI and MPICH) as well as deterministic in-process multi-rank teams.
#[derive(Clone)]
pub struct MpiComm {
    backend: Arc<MpiBackend>,
}

struct NativeMpiRuntime {
    _lib: Library,
    backend: MpiBackend,
    finalize: Option<unsafe extern "C" fn() -> c_int>,
    initialized_by_us: bool,
}

unsafe impl Send for NativeMpiRuntime {}
unsafe impl Sync for NativeMpiRuntime {}

impl Drop for NativeMpiRuntime {
    fn drop(&mut self) {
        if self.initialized_by_us {
            if let Some(fin) = self.finalize {
                unsafe {
                    let _ = fin();
                }
            }
        }
    }
}

static NATIVE_MPI: OnceLock<Option<NativeMpiRuntime>> = OnceLock::new();

fn detect_mpi_env_launched() -> bool {
    for var in [
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "PMIX_RANK",
        "MPI_LOCALNRANKS",
    ] {
        if std::env::var_os(var).is_some() {
            return true;
        }
    }
    false
}

fn try_init_native_mpi() -> Option<&'static NativeMpiRuntime> {
    NATIVE_MPI
        .get_or_init(|| {
            let candidates = ["libmpi.so", "libmpi.so.40", "libmpi.so.12"];
            let mut loaded = None;
            for name in candidates {
                if let Ok(lib) = unsafe { Library::new(name) } {
                    loaded = Some(lib);
                    break;
                }
            }
            let lib = loaded?;
            unsafe {
                let mpi_initialized: unsafe extern "C" fn(*mut c_int) -> c_int =
                    *lib.get(b"MPI_Initialized\0").ok()?;
                let mpi_init: unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char) -> c_int =
                    *lib.get(b"MPI_Init\0").ok()?;
                let mpi_finalize: Option<unsafe extern "C" fn() -> c_int> =
                    lib.get(b"MPI_Finalize\0").ok().map(|s| *s);

                let mut flag: c_int = 0;
                if mpi_initialized(&mut flag) != 0 {
                    return None;
                }
                let mut initialized_by_us = false;
                if flag == 0 {
                    if !detect_mpi_env_launched() {
                        return None;
                    }
                    if mpi_init(std::ptr::null_mut(), std::ptr::null_mut()) != 0 {
                        return None;
                    }
                    initialized_by_us = true;
                }

                // Check OpenMPI global symbols first. In `libloading`, `Symbol<*mut c_void>`
                // dereferences by value (`*sym`) to the `void*` returned by `dlsym`, which is
                // the address of the global struct (`&ompi_mpi_comm_world`) in `libmpi.so`.
                if let (Ok(comm_sym), Ok(dt_sym), Ok(op_sym)) = (
                    lib.get::<*mut c_void>(b"ompi_mpi_comm_world\0"),
                    lib.get::<*mut c_void>(b"ompi_mpi_double\0"),
                    lib.get::<*mut c_void>(b"ompi_mpi_op_sum\0"),
                ) {
                    let comm_world: *mut c_void = *comm_sym;
                    let datatype_f64: *mut c_void = *dt_sym;
                    let op_sum: *mut c_void = *op_sym;
                    let comm_rank: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int =
                        *lib.get(b"MPI_Comm_rank\0").ok()?;
                    let comm_size: unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int =
                        *lib.get(b"MPI_Comm_size\0").ok()?;
                    let allreduce: unsafe extern "C" fn(
                        *const c_void,
                        *mut c_void,
                        c_int,
                        *mut c_void,
                        *mut c_void,
                        *mut c_void,
                    ) -> c_int = *lib.get(b"MPI_Allreduce\0").ok()?;
                    let barrier: unsafe extern "C" fn(*mut c_void) -> c_int =
                        *lib.get(b"MPI_Barrier\0").ok()?;
                    let (mut rank, mut size) = (0 as c_int, 1 as c_int);
                    if comm_rank(comm_world, &mut rank) == 0
                        && comm_size(comm_world, &mut size) == 0
                    {
                        return Some(NativeMpiRuntime {
                            _lib: lib,
                            backend: MpiBackend::OpenMpi {
                                rank: rank.max(0) as usize,
                                size: size.max(1) as usize,
                                comm_world,
                                datatype_f64,
                                op_sum,
                                allreduce,
                                barrier,
                            },
                            finalize: mpi_finalize,
                            initialized_by_us,
                        });
                    }
                }

                // Fallback to MPICH integer handle convention
                const MPICH_COMM_WORLD: c_int = 0x4400_0000;
                let comm_rank: unsafe extern "C" fn(c_int, *mut c_int) -> c_int =
                    *lib.get(b"MPI_Comm_rank\0").ok()?;
                let comm_size: unsafe extern "C" fn(c_int, *mut c_int) -> c_int =
                    *lib.get(b"MPI_Comm_size\0").ok()?;
                let allreduce: unsafe extern "C" fn(
                    *const c_void,
                    *mut c_void,
                    c_int,
                    c_int,
                    c_int,
                    c_int,
                ) -> c_int = *lib.get(b"MPI_Allreduce\0").ok()?;
                let barrier: unsafe extern "C" fn(c_int) -> c_int =
                    *lib.get(b"MPI_Barrier\0").ok()?;
                let (mut rank, mut size) = (0 as c_int, 1 as c_int);
                if comm_rank(MPICH_COMM_WORLD, &mut rank) == 0
                    && comm_size(MPICH_COMM_WORLD, &mut size) == 0
                {
                    return Some(NativeMpiRuntime {
                        _lib: lib,
                        backend: MpiBackend::Mpich {
                            rank: rank.max(0) as usize,
                            size: size.max(1) as usize,
                            allreduce,
                            barrier,
                        },
                        finalize: mpi_finalize,
                        initialized_by_us,
                    });
                }
                None
            }
        })
        .as_ref()
}

impl MpiComm {
    /// Return a 1-rank serial communicator.
    pub fn serial() -> Self {
        Self {
            backend: Arc::new(MpiBackend::Serial),
        }
    }

    /// Connect to `MPI_COMM_WORLD` if launched under `mpirun` / `srun` (or if
    /// `MPI_Init` was already called by the host), falling back to a 1-rank
    /// communicator otherwise.
    pub fn world() -> Self {
        if let Some(rt) = try_init_native_mpi() {
            let backend = match &rt.backend {
                MpiBackend::OpenMpi {
                    rank,
                    size,
                    comm_world,
                    datatype_f64,
                    op_sum,
                    allreduce,
                    barrier,
                } => MpiBackend::OpenMpi {
                    rank: *rank,
                    size: *size,
                    comm_world: *comm_world,
                    datatype_f64: *datatype_f64,
                    op_sum: *op_sum,
                    allreduce: *allreduce,
                    barrier: *barrier,
                },
                MpiBackend::Mpich {
                    rank,
                    size,
                    allreduce,
                    barrier,
                } => MpiBackend::Mpich {
                    rank: *rank,
                    size: *size,
                    allreduce: *allreduce,
                    barrier: *barrier,
                },
                MpiBackend::Serial => MpiBackend::Serial,
                MpiBackend::InProcess { rank, size, world } => MpiBackend::InProcess {
                    rank: *rank,
                    size: *size,
                    world: Arc::clone(world),
                },
            };
            return Self {
                backend: Arc::new(backend),
            };
        }
        Self::serial()
    }

    /// Spawn `n_ranks` deterministic in-process MPI ranks that execute `f(comm)`
    /// concurrently and synchronize via shared-memory `Allreduce` and `Barrier`
    /// collectives.
    pub fn run_in_process_ranks<F, R>(n_ranks: usize, f: F) -> Result<Vec<R>, SiError>
    where
        F: Fn(MpiComm) -> Result<R, SiError> + Send + Sync,
        R: Send,
    {
        if n_ranks == 0 {
            return Err(SiError::value("run_in_process_ranks: n_ranks must be >= 1"));
        }
        if n_ranks == 1 {
            return Ok(vec![f(Self::serial())?]);
        }
        let world = Arc::new(InProcessWorld {
            barrier: Barrier::new(n_ranks),
            slots: Mutex::new(vec![Vec::new(); n_ranks]),
        });
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_ranks);
            for rank in 0..n_ranks {
                let comm = MpiComm {
                    backend: Arc::new(MpiBackend::InProcess {
                        rank,
                        size: n_ranks,
                        world: Arc::clone(&world),
                    }),
                };
                let f_ref = &f;
                handles.push(s.spawn(move || f_ref(comm)));
            }
            let mut out = Vec::with_capacity(n_ranks);
            for h in handles {
                let res = h
                    .join()
                    .map_err(|_| SiError::runtime("in-process MPI rank thread panicked"))??;
                out.push(res);
            }
            Ok(out)
        })
    }

    #[inline]
    pub fn rank(&self) -> usize {
        match &*self.backend {
            MpiBackend::Serial => 0,
            MpiBackend::InProcess { rank, .. }
            | MpiBackend::OpenMpi { rank, .. }
            | MpiBackend::Mpich { rank, .. } => *rank,
        }
    }

    #[inline]
    pub fn size(&self) -> usize {
        match &*self.backend {
            MpiBackend::Serial => 1,
            MpiBackend::InProcess { size, .. }
            | MpiBackend::OpenMpi { size, .. }
            | MpiBackend::Mpich { size, .. } => *size,
        }
    }

    pub fn backend_kind(&self) -> &'static str {
        match &*self.backend {
            MpiBackend::Serial => "serial",
            MpiBackend::InProcess { .. } => "mpi-in-process",
            MpiBackend::OpenMpi { .. } => "openmpi",
            MpiBackend::Mpich { .. } => "mpich",
        }
    }

    /// Finalize the native MPI runtime if it was initialized by this process.
    pub fn finalize(&self) {
        static FINALIZED: OnceLock<()> = OnceLock::new();
        if let Some(rt) = NATIVE_MPI.get().and_then(|o| o.as_ref()) {
            if rt.initialized_by_us {
                FINALIZED.get_or_init(|| {
                    if let Some(fin) = rt.finalize {
                        unsafe {
                            let _ = fin();
                        }
                    }
                });
            }
        }
    }

    /// Synchronize all ranks in the communicator.
    pub fn barrier(&self) -> Result<(), SiError> {
        match &*self.backend {
            MpiBackend::Serial => Ok(()),
            MpiBackend::InProcess { world, .. } => {
                world.barrier.wait();
                Ok(())
            }
            MpiBackend::OpenMpi {
                comm_world,
                barrier,
                ..
            } => {
                let rc = unsafe { barrier(*comm_world) };
                if rc != 0 {
                    return Err(SiError::runtime(format!("MPI_Barrier failed with rc={rc}")));
                }
                Ok(())
            }
            MpiBackend::Mpich { barrier, .. } => {
                const MPICH_COMM_WORLD: c_int = 0x4400_0000;
                let rc = unsafe { barrier(MPICH_COMM_WORLD) };
                if rc != 0 {
                    return Err(SiError::runtime(format!("MPI_Barrier failed with rc={rc}")));
                }
                Ok(())
            }
        }
    }

    /// In-place deterministic sum reduction `MPI_Allreduce(..., MPI_DOUBLE, MPI_SUM, ...)`
    /// across all ranks in the communicator.
    pub fn allreduce_sum_f64_in_place(&self, buf: &mut [f64]) -> Result<(), SiError> {
        if buf.is_empty() {
            return Ok(());
        }
        match &*self.backend {
            MpiBackend::Serial => Ok(()),
            MpiBackend::InProcess { rank, size, world } => {
                {
                    let mut slots = world
                        .slots
                        .lock()
                        .map_err(|_| SiError::runtime("poisoned InProcessWorld mutex"))?;
                    slots[*rank] = buf.to_vec();
                }
                world.barrier.wait();
                {
                    let slots = world
                        .slots
                        .lock()
                        .map_err(|_| SiError::runtime("poisoned InProcessWorld mutex"))?;
                    for v in buf.iter_mut() {
                        *v = 0.0;
                    }
                    // Sum in canonical rank order 0..size for bit-exact reproducibility
                    for r in 0..*size {
                        for (dst, &src) in buf.iter_mut().zip(&slots[r]) {
                            *dst += src;
                        }
                    }
                }
                world.barrier.wait();
                Ok(())
            }
            MpiBackend::OpenMpi {
                comm_world,
                datatype_f64,
                op_sum,
                allreduce,
                ..
            } => {
                let send = buf.to_vec();
                let count = buf.len() as c_int;
                let rc = unsafe {
                    allreduce(
                        send.as_ptr() as *const c_void,
                        buf.as_mut_ptr() as *mut c_void,
                        count,
                        *datatype_f64,
                        *op_sum,
                        *comm_world,
                    )
                };
                if rc != 0 {
                    return Err(SiError::runtime(format!(
                        "OpenMPI MPI_Allreduce failed with rc={rc}"
                    )));
                }
                Ok(())
            }
            MpiBackend::Mpich { allreduce, .. } => {
                const MPICH_COMM_WORLD: c_int = 0x4400_0000;
                const MPICH_DOUBLE: c_int = 0x4c00_080b;
                const MPICH_SUM: c_int = 0x5800_0003;
                let send = buf.to_vec();
                let count = buf.len() as c_int;
                let rc = unsafe {
                    allreduce(
                        send.as_ptr() as *const c_void,
                        buf.as_mut_ptr() as *mut c_void,
                        count,
                        MPICH_DOUBLE,
                        MPICH_SUM,
                        MPICH_COMM_WORLD,
                    )
                };
                if rc != 0 {
                    return Err(SiError::runtime(format!(
                        "MPICH MPI_Allreduce failed with rc={rc}"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Synchronize a rank-local `Result` across all MPI ranks before entering
/// subsequent collectives so a single failing rank never deadlocks its peers.
fn allreduce_check_error(
    comm: &MpiComm,
    local_err: Option<SiError>,
    context: &str,
) -> Result<(), SiError> {
    let mut err_count = [if local_err.is_some() { 1.0 } else { 0.0 }];
    comm.allreduce_sum_f64_in_place(&mut err_count)?;
    if err_count[0] > 0.0 {
        return Err(local_err.unwrap_or_else(|| {
            SiError::runtime(format!("{context}: failed on another MPI rank"))
        }));
    }
    Ok(())
}

/// Dense linear-algebra execution backend for [`chirped_cosine_hill_hpc_with_backend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComputeBackend {
    /// Bit-exact canonical parallel Householder tridiagonalization (`tred1` + `tql1`).
    #[default]
    CpuCanonical,
    /// Blocked BLAS-3 LAPACK divide-and-conquer (`dsyevd`, eigenvalues only).
    CpuLapack,
    /// Bunch-Kaufman `LDLᵀ` (`dsytrf`): `ln|det|` and the inertia from one
    /// factorization, with no spectrum. A run that deflates zero modes needs
    /// the spectrum to pick them and uses `dsyevd` in its place.
    CpuLdlt,
    /// Runtime-loaded CUDA / cuSOLVER (`cusolverDnDsyevd`, requires a live GPU).
    Gpu,
    /// Use GPU cuSOLVER when available and matrix order >= `MIN_GPU_DENSE_ORDER`,
    /// otherwise fall back to LAPACK `dsyevd`.
    Auto,
}

impl ComputeBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuCanonical => "cpu-canonical",
            Self::CpuLapack => "cpu-lapack",
            Self::CpuLdlt => "cpu-ldlt",
            Self::Gpu => "gpu-cusolver",
            Self::Auto => "auto",
        }
    }

    pub fn parse(s: &str) -> Result<Self, SiError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" | "cpu-canonical" | "canonical" => Ok(Self::CpuCanonical),
            "lapack" | "cpu-lapack" => Ok(Self::CpuLapack),
            "ldlt" | "cpu-ldlt" => Ok(Self::CpuLdlt),
            "gpu" | "cuda" | "cusolver" | "gpu-cusolver" => Ok(Self::Gpu),
            "auto" => Ok(Self::Auto),
            other => Err(SiError::value(format!(
                "unknown compute backend '{other}' (expected cpu-canonical|cpu-lapack|cpu-ldlt|gpu|auto)"
            ))),
        }
    }
}

/// Ascending eigenvalues of a symmetric matrix via blocked LAPACK `dsyevd`
/// (`jobz = 'N'`, `uplo = 'L'`).
pub fn lapack_symmetric_eigenvalues_only(matrix: ArrayView2<f64>) -> Result<Array1<f64>, SiError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SiError::value(
            "lapack_symmetric_eigenvalues_only requires a non-empty square matrix",
        ));
    }
    let mut a = match matrix.as_slice() {
        Some(s) => s.to_vec(),
        None => matrix.to_owned().into_raw_vec_and_offset().0,
    };
    dsyevd(b'N', n, &mut a)
}

/// Ascending eigenvalues of a symmetric matrix via `dsyevd`, and its eigenvectors in the rows.
pub(crate) fn lapack_symmetric_eigen(
    matrix: Array2<f64>,
) -> Result<(Array1<f64>, Array2<f64>), SiError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n || matrix.iter().any(|entry| !entry.is_finite()) {
        return Err(SiError::value(
            "lapack_symmetric_eigen requires a finite non-empty square matrix",
        ));
    }
    let (mut a, _) = matrix.into_raw_vec_and_offset();
    let values = dsyevd(b'V', n, &mut a)?;
    let vectors = Array2::from_shape_vec((n, n), a)
        .map_err(|err| SiError::runtime(format!("lapack::dsyevd: {err}")))?;
    Ok((values, vectors))
}

/// `dsyevd` on the lower triangle of `a`, which has the eigenvectors afterwards if `jobz` is `V`.
fn dsyevd(jobz: u8, n: usize, a: &mut [f64]) -> Result<Array1<f64>, SiError> {
    let n_i32 = i32::try_from(n).map_err(|_| SiError::value("matrix dimension exceeds i32"))?;
    let mut w = vec![0.0_f64; n];
    let mut work_query = [0.0_f64; 1];
    let mut iwork_query = [0_i32; 1];
    let mut info = 0_i32;
    unsafe {
        lapack::dsyevd(
            jobz,
            b'L',
            n_i32,
            a,
            n_i32,
            &mut w,
            &mut work_query,
            -1,
            &mut iwork_query,
            -1,
            &mut info,
        );
    }
    if info != 0 || !work_query[0].is_finite() || work_query[0] < 1.0 || iwork_query[0] < 1 {
        return Err(SiError::runtime(format!(
            "lapack::dsyevd workspace query failed (info={info})"
        )));
    }
    let lwork = work_query[0] as i32;
    let liwork = iwork_query[0];
    let mut work = vec![0.0_f64; lwork as usize];
    let mut iwork = vec![0_i32; liwork as usize];
    info = 0;
    unsafe {
        lapack::dsyevd(
            jobz, b'L', n_i32, a, n_i32, &mut w, &mut work, lwork, &mut iwork, liwork, &mut info,
        );
    }
    if info != 0 {
        return Err(SiError::runtime(format!(
            "lapack::dsyevd failed with info={info}"
        )));
    }
    Ok(Array1::from_vec(w))
}

/// Timing and parallel scaling telemetry for [`chirped_cosine_hill_hpc`].
#[derive(Debug, Clone)]
pub struct ChirpedHpcResult {
    pub hill: ChirpedHillResult,
    pub action_residual: ChirpedActionResidual,
    pub jacobian_aspect_ratio: f64,
    pub mpi_ranks: usize,
    pub mpi_rank: usize,
    pub omp_rayon_threads: usize,
    pub thread_policy: String,
    pub backend_used: String,
    pub gpu_peak_scratch_bytes: u64,
    pub surface_eval_seconds: f64,
    pub gram_whitened_assembly_seconds: f64,
    pub eigensolve_and_tail_seconds: f64,
    pub total_wall_seconds: f64,
}

fn map_saddle_err(e: SaddleError) -> SiError {
    SiError::runtime(format!("chirped_hill: {e}"))
}

/// Strong-scaling MPI + OpenMP/Rayon solver for the chirped cosine/sine Hill
/// fluctuation determinant and reparameterized Euclidean action.
///
/// Work distribution:
/// 1. **Lobatto Quadrature Partition (`0..2N+1`)**: Rank `r` evaluates `pes`
///    on its owned Lobatto node range `block_range(2N + 1, size, r)`, and all
///    ranks assemble the full trajectory $(E, \nabla V, W)$ via
///    `allreduce_sum_f64_in_place`.
/// 2. **Parallel Stiffness & Physical-Metric Whitening Assembly (`(N D) x (N D)`)**:
///    Row blocks $k \in 0..N$ of $A$, $A_0$, and $\tilde H = (G_{1D}^{-1/2} \otimes I_D) A (G_{1D}^{-1/2} \otimes I_D)$
///    are contracted in parallel across the rank's OpenMP/Rayon [`HpcThreadPool`]
///    while summing $m = 0..2N+1$ in canonical index order.
/// 3. **Concurrent Symmetric Eigensolves & Distributed WKB Symbol Tail**:
///    The three $(N D) \times (N D)$ symmetric eigensolves ($\tilde H$, $A$, $A_0$)
///    execute concurrently via `rayon::join`, while the high-frequency WKB
///    pseudodifferential symbol tail ($k \in [N, N + N_{\mathrm{WKB}})$ across
///    $2N + 1$ Lobatto nodes) is partitioned across MPI ranks (`block_range(2N + 1, size, r)`)
///    and parallelized across each rank's OpenMP/Rayon threads, then summed in
///    canonical node order $m = 0..2N+1$ for bit-exact determinism matching
///    [`crate::chirped_hill::chirped_cosine_hill`].
pub fn chirped_cosine_hill_hpc<P: Pes + Clone + Send + Sync>(
    config: &ChirpedHillConfig,
    c_modes: &[f64],
    masses: &[f64],
    reference_hessian: ArrayView2<f64>,
    pes: &mut P,
    comm: &MpiComm,
    pool: &HpcThreadPool,
) -> Result<ChirpedHpcResult, SiError> {
    chirped_cosine_hill_hpc_with_backend(
        config,
        c_modes,
        masses,
        reference_hessian,
        pes,
        comm,
        pool,
        ComputeBackend::CpuCanonical,
    )
}

/// Strong-scaling MPI + OpenMP/Rayon + optional CUDA/cuSOLVER GPU solver for
/// the chirped cosine/sine Hill fluctuation determinant.
#[allow(clippy::too_many_arguments)]
pub fn chirped_cosine_hill_hpc_with_backend<P: Pes + Clone + Send + Sync>(
    config: &ChirpedHillConfig,
    c_modes: &[f64],
    masses: &[f64],
    reference_hessian: ArrayView2<f64>,
    pes: &mut P,
    comm: &MpiComm,
    pool: &HpcThreadPool,
    backend: ComputeBackend,
) -> Result<ChirpedHpcResult, SiError> {
    let total_start = Instant::now();
    config.schedule.validate().map_err(map_saddle_err)?;
    let n_modes = config.n_modes;
    if n_modes < 2 {
        return Err(SiError::value(
            "chirped_cosine_hill_hpc: requires at least 2 spectral modes",
        ));
    }
    let dof = masses.len();
    if dof == 0 || reference_hessian.nrows() != dof || reference_hessian.ncols() != dof {
        return Err(SiError::value(
            "chirped_cosine_hill_hpc: masses and reference_hessian dimension mismatch",
        ));
    }
    if masses.iter().any(|&m| !m.is_finite() || m <= 0.0) {
        return Err(SiError::value(
            "chirped_cosine_hill_hpc: masses must be finite and positive",
        ));
    }
    if c_modes.len() != n_modes * dof || c_modes.iter().any(|v| !v.is_finite()) {
        return Err(SiError::value(
            "chirped_cosine_hill_hpc: invalid c_modes length or non-finite entry",
        ));
    }

    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;

    let mut u_nodes = Vec::with_capacity(m_nodes);
    let mut weights = Vec::with_capacity(m_nodes);
    let mut jac_nodes = Vec::with_capacity(m_nodes);
    let mut tau_nodes = Vec::with_capacity(m_nodes);
    for m in 0..m_nodes {
        let u = m as f64 * h;
        let w = if m == 0 || m + 1 == m_nodes {
            0.5 * h
        } else {
            h
        };
        let jac = config.schedule.jacobian(u);
        let tau = config.schedule.tau(u);
        u_nodes.push(u);
        weights.push(w);
        jac_nodes.push(jac);
        tau_nodes.push(tau);
    }

    let mut phi = Array2::zeros((n_modes, m_nodes));
    let mut dphi = Array2::zeros((n_modes, m_nodes));
    for k in 0..n_modes {
        for m in 0..m_nodes {
            let u = u_nodes[m];
            match config.sector {
                HillSector::EvenNeumann => {
                    if k == 0 {
                        phi[(k, m)] = 1.0;
                        dphi[(k, m)] = 0.0;
                    } else {
                        let kf = k as f64;
                        phi[(k, m)] = sqrt2 * rgsafemath_core::cos_certified(kf * pi * u);
                        dphi[(k, m)] =
                            -sqrt2 * kf * pi * rgsafemath_core::sin_certified(kf * pi * u);
                    }
                }
                HillSector::OddDirichlet => {
                    let kf = (k + 1) as f64;
                    phi[(k, m)] = sqrt2 * rgsafemath_core::sin_certified(kf * pi * u);
                    dphi[(k, m)] = sqrt2 * kf * pi * rgsafemath_core::cos_certified(kf * pi * u);
                }
            }
        }
    }

    // Reconstruct path Q(u_m) on the 2N + 1 Lobatto nodes
    let mut q_nodes = vec![0.0; m_nodes * dof];
    for m in 0..m_nodes {
        for n in 0..n_modes {
            let p = phi[(n, m)];
            for alpha in 0..dof {
                q_nodes[m * dof + alpha] += c_modes[n * dof + alpha] * p;
            }
        }
    }

    // Step 1: Distributed Lobatto node surface evaluation across MPI ranks + OpenMP/Rayon threads
    let surf_start = Instant::now();
    let m_range = block_range(m_nodes, comm.size(), comm.rank());
    let mut energies = vec![0.0; m_nodes];
    let mut gradients = vec![0.0; m_nodes * dof];
    let mut hessians_flat = vec![0.0; m_nodes * dof * dof];
    let mut surf_err: Option<SiError> = None;
    if !m_range.is_empty() {
        let local_m = m_range.len();
        let n_thr = pool.num_threads().max(1).min(local_m);
        if n_thr == 1 {
            let q_slice = &q_nodes[m_range.start * dof..m_range.end * dof];
            let local_res = pes.try_evaluate(q_slice, local_m, dof, 2).and_then(|eval| {
                let g_slice = eval.gradient.ok_or_else(|| {
                    SiError::runtime("chirped_cosine_hill_hpc: surface returned no gradient")
                })?;
                let h_slice = eval.hessian.ok_or_else(|| {
                    SiError::runtime("chirped_cosine_hill_hpc: surface returned no Hessian")
                })?;
                Ok((eval.energy, g_slice, h_slice))
            });
            match local_res {
                Ok((e_slice, g_slice, h_slice)) => {
                    for (dst, &v) in energies[m_range.clone()].iter_mut().zip(e_slice.iter()) {
                        *dst = if v == 0.0 { 0.0 } else { v };
                    }
                    for (dst, &v) in gradients[m_range.start * dof..m_range.end * dof]
                        .iter_mut()
                        .zip(g_slice.iter())
                    {
                        *dst = if v == 0.0 { 0.0 } else { v };
                    }
                    for (dst, &v) in hessians_flat
                        [m_range.start * dof * dof..m_range.end * dof * dof]
                        .iter_mut()
                        .zip(h_slice.iter())
                    {
                        *dst = if v == 0.0 { 0.0 } else { v };
                    }
                }
                Err(err) => surf_err = Some(err),
            }
        } else {
            let pes_ref: &P = &*pes;
            let sub_evals: Result<Vec<NodeEvaluations>, SiError> = pool.install(|| {
                (0..n_thr)
                    .into_par_iter()
                    .map(|t| {
                        let sub = block_range(local_m, n_thr, t);
                        if sub.is_empty() {
                            return Ok((0..0, Vec::new(), Vec::new(), Vec::new()));
                        }
                        let glob = (m_range.start + sub.start)..(m_range.start + sub.end);
                        let q_slice = &q_nodes[glob.start * dof..glob.end * dof];
                        let mut p_thr = pes_ref.clone();
                        let eval = p_thr.try_evaluate(q_slice, glob.len(), dof, 2)?;
                        let g_slice = eval.gradient.ok_or_else(|| {
                            SiError::runtime(
                                "chirped_cosine_hill_hpc: surface returned no gradient",
                            )
                        })?;
                        let h_slice = eval.hessian.ok_or_else(|| {
                            SiError::runtime("chirped_cosine_hill_hpc: surface returned no Hessian")
                        })?;
                        Ok((glob, eval.energy, g_slice, h_slice))
                    })
                    .collect()
            });
            match sub_evals {
                Ok(chunks) => {
                    for (glob, e_sub, g_sub, h_sub) in chunks {
                        if glob.is_empty() {
                            continue;
                        }
                        for (dst, &v) in energies[glob.clone()].iter_mut().zip(e_sub.iter()) {
                            *dst = if v == 0.0 { 0.0 } else { v };
                        }
                        for (dst, &v) in gradients[glob.start * dof..glob.end * dof]
                            .iter_mut()
                            .zip(g_sub.iter())
                        {
                            *dst = if v == 0.0 { 0.0 } else { v };
                        }
                        for (dst, &v) in hessians_flat[glob.start * dof * dof..glob.end * dof * dof]
                            .iter_mut()
                            .zip(h_sub.iter())
                        {
                            *dst = if v == 0.0 { 0.0 } else { v };
                        }
                    }
                }
                Err(err) => surf_err = Some(err),
            }
        }
    }
    allreduce_check_error(
        comm,
        surf_err,
        "chirped_cosine_hill_hpc: surface evaluation",
    )?;
    comm.allreduce_sum_f64_in_place(&mut energies)?;
    comm.allreduce_sum_f64_in_place(&mut gradients)?;
    comm.allreduce_sum_f64_in_place(&mut hessians_flat)?;
    let surface_eval_seconds = surf_start.elapsed().as_secs_f64();

    // Mass-weight path, gradients, and Hessians
    let sqrt_m: Vec<f64> = masses.iter().map(|m| m.sqrt()).collect();
    let inv_sqrt_m: Vec<f64> = sqrt_m.iter().map(|&sm| 1.0 / sm).collect();
    let mut weighted_path = Array2::zeros((m_nodes, dof));
    let mut weighted_gradients = Array2::zeros((m_nodes, dof));
    let mut hessians: Vec<Array2<f64>> = Vec::with_capacity(m_nodes);
    for m in 0..m_nodes {
        for alpha in 0..dof {
            weighted_path[(m, alpha)] = q_nodes[m * dof + alpha] * sqrt_m[alpha];
            weighted_gradients[(m, alpha)] = gradients[m * dof + alpha] * inv_sqrt_m[alpha];
        }
        let mut h_mat = Array2::zeros((dof, dof));
        let base = m * dof * dof;
        for r in 0..dof {
            for c in 0..dof {
                let sym =
                    0.5 * (hessians_flat[base + r * dof + c] + hessians_flat[base + c * dof + r]);
                h_mat[(r, c)] = sym * inv_sqrt_m[r] * inv_sqrt_m[c];
            }
        }
        hessians.push(h_mat);
    }
    let energies_arr = Array1::from_vec(energies);
    let action_residual = chirped_euler_lagrange_residual(
        config.schedule,
        weighted_path.view(),
        energies_arr.view(),
        weighted_gradients.view(),
    )
    .map_err(map_saddle_err)?;
    let jacobian_aspect_ratio = config.schedule.jacobian_aspect_ratio(512);

    // Step 2: Parallel stiffness A, A_0, and whitened H̃ assembly across OpenMP/Rayon threads
    let assem_start = Instant::now();
    let (ref_evals, ref_evecs) = symmetric_eigh(reference_hessian).map_err(map_saddle_err)?;
    for &ev in ref_evals.iter() {
        if !(ev.is_finite() && ev > 0.0) {
            return Err(SiError::value(
                "reference_hessian must be strictly positive definite",
            ));
        }
    }

    let mut k_1d = Array2::zeros((n_modes, n_modes));
    let mut g_1d = Array2::zeros((n_modes, n_modes));
    for k in 0..n_modes {
        for l in k..n_modes {
            let mut k_sum = 0.0;
            let mut g_sum = 0.0;
            for m in 0..m_nodes {
                k_sum += weights[m] * (dphi[(k, m)] * dphi[(l, m)]) / jac_nodes[m];
                g_sum += weights[m] * jac_nodes[m] * phi[(k, m)] * phi[(l, m)];
            }
            k_1d[(k, l)] = k_sum;
            k_1d[(l, k)] = k_sum;
            g_1d[(k, l)] = g_sum;
            g_1d[(l, k)] = g_sum;
        }
    }
    let (g_evals, g_evecs) = symmetric_eigh(g_1d.view()).map_err(map_saddle_err)?;
    let min_metric_eigenvalue = g_evals[0];
    if !(min_metric_eigenvalue.is_finite() && min_metric_eigenvalue > 0.0) {
        return Err(SiError::runtime(
            "physical-time metric G is not strictly positive definite",
        ));
    }
    let mut g_inv_sqrt = Array2::zeros((n_modes, n_modes));
    for r in 0..n_modes {
        for c in r..n_modes {
            let mut acc = 0.0;
            for j in 0..n_modes {
                acc += g_evecs[(r, j)] * g_evecs[(c, j)] / g_evals[j].sqrt();
            }
            g_inv_sqrt[(r, c)] = acc;
            g_inv_sqrt[(c, r)] = acc;
        }
    }

    // Kronecker–Mercer 1D spectral decomposition of the whitened reference kinetic operator:
    //   K̃_{1D} = G_{1D}^{−1/2} K_{1D} G_{1D}^{−1/2} = Q_{1D} diag(μ_0, ..., μ_{N−1}) Q_{1D}^T,
    //   Φ̃ = G_{1D}^{−1/2} Φ,   Φ̂ = Q_{1D}^T Φ̃.
    let k_1d_tmp = k_1d.dot(&g_inv_sqrt);
    let mut k_tilde_1d = g_inv_sqrt.dot(&k_1d_tmp);
    for r in 0..n_modes {
        for c in (r + 1)..n_modes {
            let mean = 0.5 * (k_tilde_1d[(r, c)] + k_tilde_1d[(c, r)]);
            k_tilde_1d[(r, c)] = mean;
            k_tilde_1d[(c, r)] = mean;
        }
    }
    let (mu_1d, q_1d) = symmetric_eigh(k_tilde_1d.view()).map_err(map_saddle_err)?;
    let phi_tilde = g_inv_sqrt.dot(&phi);
    let phi_hat = q_1d.t().dot(&phi_tilde);

    // Assemble the whitened Hill operator H̃ = (G_{1D}^{−1/2} ⊗ I_D) A (G_{1D}^{−1/2} ⊗ I_D)
    // directly in one pass across MPI ranks and Rayon threads using Φ̃ = G_{1D}^{−1/2} Φ.
    let total_dim = n_modes * dof;
    let k_range = block_range(n_modes, comm.size(), comm.rank());
    let mut h_flat = vec![0.0; total_dim * total_dim];
    // w_m a_m H_m in row-major order, the first product of every assembly term.
    let weighted_hessians: Vec<Vec<f64>> = (0..m_nodes)
        .map(|m| {
            let scale = weights[m] * jac_nodes[m];
            hessians[m].iter().map(|&h| scale * h).collect()
        })
        .collect();
    if !k_range.is_empty() {
        let row_blocks: Vec<(usize, Vec<f64>)> = pool.install(|| {
            (k_range.start..k_range.end)
                .into_par_iter()
                .map(|k| {
                    let mut h_rows = vec![0.0; dof * total_dim];
                    let mut vt_block = vec![0.0; dof * dof];
                    for l in k..n_modes {
                        let kt_val = k_tilde_1d[(k, l)];
                        // Node-outer accumulation over contiguous d × d blocks. Each
                        // entry keeps the factor order and the node order of the
                        // scalar sum, so the result is unchanged bit for bit.
                        vt_block.fill(0.0);
                        for m in 0..m_nodes {
                            let pk = phi_tilde[(k, m)];
                            let pl = phi_tilde[(l, m)];
                            for (acc, &wh) in vt_block.iter_mut().zip(&weighted_hessians[m]) {
                                *acc += wh * pk * pl;
                            }
                        }
                        for alpha in 0..dof {
                            for beta in 0..dof {
                                let kt_kinetic = if alpha == beta { kt_val } else { 0.0 };
                                let col = l * dof + beta;
                                let hv = kt_kinetic + vt_block[alpha * dof + beta];
                                h_rows[alpha * total_dim + col] = if hv == 0.0 { 0.0 } else { hv };
                            }
                        }
                    }
                    (k, h_rows)
                })
                .collect()
        });
        for (k, hr) in row_blocks {
            let off = k * dof * total_dim;
            h_flat[off..off + dof * total_dim].copy_from_slice(&hr);
        }
    }
    comm.allreduce_sum_f64_in_place(&mut h_flat)?;

    // Symmetrize identically to chirped_cosine_hill (upper triangle copied to lower)
    let mut h_tilde = Array2::zeros((total_dim, total_dim));
    for k in 0..n_modes {
        for l in k..n_modes {
            for alpha in 0..dof {
                for beta in 0..dof {
                    let row = k * dof + alpha;
                    let col = l * dof + beta;
                    let h_entry = h_flat[row * total_dim + col];
                    h_tilde[(row, col)] = h_entry;
                    h_tilde[(col, row)] = h_entry;
                }
            }
        }
    }
    for r in 0..total_dim {
        for c in r + 1..total_dim {
            let mean_h = 0.5 * (h_tilde[(r, c)] + h_tilde[(c, r)]);
            h_tilde[(r, c)] = mean_h;
            h_tilde[(c, r)] = mean_h;
        }
    }
    let gram_whitened_assembly_seconds = assem_start.elapsed().as_secs_f64();

    // Step 3: Dense symmetric eigensolve (GPU cuSOLVER / LAPACK dsyevd / canonical Householder)
    // + Kronecker–Mercer Green's traces + WKB tail
    let eig_start = Instant::now();
    // One orbit on a pool of its own lets the dense kernel use the pool's
    // threads. A rung inside a ladder runs on a rayon worker and stays serial.
    let blas_scope = rayon::current_thread_index()
        .is_none()
        .then(|| BlasThreadScope::new(pool.num_threads()));
    let mut factored: Option<(f64, usize)> = None;
    let (eigenvalues, backend_used): (Array1<f64>, &'static str) = match backend {
        ComputeBackend::CpuCanonical => (
            symmetric_eigenvalues_only_par(h_tilde.view(), pool).map_err(map_saddle_err)?,
            "cpu-canonical",
        ),
        ComputeBackend::CpuLapack => (
            lapack_symmetric_eigenvalues_only(h_tilde.view())?,
            "cpu-lapack",
        ),
        ComputeBackend::CpuLdlt if config.deflate_zero_modes == 0 => {
            let flat = h_tilde
                .as_slice_mut()
                .ok_or_else(|| SiError::runtime("Hill matrix is not contiguous"))?;
            factored = Some(crate::linalg::ldl_logabs_inertia_in_place(
                flat, total_dim, 0.0,
            )?);
            (Array1::zeros(0), "cpu-ldlt")
        }
        ComputeBackend::CpuLdlt => (
            lapack_symmetric_eigenvalues_only(h_tilde.view())?,
            "cpu-lapack",
        ),
        ComputeBackend::Gpu => {
            if !crate::gpu::gpu_available() {
                return Err(SiError::runtime(
                    "ComputeBackend::Gpu requested, but no CUDA/cuSOLVER GPU is available",
                ));
            }
            (
                crate::gpu::gpu_symmetric_eigenvalues_only(h_tilde.view())?,
                "gpu-cusolver",
            )
        }
        ComputeBackend::Auto => {
            if total_dim >= crate::gpu::MIN_GPU_DENSE_ORDER && crate::gpu::gpu_available() {
                (
                    crate::gpu::gpu_symmetric_eigenvalues_only(h_tilde.view())?,
                    "gpu-cusolver",
                )
            } else {
                (
                    lapack_symmetric_eigenvalues_only(h_tilde.view())?,
                    "cpu-lapack",
                )
            }
        }
    };
    drop(blas_scope);
    let stiffness_eigenvalues = eigenvalues.clone();

    let mut h0_tilde_evals = Vec::with_capacity(total_dim);
    for &mu in mu_1d.iter() {
        for &w2 in ref_evals.iter() {
            let ev = mu + w2;
            if !(ev.is_finite() && ev > 0.0) {
                return Err(SiError::value(
                    "reference stiffness matrix A_0 is not strictly positive definite",
                ));
            }
            h0_tilde_evals.push(ev);
        }
    }

    let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
    order.sort_by(|&i, &j| {
        eigenvalues[i]
            .abs()
            .partial_cmp(&eigenvalues[j].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut is_deflated = vec![false; total_dim];
    for &idx in order.iter().take(config.deflate_zero_modes) {
        is_deflated[idx] = true;
    }

    let log_det_h0: f64 = h0_tilde_evals
        .iter()
        .map(|&ev| rgsafemath_core::ln_certified(ev))
        .sum();
    let (log_det_h_kept, neg_h) = match factored {
        Some(pair) => pair,
        None => {
            let mut negatives = 0usize;
            for i in 0..total_dim {
                if !is_deflated[i] && eigenvalues[i] < 0.0 {
                    negatives += 1;
                }
            }
            let kept: f64 = (0..total_dim)
                .filter(|&i| !is_deflated[i])
                .map(|i| rgsafemath_core::ln_certified(eigenvalues[i].abs()))
                .sum();
            (kept, negatives)
        }
    };
    let log_abs_det_ratio_raw = log_det_h_kept - log_det_h0;

    let dw_proj: Vec<Array2<f64>> = pool.install(|| {
        (0..m_nodes)
            .into_par_iter()
            .map(|m| {
                let dw_m = &hessians[m] - &reference_hessian;
                let tmp = dw_m.dot(&ref_evecs);
                ref_evecs.t().dot(&tmp)
            })
            .collect()
    });

    let half_period = config.schedule.half_period();

    // Precompute the D discrete and continuum Green's matrices in parallel across modes α ∈ 0..D.
    let (g_disc, g_cont): (Vec<Array2<f64>>, Vec<Array2<f64>>) = pool.install(|| {
        (0..dof)
            .into_par_iter()
            .map(|alpha| {
                let w2 = ref_evals[alpha];
                let omega = w2.sqrt();
                let mut g_na = Array2::zeros((m_nodes, m_nodes));
                let mut g_0a = Array2::zeros((m_nodes, m_nodes));
                for m in 0..m_nodes {
                    for n in m..m_nodes {
                        let mut s = 0.0;
                        for j in 0..n_modes {
                            s += (phi_hat[(j, m)] * phi_hat[(j, n)]) / (mu_1d[j] + w2);
                        }
                        g_na[(m, n)] = s;
                        g_na[(n, m)] = s;
                        let val = free_green(
                            config.sector,
                            omega,
                            half_period,
                            tau_nodes[m],
                            tau_nodes[n],
                        );
                        g_0a[(m, n)] = val;
                        g_0a[(n, m)] = val;
                    }
                }
                (g_na, g_0a)
            })
            .unzip()
    });

    // First-order discrete trace Tr(T_N)
    let mut trace_discrete = 0.0;
    for alpha in 0..dof {
        for m in 0..m_nodes {
            trace_discrete +=
                weights[m] * jac_nodes[m] * g_disc[alpha][(m, m)] * dw_proj[m][(alpha, alpha)];
        }
    }

    // First-order continuum Green's function trace Tr(T_exact)
    let mut trace_continuum = 0.0;
    for alpha in 0..dof {
        let omega = ref_evals[alpha].sqrt();
        let mut integrand = vec![0.0; m_nodes];
        let mut trap = 0.0;
        for m in 0..m_nodes {
            let dw_aa = dw_proj[m][(alpha, alpha)];
            let g0_diag = free_green(
                config.sector,
                omega,
                half_period,
                tau_nodes[m],
                tau_nodes[m],
            );
            let val = jac_nodes[m] * g0_diag * dw_aa;
            integrand[m] = val;
            trap += weights[m] * val;
        }
        let em_correction = if m_nodes >= 6 {
            let d1_0 = (-137.0 * integrand[0] + 300.0 * integrand[1] - 300.0 * integrand[2]
                + 200.0 * integrand[3]
                - 75.0 * integrand[4]
                + 12.0 * integrand[5])
                / (60.0 * h);
            let d1_1 = -(-137.0 * integrand[m_nodes - 1] + 300.0 * integrand[m_nodes - 2]
                - 300.0 * integrand[m_nodes - 3]
                + 200.0 * integrand[m_nodes - 4]
                - 75.0 * integrand[m_nodes - 5]
                + 12.0 * integrand[m_nodes - 6])
                / (60.0 * h);
            let d3_0 = (-17.0 * integrand[0] + 71.0 * integrand[1] - 118.0 * integrand[2]
                + 98.0 * integrand[3]
                - 41.0 * integrand[4]
                + 7.0 * integrand[5])
                / (4.0 * h * h * h);
            let d3_1 = -(-17.0 * integrand[m_nodes - 1] + 71.0 * integrand[m_nodes - 2]
                - 118.0 * integrand[m_nodes - 3]
                + 98.0 * integrand[m_nodes - 4]
                - 41.0 * integrand[m_nodes - 5]
                + 7.0 * integrand[m_nodes - 6])
                / (4.0 * h * h * h);
            -(h * h / 12.0) * (d1_1 - d1_0) + (h.powi(4) / 720.0) * (d3_1 - d3_0)
        } else {
            0.0
        };
        trace_continuum += trap + em_correction;
    }

    // Parallel fused second-order traces Tr(T_N²) and Tr(T_exact²) across Lobatto rows m ∈ 0..m_nodes
    let m_trace_range = block_range(m_nodes, comm.size(), comm.rank());
    let local_sq_rows: Vec<(usize, f64, f64)> = pool.install(|| {
        (m_trace_range.start..m_trace_range.end)
            .into_par_iter()
            .map(|m| {
                let wm = weights[m];
                let jm = jac_nodes[m];
                let wm_jm = wm * jm;
                let jm_cubed = jm * jm * jm;
                let interior = m > 0 && m + 1 < m_nodes;
                let mut row_disc = 0.0;
                let mut row_cont = 0.0;
                for n in m..m_nodes {
                    let wn_jn = weights[n] * jac_nodes[n];
                    let pair_weight = if m == n {
                        wm_jm * wn_jn
                    } else {
                        2.0 * wm_jm * wn_jn
                    };
                    let mut mode_disc = 0.0;
                    let mut mode_cont = 0.0;
                    for alpha in 0..dof {
                        let g_da = g_disc[alpha][(m, n)];
                        let g_ca = g_cont[alpha][(m, n)];
                        for beta in 0..dof {
                            let dw_prod = dw_proj[m][(alpha, beta)] * dw_proj[n][(beta, alpha)];
                            mode_disc += g_da * g_disc[beta][(m, n)] * dw_prod;
                            mode_cont += g_ca * g_cont[beta][(m, n)] * dw_prod;
                        }
                    }
                    row_disc += pair_weight * mode_disc;
                    row_cont += pair_weight * mode_cont;
                }
                if interior {
                    let mut cusp_sum = 0.0;
                    for alpha in 0..dof {
                        let g_a_diag = g_cont[alpha][(m, m)];
                        for beta in 0..dof {
                            let g_b_diag = g_cont[beta][(m, m)];
                            let dw_ab_m = dw_proj[m][(alpha, beta)];
                            cusp_sum += (g_a_diag + g_b_diag) * jm_cubed * (dw_ab_m * dw_ab_m);
                        }
                    }
                    row_cont -= wm * (h * h / 12.0) * cusp_sum;
                }
                (
                    m,
                    if row_disc == 0.0 { 0.0 } else { row_disc },
                    if row_cont == 0.0 { 0.0 } else { row_cont },
                )
            })
            .collect()
    });
    let mut sq_disc_rows = vec![0.0; m_nodes];
    let mut sq_cont_rows = vec![0.0; m_nodes];
    for (m, rd, rc) in local_sq_rows {
        sq_disc_rows[m] = rd;
        sq_cont_rows[m] = rc;
    }
    comm.allreduce_sum_f64_in_place(&mut sq_disc_rows)?;
    comm.allreduce_sum_f64_in_place(&mut sq_cont_rows)?;
    let trace_sq_discrete: f64 = sq_disc_rows.into_iter().sum();
    let trace_sq_continuum: f64 = sq_cont_rows.into_iter().sum();

    // Exact symbol tails, one Lobatto node per task across ranks and threads.
    let mut wkb_tail_order2 = 0.0;
    let mut wkb_tail_order3 = 0.0;
    if config.wkb_tail_modes > 0 {
        let k_start = match config.sector {
            HillSector::EvenNeumann => n_modes,
            HillSector::OddDirichlet => n_modes + 1,
        };
        // One node per task: the exact tail needs the full projected
        // perturbation at that node, off-diagonal coupling included.
        let node_range = block_range(m_nodes, comm.size(), comm.rank());
        let local: Vec<Result<(usize, f64, f64), SiError>> = pool.install(|| {
            (node_range.start..node_range.end)
                .into_par_iter()
                .map(|m| {
                    let (reference, perturbation) =
                        node_symbol(jac_nodes[m], &ref_evals, &dw_proj[m]);
                    let tail = crate::symbol_tail::symbol_tail(k_start, &reference, &perturbation)?;
                    Ok((m, weights[m] * tail.order2, weights[m] * tail.order3))
                })
                .collect()
        });
        let mut node_o2 = vec![0.0; m_nodes];
        let mut node_o3 = vec![0.0; m_nodes];
        let mut tail_err: Option<SiError> = None;
        for item in local {
            match item {
                Ok((m, o2, o3)) => {
                    node_o2[m] = o2;
                    node_o3[m] = o3;
                }
                Err(err) => {
                    if tail_err.is_none() {
                        tail_err = Some(err);
                    }
                }
            }
        }
        allreduce_check_error(comm, tail_err, "chirped_cosine_hill_hpc: symbol_tail")?;
        comm.allreduce_sum_f64_in_place(&mut node_o2)?;
        comm.allreduce_sum_f64_in_place(&mut node_o3)?;
        wkb_tail_order2 = node_o2.iter().sum();
        wkb_tail_order3 = node_o3.iter().sum();
    }
    let eigensolve_and_tail_seconds = eig_start.elapsed().as_secs_f64();
    let total_wall_seconds = total_start.elapsed().as_secs_f64();

    let log_det2 = log_abs_det_ratio_raw - trace_discrete;
    let log_abs_det_ratio_fredholm = log_det2 + trace_continuum + wkb_tail_order2;
    let sign = if neg_h % 2 == 1 { -1.0 } else { 1.0 };
    let signed_det_ratio_fredholm =
        sign * rgsafemath_core::exp_certified(log_abs_det_ratio_fredholm);

    let log_det3 = log_det2 + 0.5 * trace_sq_discrete;
    let log_abs_det_ratio_fredholm_det3 =
        log_det3 + trace_continuum - 0.5 * trace_sq_continuum + wkb_tail_order3;
    let signed_det_ratio_fredholm_det3 =
        sign * rgsafemath_core::exp_certified(log_abs_det_ratio_fredholm_det3);

    let hill = ChirpedHillResult {
        eigenvalues,
        stiffness_eigenvalues,
        negative_modes: neg_h,
        min_metric_eigenvalue,
        log_abs_det_ratio_raw,
        trace_discrete,
        trace_continuum,
        wkb_tail_order2,
        log_abs_det_ratio_fredholm,
        signed_det_ratio_fredholm,
        trace_sq_discrete,
        trace_sq_continuum,
        wkb_tail_order3,
        log_abs_det_ratio_fredholm_det3,
        signed_det_ratio_fredholm_det3,
    };

    Ok(ChirpedHpcResult {
        hill,
        action_residual,
        jacobian_aspect_ratio,
        mpi_ranks: comm.size(),
        mpi_rank: comm.rank(),
        omp_rayon_threads: pool.num_threads(),
        thread_policy: active_thread_policy(comm.size(), pool.num_threads()),
        backend_used: backend_used.to_string(),
        gpu_peak_scratch_bytes: crate::gpu::gpu_peak_scratch_bytes(),
        surface_eval_seconds,
        gram_whitened_assembly_seconds,
        eigensolve_and_tail_seconds,
        total_wall_seconds,
    })
}

/// Parallel Householder tridiagonalization + Wilkinson-shifted QL (`tred1` + `tql1`)
/// for ascending eigenvalues without eigenvector accumulation.
///
/// Parallelizes the `O(n²)` Householder matrix-vector product and rank-2 lower-triangle
/// update at each step `i` across `pool` while preserving the exact per-row floating-point
/// summation order of [`crate::chirped_hill::symmetric_eigenvalues_only`], so the resulting
/// eigenvalues are bit-identical (`to_bits()`) across any number of threads.
pub(crate) fn symmetric_eigenvalues_only_par(
    matrix: ArrayView2<f64>,
    pool: &HpcThreadPool,
) -> Result<Array1<f64>, SaddleError> {
    let n = matrix.nrows();
    if n == 0 || matrix.ncols() != n {
        return Err(SaddleError::Shape(
            "symmetric_eigenvalues_only_par requires a non-empty square matrix".into(),
        ));
    }
    let mut z = matrix.to_owned();
    let mut d: Array1<f64> = Array1::zeros(n);
    let mut e: Array1<f64> = Array1::zeros(n);
    let mut u_buf = vec![0.0_f64; n];
    let use_par = pool.num_threads() > 1;
    let par_min_l = (pool.num_threads() * 24).max(192);

    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0_f64;
        let mut scale = 0.0_f64;
        if l > 0 {
            for k in 0..=l {
                scale += z[(i, k)].abs();
            }
            if scale == 0.0 {
                e[i] = z[(i, l)];
            } else {
                for k in 0..=l {
                    z[(i, k)] /= scale;
                    h += z[(i, k)] * z[(i, k)];
                }
                let f = z[(i, l)];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[i] = scale * g;
                h -= f * g;
                z[(i, l)] = f - g;
                if use_par && l >= par_min_l {
                    for k in 0..=l {
                        u_buf[k] = z[(i, k)];
                    }
                    let z_ref = &z;
                    let u_ref = &u_buf[0..=l];
                    let e_sub: Vec<f64> = pool.install(|| {
                        (0..=l)
                            .into_par_iter()
                            .map(|j| {
                                let mut g_acc = 0.0;
                                for k in 0..=j {
                                    g_acc += z_ref[(j, k)] * u_ref[k];
                                }
                                for k in (j + 1)..=l {
                                    g_acc += z_ref[(k, j)] * u_ref[k];
                                }
                                g_acc / h
                            })
                            .collect()
                    });
                    let mut f_acc = 0.0;
                    for j in 0..=l {
                        e[j] = e_sub[j];
                        f_acc += e_sub[j] * u_ref[j];
                    }
                    let hh = f_acc / (h + h);
                    for j in 0..=l {
                        e[j] -= hh * u_ref[j];
                    }
                    let e_slice = &e.as_slice().expect("contiguous e")[0..=l];
                    let z_slice = z.as_slice_mut().expect("contiguous row-major z");
                    pool.install(|| {
                        z_slice[0..(l + 1) * n]
                            .par_chunks_mut(n)
                            .enumerate()
                            .for_each(|(j, row_j)| {
                                let f_j = u_ref[j];
                                let g_j = e_slice[j];
                                for k in 0..=j {
                                    row_j[k] -= f_j * e_slice[k] + g_j * u_ref[k];
                                }
                            });
                    });
                } else {
                    let mut f_acc = 0.0;
                    for j in 0..=l {
                        let mut g_acc = 0.0;
                        for k in 0..=j {
                            g_acc += z[(j, k)] * z[(i, k)];
                        }
                        for k in (j + 1)..=l {
                            g_acc += z[(k, j)] * z[(i, k)];
                        }
                        e[j] = g_acc / h;
                        f_acc += e[j] * z[(i, j)];
                    }
                    let hh = f_acc / (h + h);
                    for j in 0..=l {
                        let f_j = z[(i, j)];
                        let g_j = e[j] - hh * f_j;
                        e[j] = g_j;
                        for k in 0..=j {
                            z[(j, k)] -= f_j * e[k] + g_j * z[(i, k)];
                        }
                    }
                }
            }
        } else {
            e[i] = z[(i, l)];
        }
        d[i] = z[(i, i)];
    }
    d[0] = z[(0, 0)];
    e[0] = 0.0;
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return Err(SaddleError::Stalled(
                    "symmetric_eigenvalues_only_par QL iteration exceeded 60 sweeps".into(),
                ));
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = rgsafemath_core::hypot_certified(g, 1.0);
            let signed_r = if g >= 0.0 { r } else { -r };
            g = d[m] - d[l] + e[l] / (g + signed_r);
            let mut s = 1.0;
            let mut c = 1.0;
            let mut p = 0.0;
            let mut underflow = false;
            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                let r_i = rgsafemath_core::hypot_certified(f, g);
                e[i + 1] = r_i;
                if r_i == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    underflow = true;
                    break;
                }
                s = f / r_i;
                c = g / r_i;
                g = d[i + 1] - p;
                let r_d = (d[i] - g) * s + 2.0 * c * b;
                p = s * r_d;
                d[i + 1] = g + p;
                g = c * r_d - b;
            }
            if !underflow {
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }

    for i in 0..n {
        let mut p_idx = i;
        let mut p_val = d[i];
        for j in (i + 1)..n {
            if d[j] < p_val {
                p_idx = j;
                p_val = d[j];
            }
        }
        if p_idx != i {
            d[p_idx] = d[i];
            d[i] = p_val;
        }
    }

    Ok(d)
}

/// One inverse-temperature rung result in a weak-scaling chirped instanton
/// campaign.
#[derive(Debug, Clone)]
pub struct ChirpedLadderRung {
    pub rung_index: usize,
    pub half_period: f64,
    pub beta: f64,
    pub half_action: f64,
    pub log_abs_det_ratio_fredholm: f64,
    pub negative_modes: usize,
    pub jacobian_aspect_ratio: f64,
    pub gp_action_quadrature: ChirpedActionQuadrature,
}

/// Weak-scaling MPI + OpenMP/Rayon temperature-ladder campaign.
///
/// Distributes `half_periods.len()` inverse-temperature rungs across the MPI
/// ranks (`block_range(n_rungs, size, rank)`) and evaluates each rank's assigned
/// rungs using its OpenMP/Rayon [`HpcThreadPool`], fitting the
/// [`ChirpedPhaseSpaceKernel`] and closed-form Bayesian action quadrature on
/// every rung, then gathering the complete ladder across all MPI ranks.
pub fn chirped_temperature_ladder_hpc<P, F>(
    half_periods: &[f64],
    omega_ref: f64,
    n_modes: usize,
    masses: &[f64],
    reference_hessian: ArrayView2<f64>,
    make_orbit_and_pes: F,
    comm: &MpiComm,
    pool: &HpcThreadPool,
) -> Result<Vec<ChirpedLadderRung>, SiError>
where
    P: Pes + Clone + Send + Sync,
    F: Fn(usize, f64, &ChirpSchedule) -> Result<(Vec<f64>, P), SiError> + Send + Sync,
{
    chirped_temperature_ladder_hpc_with_backend(
        half_periods,
        omega_ref,
        n_modes,
        masses,
        reference_hessian,
        make_orbit_and_pes,
        comm,
        pool,
        ComputeBackend::CpuCanonical,
    )
}

/// Weak-scaling MPI + OpenMP/Rayon + optional GPU temperature-ladder campaign.
#[allow(clippy::too_many_arguments)]
pub fn chirped_temperature_ladder_hpc_with_backend<P, F>(
    half_periods: &[f64],
    omega_ref: f64,
    n_modes: usize,
    masses: &[f64],
    reference_hessian: ArrayView2<f64>,
    make_orbit_and_pes: F,
    comm: &MpiComm,
    pool: &HpcThreadPool,
    backend: ComputeBackend,
) -> Result<Vec<ChirpedLadderRung>, SiError>
where
    P: Pes + Clone + Send + Sync,
    F: Fn(usize, f64, &ChirpSchedule) -> Result<(Vec<f64>, P), SiError> + Send + Sync,
{
    let n_rungs = half_periods.len();
    if n_rungs == 0 {
        return Ok(Vec::new());
    }
    let d = masses.len();
    let m_nodes = 2 * n_modes + 1;
    let r_range = block_range(n_rungs, comm.size(), comm.rank());

    // Evaluate all rungs owned by this MPI rank in parallel across the rank's thread pool.
    // Every rung is one serial dense solve, so the BLAS stays at one thread throughout.
    let _serial_blas = BlasThreadScope::new(1);
    let local_rungs: Result<Vec<ChirpedLadderRung>, SiError> = pool.install(|| {
        (r_range.start..r_range.end)
            .into_par_iter()
            .map(|r_idx| {
                let half_period = half_periods[r_idx];
                let schedule = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05)
                    .map_err(map_saddle_err)?;
                let cfg = ChirpedHillConfig::new(schedule, HillSector::EvenNeumann, n_modes);

                let (c_modes, mut pes) = make_orbit_and_pes(r_idx, half_period, &schedule)?;
                let serial_comm = MpiComm::serial();
                let inline_pool = HpcThreadPool::inline_single();
                let hpc_res = chirped_cosine_hill_hpc_with_backend(
                    &cfg,
                    &c_modes,
                    masses,
                    reference_hessian,
                    &mut pes,
                    &serial_comm,
                    &inline_pool,
                    backend,
                )?;

                // Build ChirpedPhaseSpaceKernel on sparse training nodes and evaluate
                // closed-form Bayesian quadrature across all 2N + 1 Lobatto nodes
                let h = 1.0 / (2 * n_modes) as f64;
                let pi = std::f64::consts::PI;
                let sqrt2 = std::f64::consts::SQRT_2;
                let mut q_nodes = vec![0.0; m_nodes * d];
                for m in 0..m_nodes {
                    let u = (m as f64) * h;
                    for n in 0..n_modes {
                        let p = if n == 0 {
                            1.0
                        } else {
                            sqrt2 * rgsafemath_core::cos_certified((n as f64) * pi * u)
                        };
                        for alpha in 0..d {
                            q_nodes[m * d + alpha] += c_modes[n * d + alpha] * p;
                        }
                    }
                }
                let eval_all = pes.try_evaluate(&q_nodes, m_nodes, d, 1)?;
                let grad_all = eval_all.gradient.ok_or_else(|| {
                    SiError::runtime("chirped_temperature_ladder_hpc: no gradient")
                })?;

                let mut kernel = ChirpedPhaseSpaceKernel::new(d, 0.65, 0.95)?;
                for m in (0..m_nodes).step_by(4) {
                    let qm = &q_nodes[m * d..(m + 1) * d];
                    let gm = &grad_all[m * d..(m + 1) * d];
                    kernel.add_energy_gradient(qm, &[eval_all.energy[m]], gm)?;
                }
                kernel.fit()?;
                let zero_quad = vec![0.0; m_nodes];
                let bq = kernel.chirped_action_bayesian_quadrature(&cfg, &q_nodes, &zero_quad)?;

                Ok(ChirpedLadderRung {
                    rung_index: r_idx,
                    half_period,
                    beta: 2.0 * half_period,
                    half_action: hpc_res.action_residual.half_action,
                    log_abs_det_ratio_fredholm: hpc_res.hill.log_abs_det_ratio_fredholm,
                    negative_modes: hpc_res.hill.negative_modes,
                    jacobian_aspect_ratio: hpc_res.jacobian_aspect_ratio,
                    gp_action_quadrature: bq,
                })
            })
            .collect()
    });
    let (local_rungs, rung_err) = match local_rungs {
        Ok(rungs) => (rungs, None),
        Err(err) => (Vec::new(), Some(err)),
    };
    allreduce_check_error(comm, rung_err, "chirped_temperature_ladder_hpc")?;

    const STRIDE: usize = 7;
    let mut flat = vec![0.0; n_rungs * STRIDE];
    for rung in &local_rungs {
        let base = rung.rung_index * STRIDE;
        flat[base] = rung.half_period;
        flat[base + 1] = rung.half_action;
        flat[base + 2] = rung.log_abs_det_ratio_fredholm;
        flat[base + 3] = rung.negative_modes as f64;
        flat[base + 4] = rung.jacobian_aspect_ratio;
        flat[base + 5] = rung.gp_action_quadrature.potential_half_action_mean;
        flat[base + 6] = rung.gp_action_quadrature.potential_half_action_variance;
    }
    comm.allreduce_sum_f64_in_place(&mut flat)?;

    let mut all_rungs = Vec::with_capacity(n_rungs);
    for r_idx in 0..n_rungs {
        if let Some(owned) = local_rungs.iter().find(|r| r.rung_index == r_idx) {
            all_rungs.push(owned.clone());
        } else {
            let base = r_idx * STRIDE;
            let hp = flat[base];
            let sv_var = flat[base + 6].max(0.0);
            all_rungs.push(ChirpedLadderRung {
                rung_index: r_idx,
                half_period: hp,
                beta: 2.0 * hp,
                half_action: flat[base + 1],
                log_abs_det_ratio_fredholm: flat[base + 2],
                negative_modes: flat[base + 3].round() as usize,
                jacobian_aspect_ratio: flat[base + 4],
                gp_action_quadrature: ChirpedActionQuadrature {
                    potential_half_action_mean: flat[base + 5],
                    potential_half_action_variance: sv_var,
                    potential_half_action_std: sv_var.sqrt(),
                    node_energy_variance: Vec::new(),
                    node_gradient_variance: Vec::new(),
                    node_acquisition_score: Vec::new(),
                    most_uncertain_node: 0,
                },
            });
        }
    }
    Ok(all_rungs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chirped_hill::chirped_cosine_hill;
    use crate::pes::PesDeriv;

    #[derive(Clone)]
    struct PoeschlTeller1D {
        omega_ref: f64,
    }

    impl Pes for PoeschlTeller1D {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            assert_eq!(n_dof, 1);
            // Quartic double-well V(q) = 0.5 * (q^2 - 1)^2, omega_ref = 2.0 at q = +-1
            let _ = self.omega_ref;
            let energy: Vec<f64> = xs.iter().map(|&q| 0.5 * (q * q - 1.0).powi(2)).collect();
            let gradient = (deriv >= 1).then(|| {
                xs.iter()
                    .map(|&q| 2.0 * q * (q * q - 1.0))
                    .collect::<Vec<f64>>()
            });
            let hessian =
                (deriv >= 2).then(|| xs.iter().map(|&q| 6.0 * q * q - 2.0).collect::<Vec<f64>>());
            assert_eq!(energy.len(), n_geom);
            PesDeriv {
                energy,
                gradient,
                hessian,
            }
        }
    }

    /// A [`BlasThreadScope`] changes the thread count of the whole process,
    /// and a factorization running on another thread while it changes returns
    /// a wrong result. The tests that reach one hold the lock of the tests
    /// that read a determinant to a pinned value.
    fn blas_thread_count_guard() -> std::sync::MutexGuard<'static, ()> {
        crate::cbe::cbe_test_guard()
    }

    #[test]
    fn the_factored_determinant_matches_the_spectral_one() {
        let _blas = blas_thread_count_guard();
        let half_period = 12.0_f64;
        let omega_ref = 2.0_f64;
        let sched = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05).unwrap();
        let n_modes = 24;
        let m_nodes = 2 * n_modes + 1;
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
        let h = 1.0 / (2 * n_modes) as f64;
        let pi = std::f64::consts::PI;
        let mut c_modes = vec![0.0; n_modes];
        for (k, c) in c_modes.iter_mut().enumerate() {
            for m in 0..m_nodes {
                let u = m as f64 * h;
                let w = if m == 0 || m + 1 == m_nodes {
                    0.5 * h
                } else {
                    h
                };
                let phi = if k == 0 {
                    1.0
                } else {
                    std::f64::consts::SQRT_2 * (k as f64 * pi * u).cos()
                };
                *c += w * -sched.tau(u).tanh() * phi;
            }
        }
        let ref_h = Array2::from_elem((1, 1), omega_ref * omega_ref);
        let comm = MpiComm::serial();
        let run = |backend: ComputeBackend, threads: usize| {
            let pool = HpcThreadPool::new(threads).unwrap();
            let mut pes = PoeschlTeller1D { omega_ref };
            chirped_cosine_hill_hpc_with_backend(
                &cfg,
                &c_modes,
                &[1.0],
                ref_h.view(),
                &mut pes,
                &comm,
                &pool,
                backend,
            )
            .unwrap()
        };
        let spectral = run(ComputeBackend::CpuLapack, 1);
        for (backend, name, threads) in [
            (ComputeBackend::CpuLdlt, "cpu-ldlt", 1),
            (ComputeBackend::CpuLdlt, "cpu-ldlt", 3),
        ] {
            let factored = run(backend, threads);
            assert_eq!(factored.backend_used, name);
            assert!(factored.hill.eigenvalues.is_empty());
            assert_eq!(factored.hill.negative_modes, spectral.hill.negative_modes);
            let delta = (factored.hill.log_abs_det_ratio_fredholm
                - spectral.hill.log_abs_det_ratio_fredholm)
                .abs();
            // LAPACK dsyevd vs Bunch-Kaufman dsytrf differ by O(eps * cond(H_tilde)) ~ 1e-11
            // on the near-zero mode of the half_period = 12 chirped Hill matrix.
            assert!(delta < 1.0e-10, "log determinant differs by {delta:e}");
        }
        assert_eq!(
            ComputeBackend::parse("cpu-ldlt").unwrap(),
            ComputeBackend::CpuLdlt
        );
    }

    #[test]
    fn block_range_and_owner_partition_cleanly() {
        let n_items = 37;
        let n_ranks = 4;
        let mut covered = Vec::new();
        for r in 0..n_ranks {
            let rng = block_range(n_items, n_ranks, r);
            for idx in rng {
                assert_eq!(block_owner(n_items, n_ranks, idx), r);
                covered.push(idx);
            }
        }
        assert_eq!(covered, (0..n_items).collect::<Vec<_>>());
    }

    #[test]
    fn multi_rank_mpi_and_multithreaded_chirped_hill_matches_serial_bit_exact() {
        let _blas = blas_thread_count_guard();
        let half_period = 12.0_f64;
        let omega_ref = 2.0_f64;
        let sched = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05).unwrap();
        let n_modes = 20;
        let m_nodes = 2 * n_modes + 1;
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);

        // Project half-bounce q(tau) = -tanh(tau) onto cosine basis on u in [0, 1]
        let h = 1.0 / (2 * n_modes) as f64;
        let pi = std::f64::consts::PI;
        let sqrt2 = std::f64::consts::SQRT_2;
        let mut c_modes = vec![0.0; n_modes];
        for k in 0..n_modes {
            let mut sum = 0.0;
            for m in 0..m_nodes {
                let u = m as f64 * h;
                let w = if m == 0 || m + 1 == m_nodes {
                    0.5 * h
                } else {
                    h
                };
                let q = -sched.tau(u).tanh();
                let phi = if k == 0 {
                    1.0
                } else {
                    sqrt2 * (k as f64 * pi * u).cos()
                };
                sum += w * q * phi;
            }
            c_modes[k] = sum;
        }

        // Reconstruct the Lobatto Hessians to pass to serial chirped_cosine_hill
        let mut pes_serial = PoeschlTeller1D { omega_ref };
        let mut q_nodes = vec![0.0; m_nodes];
        for m in 0..m_nodes {
            let u = m as f64 * h;
            for k in 0..n_modes {
                let phi = if k == 0 {
                    1.0
                } else {
                    sqrt2 * (k as f64 * pi * u).cos()
                };
                q_nodes[m] += c_modes[k] * phi;
            }
        }
        let eval = pes_serial.evaluate(&q_nodes, m_nodes, 1, 2);
        let h_slice = eval.hessian.unwrap();
        let hessians: Vec<Array2<f64>> = h_slice
            .iter()
            .map(|&v| Array2::from_elem((1, 1), v))
            .collect();
        let ref_h = Array2::from_elem((1, 1), omega_ref * omega_ref);
        let baseline = chirped_cosine_hill(&cfg, &hessians, ref_h.view()).unwrap();

        // Run across 4 MPI ranks x 2 OpenMP/Rayon threads per rank
        let rank_results = MpiComm::run_in_process_ranks(4, |comm| {
            let pool = HpcThreadPool::new(2)?;
            let mut pes = PoeschlTeller1D { omega_ref };
            chirped_cosine_hill_hpc(&cfg, &c_modes, &[1.0], ref_h.view(), &mut pes, &comm, &pool)
        })
        .unwrap();

        assert_eq!(rank_results.len(), 4);
        for res in &rank_results {
            assert_eq!(res.mpi_ranks, 4);
            assert_eq!(res.omp_rayon_threads, 2);
            assert_eq!(res.thread_policy, "mpi+openmp+rayon(ranks=4,threads=2)");
            assert_eq!(
                res.hill.log_abs_det_ratio_fredholm.to_bits(),
                baseline.log_abs_det_ratio_fredholm.to_bits(),
                "multi-rank MPI+OpenMP/Rayon Fredholm log_det_ratio must be bit-identical to serial"
            );
            assert_eq!(
                res.hill.wkb_tail_order2.to_bits(),
                baseline.wkb_tail_order2.to_bits(),
                "multi-rank MPI+OpenMP/Rayon WKB tail must be bit-identical to serial"
            );
            assert_eq!(res.hill.negative_modes, baseline.negative_modes);
        }
    }

    #[test]
    fn a_soft_reference_mode_matches_the_serial_trace_bit_for_bit() {
        let _blas = blas_thread_count_guard();
        let n_modes = 16;
        // A path at rest on the barrier top q = 0, where the Hessian is -2.
        let c_modes = vec![0.0; n_modes];
        let hessians = vec![Array2::from_elem((1, 1), -2.0); 2 * n_modes + 1];
        let omega = 1e-9_f64;
        let ref_h = Array2::from_elem((1, 1), omega * omega);
        let cfg = ChirpedHillConfig::new(
            ChirpSchedule::Uniform { half_period: 8.0 },
            HillSector::OddDirichlet,
            n_modes,
        )
        .with_expected_negative_modes(None);
        let serial = chirped_cosine_hill(&cfg, &hessians, ref_h.view()).unwrap();
        let mut pes = PoeschlTeller1D { omega_ref: 2.0 };
        let hpc = chirped_cosine_hill_hpc(
            &cfg,
            &c_modes,
            &[1.0],
            ref_h.view(),
            &mut pes,
            &MpiComm::serial(),
            &HpcThreadPool::new(2).unwrap(),
        )
        .unwrap()
        .hill;
        // The trace of a constant ΔW over τ(T − τ)/T is ΔW T²/6.
        let exact = -2.0 * 64.0 / 6.0;
        assert!((hpc.trace_continuum / exact - 1.0).abs() < 1e-13);
        assert_eq!(
            hpc.trace_continuum.to_bits(),
            serial.trace_continuum.to_bits()
        );
        // The two sum the rows of the squared trace in a different order.
        assert!((hpc.trace_sq_continuum / serial.trace_sq_continuum - 1.0).abs() < 1e-14);
    }

    #[test]
    fn weak_scaling_temperature_ladder_gathers_all_rungs_across_ranks() {
        let _blas = blas_thread_count_guard();
        let half_periods = [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0];
        let omega_ref = 2.0_f64;
        let n_modes = 16;
        let m_nodes = 2 * n_modes + 1;
        let h = 1.0 / (2 * n_modes) as f64;
        let ref_h = Array2::from_elem((1, 1), omega_ref * omega_ref);

        let make_orbit = |_idx: usize, _hp: f64, sched: &ChirpSchedule| {
            let pi = std::f64::consts::PI;
            let sqrt2 = std::f64::consts::SQRT_2;
            let mut c_modes = vec![0.0; n_modes];
            for k in 0..n_modes {
                let mut sum = 0.0;
                for m in 0..m_nodes {
                    let u = m as f64 * h;
                    let w = if m == 0 || m + 1 == m_nodes {
                        0.5 * h
                    } else {
                        h
                    };
                    let q = -sched.tau(u).tanh();
                    let phi = if k == 0 {
                        1.0
                    } else {
                        sqrt2 * (k as f64 * pi * u).cos()
                    };
                    sum += w * q * phi;
                }
                c_modes[k] = sum;
            }
            Ok((c_modes, PoeschlTeller1D { omega_ref }))
        };

        let serial_pool = HpcThreadPool::new(1).unwrap();
        let serial_ladder = chirped_temperature_ladder_hpc(
            &half_periods,
            omega_ref,
            n_modes,
            &[1.0],
            ref_h.view(),
            &make_orbit,
            &MpiComm::serial(),
            &serial_pool,
        )
        .unwrap();

        let mpi_ladders = MpiComm::run_in_process_ranks(4, |comm| {
            let pool = HpcThreadPool::new(2)?;
            chirped_temperature_ladder_hpc(
                &half_periods,
                omega_ref,
                n_modes,
                &[1.0],
                ref_h.view(),
                &make_orbit,
                &comm,
                &pool,
            )
        })
        .unwrap();

        for ladder in &mpi_ladders {
            assert_eq!(ladder.len(), half_periods.len());
            for (a, b) in ladder.iter().zip(&serial_ladder) {
                assert!((a.half_action - b.half_action).abs() < 1.0e-13);
                assert!(
                    (a.log_abs_det_ratio_fredholm - b.log_abs_det_ratio_fredholm).abs() < 1.0e-12
                );
                assert_eq!(a.negative_modes, 1);
            }
        }
    }

    #[test]
    fn multi_rank_mpi_error_propagates_to_all_ranks_without_deadlock() {
        let _blas = blas_thread_count_guard();
        #[derive(Clone)]
        struct RankFailingPes {
            fail_this_rank: bool,
            inner: PoeschlTeller1D,
        }

        impl Pes for RankFailingPes {
            fn try_evaluate(
                &mut self,
                positions: &[f64],
                n: usize,
                d: usize,
                order: u8,
            ) -> Result<crate::pes::PesDeriv, SiError> {
                if self.fail_this_rank {
                    return Err(SiError::runtime("injected single-rank surface failure"));
                }
                self.inner.try_evaluate(positions, n, d, order)
            }

            fn evaluate(
                &mut self,
                positions: &[f64],
                n: usize,
                d: usize,
                order: u8,
            ) -> crate::pes::PesDeriv {
                self.inner.evaluate(positions, n, d, order)
            }
        }

        let half_period = 12.0_f64;
        let omega_ref = 2.0_f64;
        let sched = ChirpSchedule::goswami(half_period, omega_ref, 0.25, 0.05).unwrap();
        let n_modes = 8;
        let cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
        let c_modes = vec![0.0; n_modes];
        let ref_h = Array2::from_elem((1, 1), omega_ref * omega_ref);

        let result = MpiComm::run_in_process_ranks(4, |comm| {
            let pool = HpcThreadPool::new(1)?;
            let mut pes = RankFailingPes {
                fail_this_rank: comm.rank() == 2,
                inner: PoeschlTeller1D { omega_ref },
            };
            chirped_cosine_hill_hpc(&cfg, &c_modes, &[1.0], ref_h.view(), &mut pes, &comm, &pool)
        });
        assert!(
            result.is_err(),
            "single-rank failure must fail all ranks cleanly without deadlocking"
        );
    }
}
