//! gpridge curvature behind the [`Pes`] contract.
//!
//! The true surface `O` answers energies and gradients. Every geometry that
//! `O` evaluates with a gradient joins a gpridge Gaussian process, and the
//! Hessians the solver asks for are the saddle Hessian plus the posterior-mean
//! Hessian of that process. A full matrix comes from
//! `gpr_model_predict_hessian`. One product, `Pes::directional`, first checks
//! `gpr_model_prediction_supported_checked`, then calls
//! `gpr_model_predict_hessian_action_checked` on that vector and adds the
//! saddle matrix times the same vector. The process is trained on the residual of the
//! quadratic expansion at the saddle, so far from data its curvature returns
//! to the saddle Hessian. [`GpCurvaturePes::with_distance_expansion`] expands in the
//! distances of the atoms, for a molecule that turns.
//!
//! Laude, Calderini, Tew and Richardson, Faraday Discuss. 212, 237 (2018),
//! doi:10.1039/c8fd00085a, find instantons on such a process, which there also learns
//! Hessians. The kernel of gpridge takes the inverse distances of the atoms, Koistinen,
//! Ásgeirsson, Vehtari and Jónsson, J. Chem. Theory Comput. 15, 6738 (2019),
//! doi:10.1021/acs.jctc.9b00692.
//!
//! [`HillPolicy`] says whether the fluctuation Hessians of the Hill
//! determinant come from the process too, or from `O`. The saddle Hessian is
//! always the true one. The C API is loaded at run time from the shared
//! library gpridge builds, so this crate links nothing from gpridge.
use std::borrow::Cow;
use std::collections::HashSet;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::Path;
use std::time::{Duration, Instant};

use libloading::{Library, Symbol};

use crate::error::SiError;
use crate::gpridge_abi;

/// How a Gaussian process chooses the rows of a refit.
///
/// `window` zero trains on every row. A positive window keeps the most recent
/// rows, which sit on and near the current orbit. `fixed_refits` appends later
/// rows at the first fit's hyperparameters and selects the Cholesky backend
/// that update needs. A library that cannot extend the posterior in place
/// falls back to a full fit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpTraining {
    pub window: usize,
    pub fixed_refits: bool,
}

use crate::pes::{symmetric_hessian, symmetric_mean, DirectionalProduct, Pes, PesDeriv, Phase};

#[path = "gpridge_directional.rs"]
mod gpridge_directional;
#[path = "gpridge_distances.rs"]
mod gpridge_distances;

use gpridge_distances::DistanceExpansion;

/// Whether the C API fits a second derivative. `gpr_model_train` takes
/// energies and gradients only (ABI 1.12), so a Hessian of the process is a
/// prediction nothing was fitted to and it has no posterior variance.
pub const TRAINS_SECOND_DERIVATIVES: bool = false;

/// Where the Hill fluctuation Hessians come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HillPolicy {
    /// The underlying surface supplies dense Hessians and exact directional products.
    True,
    /// The gpridge mean Hessian, after the fold's energies and gradients join the process.
    Gp,
}

/// How the model follows the rows the process learns.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RefitPolicy {
    /// `gpr_model_train` on every row each time rows are waiting. The only
    /// policy before this one existed, and the default.
    #[default]
    Cold,
    /// After the first (cold) fit each waiting row is judged, in order,
    /// against the posterior that holds the rows before it: the row is
    /// explained when its energy and every gradient component lie within
    /// `sigmas` posterior standard deviations of the posterior mean
    /// (`gpr_model_predict_batch_checked`, which changes nothing). An explained
    /// row is appended at the fitted hyperparameters by
    /// `gpr_model_append_fixed_checked`. A contradicted row, a posterior that
    /// cannot take an append (`GPR_ERR_UNSUPPORTED`, the HS-SVD posterior of
    /// the default model), or a row whose variance or posterior bar cannot be
    /// judged, refits cold on every row. The bar is `sigmas` times the square
    /// root of the variance; a product that is not finite does not accept the
    /// row. `sigmas` is the caller's: this crate keeps no floor.
    Judged { sigmas: f64 },
}

/// Counts the host reports beside the solver's own [`crate::CallCounter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpStats {
    pub true_energy_calls: u64,
    pub true_gradient_calls: u64,
    pub true_hessian_calls: u64,
    /// Dense posterior Hessian matrices.
    pub gp_hessians: u64,
    /// Successful products by phase (saddle, orbit, Hill, surrogate) and source
    /// (bare saddle, saddle plus posterior, physical surface).
    pub directional_products: [[u64; 3]; 4],
    /// Energies and gradients answered by the surrogate in `Phase::Surrogate`.
    pub gp_predictions: u64,
    pub fits: u64,
    /// Refits that appended rows at fixed hyperparameters (see
    /// [`GpTraining::fixed_refits`]); `fits` counts the full ones.
    pub fixed_appends: u64,
    pub observations: u64,
    /// Rows with a non-finite geometry, energy or gradient. They did not join
    /// the process, and their geometries stay unseen.
    pub rows_refused: u64,
    /// Rows appended at the fitted hyperparameters by
    /// `gpr_model_append_fixed_checked`.
    pub appends: u64,
    /// Appends gpridge refused on the live posterior (`GPR_ERR_UNSUPPORTED`);
    /// each ends in a cold fit.
    pub appends_refused: u64,
    /// Rows judged against the posterior before them.
    pub rows_judged: u64,
    /// Judged rows the posterior did not explain, or could not judge.
    pub rows_contradicted: u64,
}

/// Wall time the process spent in each kind of call, to say where a solve's
/// time goes: what is left of a round after these is the rate engine itself.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpTimers {
    /// `gpr_model_train`.
    pub fit: Duration,
    /// `gpr_model_predict_batch`, the mean energy and gradient.
    pub predict: Duration,
    /// `gpr_model_predict_batch_checked`, the posterior variances.
    pub variance: Duration,
    /// Hessians and Hessian products of the process, with the support query.
    pub curvature: Duration,
    /// The true surface: energies, gradients and products.
    pub oracle: Duration,
}

impl GpTimers {
    /// The time spent since `earlier`, a copy taken before.
    pub fn since(&self, earlier: &GpTimers) -> GpTimers {
        GpTimers {
            fit: self.fit.saturating_sub(earlier.fit),
            predict: self.predict.saturating_sub(earlier.predict),
            variance: self.variance.saturating_sub(earlier.variance),
            curvature: self.curvature.saturating_sub(earlier.curvature),
            oracle: self.oracle.saturating_sub(earlier.oracle),
        }
    }

    pub fn total(&self) -> Duration {
        self.fit + self.predict + self.variance + self.curvature + self.oracle
    }
}

/// Optional atomic metadata and fixed environment coordinates for periodic kernels.
#[derive(Debug, Clone, Default)]
pub struct GpAtomsSpec {
    pub atom_types: Vec<i32>,
    pub atomic_nrs: Vec<i32>,
    /// Fixed anchor coordinates appended to each mobile geometry (Bohr).
    pub fixed_tail: Vec<f64>,
}

/// `gpr_atoms_config_t` of `gpr/capi/gpridge_c.h` (ABI 1.12), field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct GprAtomsConfig {
    n_atoms_total: c_int,
    is_frozen: *const c_int,
    atom_types: *const c_int,
    atomic_nrs: *const c_int,
    positions: *const f64,
    actdist_fro: f64,
}

/// `gpr_model_config_t` of `gpr/capi/gpridge_c.h`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GprModelConfig {
    pub sigma2: f64,
    pub jitter_sigma2: f64,
    pub magn_sigma2: f64,
    pub const_sigma2: f64,
    pub prior_mu: f64,
    pub prior_nu: f64,
    pub prior_s2: f64,
    pub optim_alg: c_int,
    pub max_iter: c_int,
    pub tol_func: f64,
    pub tol_sol: f64,
    pub report_level: c_int,
    pub tp_hyperprior_a: f64,
    pub tp_hyperprior_b: f64,
    pub use_zbl_prior_mean: c_int,
    pub use_ff_prior_mean: c_int,
    /// Trailing ABI 1.18+ posterior solver field (`0=default, 1=HS-SVD, 2=Cholesky`).
    pub use_hssvd_backend: c_int,
}

impl GprModelConfig {
    /// Solve for the posterior by Cholesky. A process that fits all its rows again for
    /// every new one needs this: the default solver takes about twenty times longer per
    /// fit for the same Hessian.
    pub(crate) fn solve_by_cholesky(&mut self) {
        self.use_hssvd_backend = GPR_HSSVD_BACKEND_CHOLESKY;
    }
}

const GPR_MODEL_GP: c_int = 0;
const GPR_SUCCESS: c_int = 0;
/// gpr_status_t: feature absent from this build or this posterior.
const GPR_ERR_UNSUPPORTED: c_int = -10;
/// gpr_hssvd_backend_t: 0 keeps the library default (HS-SVD), 1 selects
/// HS-SVD, 2 selects the Cholesky posterior.
const GPR_HSSVD_BACKEND_CHOLESKY: c_int = 2;

fn validate_model_config(cfg: &GprModelConfig) -> Result<(), SiError> {
    let floats = [
        ("sigma2", cfg.sigma2),
        ("jitter_sigma2", cfg.jitter_sigma2),
        ("magn_sigma2", cfg.magn_sigma2),
        ("const_sigma2", cfg.const_sigma2),
        ("prior_mu", cfg.prior_mu),
        ("prior_nu", cfg.prior_nu),
        ("prior_s2", cfg.prior_s2),
        ("tol_func", cfg.tol_func),
        ("tol_sol", cfg.tol_sol),
        ("tp_hyperprior_a", cfg.tp_hyperprior_a),
        ("tp_hyperprior_b", cfg.tp_hyperprior_b),
    ];
    for (name, value) in floats {
        if !value.is_finite() {
            return Err(SiError::value(format!(
                "GprModelConfig.{name} must be finite, got {value}"
            )));
        }
    }
    if cfg.sigma2 <= 0.0
        || cfg.jitter_sigma2 < 0.0
        || cfg.magn_sigma2 < 0.0
        || cfg.const_sigma2 < 0.0
        || cfg.prior_nu < 0.0
        || cfg.prior_s2 < 0.0
        || cfg.tol_func < 0.0
        || cfg.tol_sol < 0.0
        || cfg.tp_hyperprior_a < 0.0
        || cfg.tp_hyperprior_b < 0.0
        || cfg.max_iter < 0
        || !(0..=2).contains(&cfg.use_hssvd_backend)
    {
        return Err(SiError::value(
            "GprModelConfig contains out-of-range parameter",
        ));
    }
    Ok(())
}

type AtomsCreate = unsafe extern "C" fn(*const GprAtomsConfig) -> *mut c_void;
type AtomsCreateSimple = unsafe extern "C" fn(c_int) -> *mut c_void;
type AtomsDestroy = unsafe extern "C" fn(*mut c_void);
type ModelCreate = unsafe extern "C" fn(c_int) -> *mut c_void;
type ModelDestroy = unsafe extern "C" fn(*mut c_void);
type ModelConfigDefaults = unsafe extern "C" fn() -> GprModelConfig;
type ModelInit = unsafe extern "C" fn(*mut c_void, *const GprModelConfig, *mut c_void) -> c_int;
type ModelTrain =
    unsafe extern "C" fn(*mut c_void, *const f64, *const f64, *const f64, c_int, c_int) -> c_int;
type ModelTrainChecked = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    c_int,
    c_int,
) -> c_int;
type ModelPredictHessian = unsafe extern "C" fn(*mut c_void, *const f64, *mut f64, c_int) -> c_int;
type ModelSetHssvdBackend = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type ModelAppendFixedChecked = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    c_int,
    c_int,
) -> c_int;
type ModelPredictHessianActionChecked = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    *const f64,
    usize,
    *mut f64,
    usize,
    c_int,
) -> c_int;
type ModelPredictionSupportedChecked =
    unsafe extern "C" fn(*mut c_void, *const f64, usize, c_int, *mut c_int) -> c_int;
type ModelPredictVarianceChecked =
    unsafe extern "C" fn(*mut c_void, *const f64, usize, *mut f64, *mut f64, usize, c_int) -> c_int;
type ModelPredictBatch = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut f64,
    c_int,
    c_int,
) -> c_int;
type ModelPredictBatchChecked = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *mut f64,
    usize,
    c_int,
    c_int,
) -> c_int;
type ModelNObservations = unsafe extern "C" fn(*mut c_void) -> c_int;
type LastError = unsafe extern "C" fn() -> *const c_char;
type ModelMeanHessianBatchChecked = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const f64,
    usize,
    c_int,
    c_int,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *mut c_void,
) -> c_int;
type ModelHessianTraceVarianceChecked = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const f64,
    usize,
    c_int,
    c_int,
    *const f64,
    usize,
    *mut f64,
    usize,
    *mut c_void,
) -> c_int;
type ModelPosteriorCovarianceBatchChecked = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const f64,
    usize,
    c_int,
    c_int,
    *mut f64,
    usize,
    *mut c_void,
) -> c_int;
type BackendName = unsafe extern "C" fn(c_int) -> *const c_char;
type MpiInitialized = unsafe extern "C" fn() -> c_int;
type MpiWorldRank = unsafe extern "C" fn() -> c_int;
type MpiWorldSize = unsafe extern "C" fn() -> c_int;
type OmpMaxThreads = unsafe extern "C" fn() -> c_int;

/// Runtime OpenMP / MPI / linear-algebra backend capabilities reported by a
/// loaded `libgpridge` shared library (ABI 1.20+).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GprRuntimeInfo {
    pub mpi_initialized: bool,
    pub mpi_world_rank: i32,
    pub mpi_world_size: i32,
    pub omp_max_threads: i32,
    pub default_backend: String,
    pub has_batch_hessian: bool,
    pub has_trace_variance: bool,
}

/// The calls of [`RefitPolicy::Judged`], looked up when the policy is chosen.
#[derive(Clone, Copy)]
struct JudgeApi {
    predict_batch_checked: ModelPredictBatchChecked,
    append_fixed_checked: ModelAppendFixedChecked,
    n_observations: ModelNObservations,
}

unsafe fn sym<T: Copy>(lib: &Library, name: &[u8]) -> Result<T, SiError> {
    let s: Symbol<T> = lib
        .get(name)
        .map_err(|e| SiError::runtime(format!("{}: {e}", String::from_utf8_lossy(name))))?;
    Ok(*s)
}

struct Capi {
    _lib: Library,
    atoms_create: Option<AtomsCreate>,
    atoms_create_simple: AtomsCreateSimple,
    atoms_destroy: AtomsDestroy,
    model_create: ModelCreate,
    model_destroy: ModelDestroy,
    model_config_defaults: ModelConfigDefaults,
    model_init: ModelInit,
    model_train: ModelTrain,
    /// Checked train with buffer lengths. Absent libraries keep `model_train`.
    model_train_checked: Option<ModelTrainChecked>,
    /// ABI 1.13; absent from older libraries, which then refit in full.
    model_append_fixed_checked: Option<ModelAppendFixedChecked>,
    /// ABI 1.18, taking a gpr_hssvd_backend_t; the dense Cholesky backend
    /// is the one fixed appends extend.
    model_set_hssvd_backend: Option<ModelSetHssvdBackend>,
    model_predict_hessian: ModelPredictHessian,
    model_predict_hessian_action_checked: ModelPredictHessianActionChecked,
    model_prediction_supported_checked: ModelPredictionSupportedChecked,
    model_predict_variance_checked: Option<ModelPredictVarianceChecked>,
    #[cfg_attr(not(test), allow(dead_code))]
    model_predict_batch: ModelPredictBatch,
    model_predict_batch_checked: ModelPredictBatchChecked,
    model_mean_hessian_batch_checked: Option<ModelMeanHessianBatchChecked>,
    model_hessian_trace_variance_checked: Option<ModelHessianTraceVarianceChecked>,
    /// ABI 1.27; without it the rate-directed acquisition is refused.
    model_posterior_covariance_batch_checked: Option<ModelPosteriorCovarianceBatchChecked>,
    backend_name: Option<BackendName>,
    mpi_initialized: Option<MpiInitialized>,
    mpi_world_rank: Option<MpiWorldRank>,
    mpi_world_size: Option<MpiWorldSize>,
    omp_max_threads: Option<OmpMaxThreads>,
    judge: Option<JudgeApi>,
    last_error: LastError,
}

impl Capi {
    fn open(path: &Path) -> Result<Self, SiError> {
        let lib = gpridge_abi::open(path, gpridge_abi::Uses::Model)?;
        unsafe {
            let last_error: LastError = sym(&lib, b"gpr_last_error\0")?;
            Ok(Self {
                atoms_create: sym(&lib, b"gpr_atoms_create\0").ok(),
                atoms_create_simple: sym(&lib, b"gpr_atoms_create_simple\0")?,
                atoms_destroy: sym(&lib, b"gpr_atoms_destroy\0")?,
                model_create: sym(&lib, b"gpr_model_create\0")?,
                model_destroy: sym(&lib, b"gpr_model_destroy\0")?,
                model_config_defaults: sym(&lib, b"gpr_model_config_defaults\0")?,
                model_init: sym(&lib, b"gpr_model_init\0")?,
                model_train: sym(&lib, b"gpr_model_train\0")?,
                model_train_checked: sym(&lib, b"gpr_model_train_checked\0").ok(),
                model_append_fixed_checked: sym(&lib, b"gpr_model_append_fixed_checked\0").ok(),
                model_set_hssvd_backend: sym(&lib, b"gpr_model_set_hssvd_backend\0").ok(),
                model_predict_hessian: sym(&lib, b"gpr_model_predict_hessian\0")?,
                model_predict_hessian_action_checked: sym(
                    &lib,
                    b"gpr_model_predict_hessian_action_checked\0",
                )?,
                model_prediction_supported_checked: sym(
                    &lib,
                    b"gpr_model_prediction_supported_checked\0",
                )?,
                model_predict_variance_checked: sym(&lib, b"gpr_model_predict_variance_checked\0")
                    .ok(),
                model_predict_batch: sym(&lib, b"gpr_model_predict_batch\0")?,
                model_predict_batch_checked: sym(&lib, b"gpr_model_predict_batch_checked\0")?,
                model_mean_hessian_batch_checked: sym(
                    &lib,
                    b"gpr_model_mean_hessian_batch_checked\0",
                )
                .ok(),
                model_hessian_trace_variance_checked: sym(
                    &lib,
                    b"gpr_model_hessian_trace_variance_checked\0",
                )
                .ok(),
                model_posterior_covariance_batch_checked: sym(
                    &lib,
                    b"gpr_model_posterior_covariance_batch_checked\0",
                )
                .ok(),
                backend_name: sym(&lib, b"gpr_backend_name\0").ok(),
                mpi_initialized: sym(&lib, b"gpr_mpi_initialized\0").ok(),
                mpi_world_rank: sym(&lib, b"gpr_mpi_world_rank\0").ok(),
                mpi_world_size: sym(&lib, b"gpr_mpi_world_size\0").ok(),
                omp_max_threads: sym(&lib, b"gpr_omp_max_threads\0").ok(),
                judge: None,
                last_error,
                _lib: lib,
            })
        }
    }

    /// Look up the calls of the judged policy, which every library that `open`
    /// accepts has.
    fn enable_judging(&mut self) -> Result<(), SiError> {
        if self.judge.is_some() {
            return Ok(());
        }
        unsafe {
            self.judge = Some(JudgeApi {
                predict_batch_checked: sym(&self._lib, b"gpr_model_predict_batch_checked\0")?,
                append_fixed_checked: sym(&self._lib, b"gpr_model_append_fixed_checked\0")?,
                n_observations: sym(&self._lib, b"gpr_model_n_observations\0")?,
            });
        }
        Ok(())
    }

    fn error(&self) -> String {
        let p = unsafe { (self.last_error)() };
        if p.is_null() {
            return "gpridge: no message".to_string();
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Quadratic expansion at a reference point that the process learns the residual
/// of. The gradient is zero at a saddle and not at a crossing point.
struct SaddleQuadratic {
    x: Vec<f64>,
    e: f64,
    g: Vec<f64>,
    h: Vec<f64>,
    /// The same expansion in the distances of the atoms, in place of the one in
    /// their coordinates.
    distances: Option<DistanceExpansion>,
}

impl SaddleQuadratic {
    /// The expansion at a stationary `x`. Only the symmetric part of `h` is
    /// kept: the energy `½ dxᵀ H dx` and the gradient `H dx` are derivatives
    /// of one another for a symmetric `H` alone. A symmetric `h` comes back
    /// unchanged to the bit, and a mean that would overflow is formed so that
    /// it does not ([`symmetric_mean`]). An entry whose symmetric part is not
    /// finite refuses the expansion; none is built from it.
    fn new(x: &[f64], e: f64, h: &[f64]) -> Result<Self, SiError> {
        let d = x.len();
        let mut symmetric = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                symmetric[i * d + j] = symmetric_mean(h[i * d + j], h[j * d + i])?;
            }
        }
        Ok(Self {
            x: x.to_vec(),
            e,
            g: vec![0.0; d],
            h: symmetric,
            distances: None,
        })
    }

    /// Row-major second derivatives at `x`.
    fn hessian(&self, x: &[f64]) -> Cow<'_, [f64]> {
        match &self.distances {
            Some(distances) => distances.hessian(x).into(),
            None => self.h.as_slice().into(),
        }
    }

    fn energy_gradient(&self, x: &[f64]) -> (f64, Vec<f64>) {
        if let Some(distances) = &self.distances {
            let (energy, gradient) = distances.energy_gradient(x);
            return (self.e + energy, gradient);
        }
        let d = self.x.len();
        let dx: Vec<f64> = (0..d).map(|a| x[a] - self.x[a]).collect();
        let mut hdx = vec![0.0; d];
        for a in 0..d {
            let row = &self.h[a * d..(a + 1) * d];
            hdx[a] = row.iter().zip(&dx).map(|(h, s)| h * s).sum();
        }
        let e = self.e
            + self.g.iter().zip(&dx).map(|(g, s)| g * s).sum::<f64>()
            + 0.5 * dx.iter().zip(&hdx).map(|(s, t)| s * t).sum::<f64>();
        let g: Vec<f64> = (0..d).map(|a| self.g[a] + hdx[a]).collect();
        (e, g)
    }
}

type FullGradientHook<O> = Box<dyn FnMut(&mut O, &[f64]) -> Result<Vec<f64>, SiError> + Send>;

struct GpInitSpec<'a> {
    x_ts: &'a [f64],
    e_ts: f64,
    g_ts: &'a [f64],
    h_ts: Option<&'a [f64]>,
    policy: HillPolicy,
    fixed_tail: Vec<f64>,
    gp_dof: usize,
    training: GpTraining,
}

/// The true surface for values and gradients, gpridge for curvature.
pub struct GpCurvaturePes<O: Pes> {
    oracle: O,
    capi: Capi,
    atoms: *mut c_void,
    model: *mut c_void,
    n_dof: usize,
    gp_dof: usize,
    fixed_tail: Vec<f64>,
    has_saddle_hessian: bool,
    policy: HillPolicy,
    /// Orbit-phase Hessians come from the surface instead of the process.
    orbit_from_surface: bool,
    refit: RefitPolicy,
    phase: Phase,
    saddle: SaddleQuadratic,
    /// Rows the model holds; the rows after them are waiting.
    held: usize,
    training_window: usize,
    fixed_refits: bool,
    rows_x: Vec<f64>,
    rows_e: Vec<f64>,
    rows_g: Vec<f64>,
    seen: HashSet<Vec<u64>>,
    /// Non-finite rows since the last fit reported them.
    refused: u64,
    stale: bool,
    freeze_learning: bool,
    full_gradient_hook: Option<FullGradientHook<O>>,
    /// Rows the fitted process is conditioned on; zero before the first fit.
    fitted_rows: usize,
    pub stats: GpStats,
    pub timers: GpTimers,
}

pub(super) fn checked_c_int(value: usize, label: &str) -> Result<c_int, SiError> {
    c_int::try_from(value)
        .map_err(|_| SiError::value(format!("{label} ({value}) exceeds c_int::MAX")))
}

fn build_atoms_handle(
    capi: &Capi,
    n_atoms_total: usize,
    spec: Option<&GpAtomsSpec>,
) -> Result<*mut c_void, SiError> {
    let n_atoms_c = checked_c_int(n_atoms_total, "n_atoms_total")?;
    match spec {
        None => {
            let atoms = unsafe { (capi.atoms_create_simple)(n_atoms_c) };
            if atoms.is_null() {
                Err(SiError::runtime(capi.error()))
            } else {
                Ok(atoms)
            }
        }
        Some(spec) => {
            if spec.atom_types.len() != n_atoms_total || spec.atomic_nrs.len() != n_atoms_total {
                return Err(SiError::value("GpAtomsSpec atom count mismatch"));
            }
            let create = capi.atoms_create.ok_or_else(|| {
                SiError::runtime("gpr_atoms_create is absent from this gpridge library")
            })?;
            let is_frozen = vec![0; n_atoms_total];
            let cfg = GprAtomsConfig {
                n_atoms_total: n_atoms_c,
                is_frozen: is_frozen.as_ptr(),
                atom_types: spec.atom_types.as_ptr(),
                atomic_nrs: spec.atomic_nrs.as_ptr(),
                positions: std::ptr::null(),
                actdist_fro: 0.0,
            };
            let atoms = unsafe { create(&cfg) };
            if atoms.is_null() {
                Err(SiError::runtime(capi.error()))
            } else {
                Ok(atoms)
            }
        }
    }
}

/// One refusal for a negative or non-finite predictive variance, shared by
/// the batch call and the single-geometry call. The point call checks the
/// full `gp_dof` gradient, including the fixed tail.
fn refuse_unusable_predictive_variance<'a>(
    values: impl IntoIterator<Item = &'a f64>,
) -> Result<(), SiError> {
    if values
        .into_iter()
        .any(|v| !crate::pes::predictive_variance_is_usable(*v))
    {
        return Err(SiError::runtime(
            "predict_variance: gpridge returned a negative or non-finite variance",
        ));
    }
    Ok(())
}

/// Geometries for `gpr_model_predict_batch_checked`: each mobile row followed
/// by `fixed_tail`, with the degree of freedom equal to `gp_dof`.
fn variance_query(
    xs: &[f64],
    n: usize,
    n_dof: usize,
    gp_dof: usize,
    fixed_tail: &[f64],
) -> Result<(Vec<f64>, usize), SiError> {
    let tail = fixed_tail.len();
    let summed = n_dof
        .checked_add(tail)
        .ok_or_else(|| SiError::value("predict_variance: gp_dof overflowed"))?;
    if summed != gp_dof {
        return Err(SiError::value(
            "predict_variance: gp_dof is not n_dof plus fixed_tail",
        ));
    }
    let mobile = n
        .checked_mul(n_dof)
        .ok_or_else(|| SiError::value("predict_variance: geometry batch length"))?;
    if xs.len() != mobile {
        return Err(SiError::value("predict_variance: geometry batch length"));
    }
    let full = n
        .checked_mul(gp_dof)
        .ok_or_else(|| SiError::value("predict_variance: gradient batch length overflowed"))?;
    let mut packed = Vec::with_capacity(full);
    if tail == 0 {
        packed.extend_from_slice(xs);
    } else {
        for i in 0..n {
            let start = i * n_dof;
            packed.extend_from_slice(&xs[start..start + n_dof]);
            packed.extend_from_slice(fixed_tail);
        }
    }
    Ok((packed, gp_dof))
}

/// Why one energy or gradient component was not accepted.
///
/// Both refusals refit the row cold. [`JudgedRefusal::Unjudgeable`] is a bar,
/// a variance, or a residual that is not a finite number the comparison can
/// use. [`JudgedRefusal::Contradicted`] is a finite residual outside a finite
/// bar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JudgedRefusal {
    Contradicted,
    Unjudgeable,
}

/// Whether `target` lies within `sigmas` posterior standard deviations of
/// `mean`.
///
/// `Ok(())` is the only acceptance: the residual and the bar are finite and
/// the residual lies inside the bar. The bar is `sigmas * variance.sqrt()`.
/// Finite inputs can overflow that product to infinity, and a finite residual
/// compared with infinity passes, so a bar that is not finite (infinity or
/// NaN, from that overflow or from a non-finite input) is
/// [`JudgedRefusal::Unjudgeable`]. The row then refits cold. A variance that
/// is negative or not finite, or a residual that is not finite, cannot be
/// judged either: `infinity <= infinity` is true, so those inputs are refused
/// before the comparison. A finite residual outside a finite bar is
/// [`JudgedRefusal::Contradicted`] and refits cold the same way.
fn judged_component(
    target: f64,
    mean: f64,
    variance: f64,
    sigmas: f64,
) -> Result<(), JudgedRefusal> {
    let gap = (target - mean).abs();
    if !(variance.is_finite() && variance >= 0.0 && gap.is_finite()) {
        return Err(JudgedRefusal::Unjudgeable);
    }
    let bar = sigmas * variance.sqrt();
    if !bar.is_finite() {
        return Err(JudgedRefusal::Unjudgeable);
    }
    if gap <= bar {
        Ok(())
    } else {
        Err(JudgedRefusal::Contradicted)
    }
}

impl<O: Pes> GpCurvaturePes<O> {
    /// `capi` is the gpridge shared library with the C API. `x_ts`, `e_ts`,
    /// `h_ts` are the true saddle, whose gradient is taken as zero.
    pub fn new(
        oracle: O,
        capi: &Path,
        x_ts: &[f64],
        e_ts: f64,
        h_ts: &[f64],
        policy: HillPolicy,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        Self::new_with_training(
            oracle,
            capi,
            x_ts,
            e_ts,
            h_ts,
            policy,
            GpTraining::default(),
            config,
        )
    }

    /// [`Self::new`] with the refit window and the fixed-hyperparameter update.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_training(
        oracle: O,
        capi: &Path,
        x_ts: &[f64],
        e_ts: f64,
        h_ts: &[f64],
        policy: HillPolicy,
        training: GpTraining,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        let g_ts = vec![0.0; x_ts.len()];
        Self::new_with_gradient_trained(
            oracle, capi, x_ts, e_ts, &g_ts, h_ts, policy, training, config,
        )
    }

    /// Like [`Self::new`] at a point with the gradient `g_ts`, such as a crossing
    /// point of two surfaces.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_gradient(
        oracle: O,
        capi: &Path,
        x_ts: &[f64],
        e_ts: f64,
        g_ts: &[f64],
        h_ts: &[f64],
        policy: HillPolicy,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        Self::new_with_gradient_trained(
            oracle,
            capi,
            x_ts,
            e_ts,
            g_ts,
            h_ts,
            policy,
            GpTraining::default(),
            config,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_gradient_trained(
        oracle: O,
        capi: &Path,
        x_ts: &[f64],
        e_ts: f64,
        g_ts: &[f64],
        h_ts: &[f64],
        policy: HillPolicy,
        training: GpTraining,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        let n_dof = x_ts.len();
        if n_dof == 0
            || !n_dof.is_multiple_of(3)
            || g_ts.len() != n_dof
            || n_dof.checked_mul(n_dof) != Some(h_ts.len())
        {
            return Err(SiError::value(
                "saddle: n_dof must be 3 n_atoms, g_ts n_dof and h_ts n_dof^2",
            ));
        }
        symmetric_hessian(h_ts, n_dof)
            .map_err(|error| SiError::value(format!("saddle_hessian: {error}")))?;
        let capi = Capi::open(capi)?;
        let atoms = build_atoms_handle(&capi, n_dof / 3, None)?;
        let init = GpInitSpec {
            x_ts,
            e_ts,
            g_ts,
            h_ts: Some(h_ts),
            policy,
            fixed_tail: Vec::new(),
            gp_dof: n_dof,
            training,
        };
        Self::finish_init(oracle, capi, atoms, init, config)
    }

    /// No dense saddle Hessian. The prior quadratic is zero at `(x_ts, e_ts)`
    /// and curvature comes from `Pes::directional`.
    pub fn without_saddle_hessian(
        oracle: O,
        capi: &Path,
        x_ts: &[f64],
        e_ts: f64,
        spec: &GpAtomsSpec,
        policy: HillPolicy,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        let n_dof = x_ts.len();
        if n_dof == 0 || !n_dof.is_multiple_of(3) || !spec.fixed_tail.len().is_multiple_of(3) {
            return Err(SiError::value(
                "saddle and fixed tail must be positive multiples of 3",
            ));
        }
        if spec.fixed_tail.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value("fixed tail contains non-finite coordinates"));
        }
        let gp_dof = n_dof
            .checked_add(spec.fixed_tail.len())
            .ok_or_else(|| SiError::value("gp_dof overflowed"))?;
        let capi = Capi::open(capi)?;
        let atoms = build_atoms_handle(&capi, gp_dof / 3, Some(spec))?;
        let init = GpInitSpec {
            x_ts,
            e_ts,
            g_ts: &vec![0.0; n_dof],
            h_ts: None,
            policy,
            fixed_tail: spec.fixed_tail.clone(),
            gp_dof,
            training: GpTraining::default(),
        };
        Self::finish_init(oracle, capi, atoms, init, config)
    }

    fn finish_init(
        oracle: O,
        capi: Capi,
        atoms: *mut c_void,
        init: GpInitSpec<'_>,
        config: impl FnOnce(&mut GprModelConfig),
    ) -> Result<Self, SiError> {
        let n_dof = init.x_ts.len();
        if let Err(err) = checked_c_int(init.gp_dof, "gp_dof") {
            unsafe { (capi.atoms_destroy)(atoms) };
            return Err(err);
        }
        if init.x_ts.iter().any(|v| !v.is_finite()) || !init.e_ts.is_finite() {
            unsafe { (capi.atoms_destroy)(atoms) };
            return Err(SiError::value(
                "saddle reference contains non-finite values",
            ));
        }
        if init.g_ts.iter().any(|v| !v.is_finite()) {
            unsafe { (capi.atoms_destroy)(atoms) };
            return Err(SiError::value(
                "the reference gradient contains non-finite entries",
            ));
        }
        if let Some(h) = init.h_ts {
            if h.iter().any(|v| !v.is_finite()) {
                unsafe { (capi.atoms_destroy)(atoms) };
                return Err(SiError::value("saddle Hessian contains non-finite entries"));
            }
        }
        let model = unsafe { (capi.model_create)(GPR_MODEL_GP) };
        if model.is_null() {
            unsafe { (capi.atoms_destroy)(atoms) };
            return Err(SiError::runtime(capi.error()));
        }
        let mut cfg = unsafe { (capi.model_config_defaults)() };
        config(&mut cfg);
        if let Err(err) = validate_model_config(&cfg) {
            unsafe {
                (capi.model_destroy)(model);
                (capi.atoms_destroy)(atoms);
            }
            return Err(err);
        }
        let mut rc = unsafe { (capi.model_init)(model, &cfg, atoms) };
        // Fixed refits extend a dense Cholesky factor, which the HS-SVD
        // backend does not keep. A library without the switch keeps its
        // default and falls back to full fits.
        if let (GPR_SUCCESS, true, Some(set)) =
            (rc, init.training.fixed_refits, capi.model_set_hssvd_backend)
        {
            rc = unsafe { set(model, GPR_HSSVD_BACKEND_CHOLESKY) };
        }
        if rc != GPR_SUCCESS {
            let msg = capi.error();
            unsafe {
                (capi.model_destroy)(model);
                (capi.atoms_destroy)(atoms);
            }
            return Err(SiError::runtime(msg));
        }
        let has_saddle_hessian = init.h_ts.is_some();
        let mut saddle = match init.h_ts {
            Some(h) => match SaddleQuadratic::new(init.x_ts, init.e_ts, h) {
                Ok(saddle) => saddle,
                Err(err) => {
                    unsafe {
                        (capi.model_destroy)(model);
                        (capi.atoms_destroy)(atoms);
                    }
                    return Err(err);
                }
            },
            None => SaddleQuadratic {
                x: init.x_ts.to_vec(),
                e: init.e_ts,
                g: vec![0.0; n_dof],
                h: vec![0.0; n_dof * n_dof],
                distances: None,
            },
        };
        saddle.g = init.g_ts.to_vec();
        Ok(Self {
            oracle,
            capi,
            atoms,
            model,
            n_dof,
            gp_dof: init.gp_dof,
            fixed_tail: init.fixed_tail,
            has_saddle_hessian,
            policy: init.policy,
            orbit_from_surface: false,
            refit: RefitPolicy::Cold,
            phase: Phase::Saddle,
            saddle,
            held: 0,
            training_window: init.training.window,
            fixed_refits: init.training.fixed_refits,
            rows_x: Vec::new(),
            rows_e: Vec::new(),
            rows_g: Vec::new(),
            seen: HashSet::new(),
            refused: 0,
            stale: false,
            freeze_learning: false,
            full_gradient_hook: None,
            fitted_rows: 0,
            stats: GpStats::default(),
            timers: GpTimers::default(),
        })
    }

    /// Choose how the model follows new rows. [`RefitPolicy::Judged`] is an
    /// error when `sigmas` is not a positive finite number, or when the loaded
    /// gpridge lacks the calls it needs.
    pub fn with_refit_policy(mut self, policy: RefitPolicy) -> Result<Self, SiError> {
        if let RefitPolicy::Judged { sigmas } = policy {
            if !(sigmas.is_finite() && sigmas > 0.0) {
                return Err(SiError::value(
                    "RefitPolicy::Judged: sigmas must be positive and finite",
                ));
            }
            self.capi.enable_judging()?;
            // Judged refits append to a dense Cholesky factor; switch away from
            // the default HS-SVD backend so `gpr_model_append_fixed_checked` is supported.
            if let Some(set) = self.capi.model_set_hssvd_backend {
                let rc = unsafe { set(self.model, GPR_HSSVD_BACKEND_CHOLESKY) };
                if rc != GPR_SUCCESS {
                    return Err(SiError::runtime(format!(
                        "gpr_model_set_hssvd_backend(Cholesky): {}",
                        self.capi.error()
                    )));
                }
            }
        }
        self.refit = policy;
        Ok(self)
    }

    /// Learn the residual of a second-order expansion in the distances of the atoms
    /// instead of their coordinates. The surface is a free molecule in Cartesian
    /// coordinates with a Hessian at the reference, and has learned no point yet.
    /// Refused for a flat reference, whose distances do not fix it to first order.
    pub fn with_distance_expansion(mut self) -> Result<Self, SiError> {
        if !(self.rows_e.is_empty() && self.has_saddle_hessian && self.fixed_tail.is_empty()) {
            return Err(SiError::value(
                "an expansion in distances needs a free molecule with a Hessian and no points",
            ));
        }
        self.saddle.distances = Some(DistanceExpansion::new(&self.saddle)?);
        Ok(self)
    }

    pub fn refit_policy(&self) -> RefitPolicy {
        self.refit
    }

    pub fn policy(&self) -> HillPolicy {
        self.policy
    }

    /// Take the orbit Newton Jacobian from the surface's own Hessian
    /// products. The process still learns every orbit gradient, so it can
    /// supply the fluctuation Hessians under [`HillPolicy::Gp`].
    pub fn set_orbit_curvature_from_surface(&mut self, from_surface: bool) {
        self.orbit_from_surface = from_surface;
    }

    /// The saddle spectrum sets the saddle partition function in the rate,
    /// and the measured saddle Hessian is exact there. Once the process
    /// holds observations its posterior adds a correction at the saddle too,
    /// so saddle-phase products come from the surface, which a caller with
    /// the saddle Hessian answers without a surface call.
    fn curvature_from_surface(&self) -> bool {
        match self.phase {
            Phase::Hill => self.policy == HillPolicy::True,
            Phase::Orbit => self.orbit_from_surface,
            Phase::Saddle => true,
            Phase::Surrogate => false,
        }
    }

    pub fn oracle(&mut self) -> &mut O {
        &mut self.oracle
    }

    /// Major and minor version of the C ABI, from the library that is loaded.
    pub fn abi_version(&self) -> Result<(i32, i32), SiError> {
        let (mut major, mut minor) = (0, 0);
        unsafe {
            let version: unsafe extern "C" fn(*mut c_int, *mut c_int) =
                sym(&self.capi._lib, b"gpr_abi_version\0")?;
            version(&mut major, &mut minor);
        }
        Ok((major, minor))
    }

    /// Whether the true surface answers a directional second derivative.
    pub fn oracle_has_directional_second_derivative(&self) -> bool {
        self.oracle.has_directional_second_derivative()
    }

    pub fn set_freeze_learning(&mut self, freeze: bool) {
        self.freeze_learning = freeze;
    }

    pub fn set_full_gradient_hook<F>(&mut self, hook: F)
    where
        F: FnMut(&mut O, &[f64]) -> Result<Vec<f64>, SiError> + Send + 'static,
    {
        self.full_gradient_hook = Some(Box::new(hook));
    }

    /// True energies and gradients known from elsewhere (an earlier run's
    /// batches) join the fit as if the oracle had just answered them.
    pub fn learn_points(&mut self, xs: &[f64], n: usize, energy: &[f64], gradient: &[f64]) {
        self.try_learn(xs, n, energy, gradient)
            .unwrap_or_else(|err| panic!("GpCurvaturePes::learn_points: {err}"));
    }

    pub fn n_dof(&self) -> usize {
        self.n_dof
    }

    /// True energies and gradients at `n` geometries, answered by the
    /// oracle and folded into the fit. A non-finite coordinate or answer is
    /// refused before any row is stored.
    pub fn acquire(&mut self, xs: &[f64], n: usize) -> Result<(), SiError> {
        let d = self.n_dof;
        if xs.len() != n * d {
            return Err(SiError::value("acquire: geometry batch length"));
        }
        if xs.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime("acquire: a geometry is not finite"));
        }
        let started = Instant::now();
        let got = self.oracle.try_evaluate(xs, n, d, 1)?;
        self.timers.oracle += started.elapsed();
        self.stats.true_energy_calls += n as u64;
        self.stats.true_gradient_calls += n as u64;
        let gradient = got
            .gradient
            .ok_or_else(|| SiError::runtime("acquire: the true surface returned no gradient"))?;
        if got.energy.len() != n || gradient.len() != n * d {
            return Err(SiError::value(
                "acquire: the true batch does not match the request",
            ));
        }
        if got.energy.iter().chain(&gradient).any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "acquire: the true surface answered a non-finite value",
            ));
        }
        self.try_learn(xs, n, &got.energy, &gradient)?;
        Ok(())
    }

    /// Posterior variances of the energy (`n`) and of every mobile gradient
    /// component (`n * n_dof`) of the process that learnt the residual of the
    /// saddle quadratic, in the units of the training targets. The quadratic
    /// itself carries no uncertainty. The checked batch call sees `gp_dof`,
    /// each geometry followed by the fixed tail.
    pub fn predict_variance(
        &mut self,
        xs: &[f64],
        n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let d = self.n_dof;
        let (packed, dof) = variance_query(xs, n, d, self.gp_dof, &self.fixed_tail)?;
        if packed.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "predict_variance: a geometry is not finite",
            ));
        }
        if self.rows_e.is_empty() {
            return Err(SiError::runtime(
                "predict_variance: the process has no observations",
            ));
        }
        self.fit()?;
        let full = packed.len();
        let mut energy = vec![0.0; n];
        let mut gradient_full = vec![0.0; full];
        let mut mean_e = vec![0.0; n];
        let mut mean_g = vec![0.0; full];
        let n_c = checked_c_int(n, "n")?;
        let dof_c = checked_c_int(dof, "gp_dof")?;
        let started = Instant::now();
        let rc = unsafe {
            (self.capi.model_predict_batch_checked)(
                self.model,
                packed.as_ptr(),
                packed.len(),
                mean_e.as_mut_ptr(),
                mean_e.len(),
                mean_g.as_mut_ptr(),
                mean_g.len(),
                energy.as_mut_ptr(),
                energy.len(),
                gradient_full.as_mut_ptr(),
                gradient_full.len(),
                n_c,
                dof_c,
            )
        };
        self.timers.variance += started.elapsed();
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_predict_batch_checked: {}",
                self.capi.error()
            )));
        }
        refuse_unusable_predictive_variance(energy.iter().chain(&gradient_full))?;
        let gradient = if dof == d {
            gradient_full
        } else {
            let mut mobile = Vec::with_capacity(xs.len());
            for i in 0..n {
                mobile.extend_from_slice(&gradient_full[i * dof..i * dof + d]);
            }
            mobile
        };
        Ok((energy, gradient))
    }

    /// Joint latent posterior covariance of the residual energy and its
    /// mobile gradient at `n` geometries, from
    /// `gpr_model_posterior_covariance_batch_checked` (ABI 1.27).
    ///
    /// Row-major, order `n * (1 + n_dof)`: the energy of geometry `b` is
    /// channel `b`, and gradient component `c` of geometry `b` is channel
    /// `(1 + c) * n + b`. It carries no observation noise and no calibration,
    /// so its diagonal is not what [`Self::predict_variance`] returns.
    pub fn posterior_covariance(&mut self, xs: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
        let d = self.n_dof;
        let (packed, dof) = variance_query(xs, n, d, self.gp_dof, &self.fixed_tail)?;
        if packed.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "posterior_covariance: a geometry is not finite",
            ));
        }
        if self.rows_e.is_empty() {
            return Err(SiError::runtime(
                "posterior_covariance: the process has no observations",
            ));
        }
        self.fit()?;
        let covariance_fn = self
            .capi
            .model_posterior_covariance_batch_checked
            .ok_or_else(|| {
                SiError::runtime(
                    "gpr_model_posterior_covariance_batch_checked is absent from this gpridge library",
                )
            })?;
        let full_order = n
            .checked_mul(dof + 1)
            .ok_or_else(|| SiError::value("posterior_covariance: order overflowed"))?;
        let cells = full_order
            .checked_mul(full_order)
            .ok_or_else(|| SiError::value("posterior_covariance: order overflowed"))?;
        let mut full = vec![0.0; cells];
        let n_c = checked_c_int(n, "n")?;
        let dof_c = checked_c_int(dof, "gp_dof")?;
        let started = Instant::now();
        let rc = unsafe {
            covariance_fn(
                self.model,
                std::ptr::null(),
                packed.as_ptr(),
                packed.len(),
                n_c,
                dof_c,
                full.as_mut_ptr(),
                full.len(),
                std::ptr::null_mut(),
            )
        };
        self.timers.variance += started.elapsed();
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_posterior_covariance_batch_checked: {}",
                self.capi.error()
            )));
        }
        if full.iter().any(|v| !v.is_finite()) {
            return Err(SiError::runtime(
                "posterior_covariance: gpridge returned a non-finite covariance",
            ));
        }
        if dof == d {
            return Ok(full);
        }
        // The mobile channels are the leading ones in this order.
        let order = n * (d + 1);
        let mut mobile = Vec::with_capacity(order * order);
        for i in 0..order {
            mobile.extend_from_slice(&full[i * full_order..i * full_order + order]);
        }
        Ok(mobile)
    }

    /// Residual targets of every new geometry join the training rows.
    ///
    /// A row whose geometry, energy or gradient is not finite joins nothing
    /// and its geometry is not marked seen, so the same geometry can be
    /// learned again with corrected values. The next fit reports the refusal.
    /// A fixed tail still asks the full-gradient hook; a hook that fails is
    /// an error, and a non-finite answer is the same refusal.
    fn try_learn(
        &mut self,
        xs: &[f64],
        n: usize,
        energy: &[f64],
        gradient: &[f64],
    ) -> Result<(), SiError> {
        if self.freeze_learning {
            return Ok(());
        }
        let d = self.n_dof;
        if xs.len() != n * d || energy.len() != n || gradient.len() != n * d {
            return Err(SiError::value("learn dimension mismatch"));
        }
        if self.gp_dof == d {
            for i in 0..n {
                let x = &xs[i * d..(i + 1) * d];
                let key: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
                if self.seen.contains(&key) {
                    continue;
                }
                let (e_q, g_q) = self.saddle.energy_gradient(x);
                let e_row = energy[i] - e_q;
                let g_row: Vec<f64> = (0..d).map(|a| gradient[i * d + a] - g_q[a]).collect();
                if !(x.iter().all(|v| v.is_finite())
                    && e_row.is_finite()
                    && g_row.iter().all(|v| v.is_finite()))
                {
                    self.refused += 1;
                    self.stats.rows_refused += 1;
                    continue;
                }
                self.seen.insert(key);
                self.rows_x.extend_from_slice(x);
                self.rows_e.push(e_row);
                self.rows_g.extend_from_slice(&g_row);
                self.stats.observations += 1;
                self.stale = true;
            }
            return Ok(());
        }
        let mut hook = self.full_gradient_hook.take().ok_or_else(|| {
            SiError::runtime("GpCurvaturePes with fixed tail requires full_gradient_hook")
        })?;
        let mut res = Ok(());
        for i in 0..n {
            let x = &xs[i * d..(i + 1) * d];
            let key: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
            if self.seen.contains(&key) {
                continue;
            }
            let g_mobile = &gradient[i * d..(i + 1) * d];
            if !(x.iter().all(|v| v.is_finite())
                && energy[i].is_finite()
                && g_mobile.iter().all(|v| v.is_finite()))
            {
                self.refused += 1;
                self.stats.rows_refused += 1;
                continue;
            }
            let full_g = match hook(&mut self.oracle, x) {
                Ok(fg) => fg,
                Err(err) => {
                    res = Err(err);
                    break;
                }
            };
            if full_g.len() != self.gp_dof {
                res = Err(SiError::runtime(
                    "full_gradient_hook returned invalid gradient",
                ));
                break;
            }
            if full_g.iter().any(|v| !v.is_finite()) {
                self.refused += 1;
                self.stats.rows_refused += 1;
                continue;
            }
            let (e_q, g_q) = self.saddle.energy_gradient(x);
            let e_row = energy[i] - e_q;
            let mut g_row = Vec::with_capacity(self.gp_dof);
            for a in 0..d {
                g_row.push(full_g[a] - g_q[a]);
            }
            g_row.extend_from_slice(&full_g[d..self.gp_dof]);
            if !(e_row.is_finite() && g_row.iter().all(|v| v.is_finite())) {
                self.refused += 1;
                self.stats.rows_refused += 1;
                continue;
            }
            self.seen.insert(key);
            self.rows_x.extend_from_slice(x);
            self.rows_x.extend_from_slice(&self.fixed_tail);
            self.rows_e.push(e_row);
            self.rows_g.extend_from_slice(&g_row);
            self.stats.observations += 1;
            self.stale = true;
        }
        self.full_gradient_hook = Some(hook);
        res
    }

    /// Stores `energy - e_q`, the residual against the saddle quadratic, and the
    /// mobile gradient residual. Fixed-anchor gradient components are stored
    /// as given. A duplicate geometry is skipped.
    pub fn learn_full_points(
        &mut self,
        xs_mobile: &[f64],
        n: usize,
        energy: &[f64],
        gradient_full: &[f64],
    ) -> Result<(), SiError> {
        let d = self.n_dof;
        let gd = self.gp_dof;
        if n.checked_mul(d) != Some(xs_mobile.len())
            || energy.len() != n
            || n.checked_mul(gd) != Some(gradient_full.len())
        {
            return Err(SiError::value("learn_full_points dimension mismatch"));
        }
        if xs_mobile.iter().any(|v| !v.is_finite())
            || energy.iter().any(|v| !v.is_finite())
            || gradient_full.iter().any(|v| !v.is_finite())
        {
            return Err(SiError::value("learn_full_points received non-finite data"));
        }
        for i in 0..n {
            let x = &xs_mobile[i * d..(i + 1) * d];
            let key: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
            if self.seen.contains(&key) {
                continue;
            }
            let (e_q, g_q) = self.saddle.energy_gradient(x);
            let e_row = energy[i] - e_q;
            let mut g_row = Vec::with_capacity(gd);
            for a in 0..d {
                g_row.push(gradient_full[i * gd + a] - g_q[a]);
            }
            for a in d..gd {
                g_row.push(gradient_full[i * gd + a]);
            }
            // 1e308 - (-1e308) overflows. The inputs are finite, so the
            // earlier check does not see it. Marking `seen` first would
            // drop a later finite sample of the same geometry.
            if !(e_row.is_finite() && g_row.iter().all(|v| v.is_finite())) {
                return Err(SiError::NonFinite {
                    quantity: std::borrow::Cow::Borrowed("gpridge residual"),
                });
            }
            self.seen.insert(key);
            self.rows_x.extend_from_slice(x);
            self.rows_x.extend_from_slice(&self.fixed_tail);
            self.rows_e.push(e_row);
            self.rows_g.extend_from_slice(&g_row);
            self.stats.observations += 1;
            self.stale = true;
        }
        Ok(())
    }

    fn fit(&mut self) -> Result<(), SiError> {
        if self.refused > 0 {
            let k = std::mem::take(&mut self.refused);
            return Err(SiError::runtime(format!(
                "{k} row(s) with a non-finite geometry, energy or gradient were not learned; their geometries stay unseen"
            )));
        }
        if !self.stale {
            return Ok(());
        }
        match (self.refit, self.capi.judge) {
            (RefitPolicy::Judged { sigmas }, Some(api)) if self.held > 0 => {
                self.fit_judged(api, sigmas)
            }
            _ => self.fit_cold(),
        }
    }

    /// Cold policy: append new rows at the fitted hyperparameters when that
    /// is on and the window is off, otherwise `gpr_model_train` on the
    /// training window (every row when the window is zero). A judged policy
    /// retrains every row: its posterior has to hold the prefix it judges.
    /// Rows are stored at `gp_dof`, mobile geometry plus the fixed tail.
    fn fit_cold(&mut self) -> Result<(), SiError> {
        if matches!(self.refit, RefitPolicy::Judged { .. }) {
            return self.retrain_all();
        }
        let total = self.rows_e.len();
        let window = self.training_window;
        let d = self.gp_dof;
        if let (true, 0, true, Some(append)) = (
            self.fixed_refits,
            window,
            self.fitted_rows > 0 && self.fitted_rows < total,
            self.capi.model_append_fixed_checked,
        ) {
            let from = self.fitted_rows;
            let n_new = total - from;
            let n_new_c = checked_c_int(n_new, "n_train")?;
            let d_c = checked_c_int(d, "gp_dof")?;
            let started = Instant::now();
            let rc = unsafe {
                append(
                    self.model,
                    self.rows_x[from * d..].as_ptr(),
                    n_new * d,
                    self.rows_e[from..].as_ptr(),
                    n_new,
                    self.rows_g[from * d..].as_ptr(),
                    n_new * d,
                    n_new_c,
                    d_c,
                )
            };
            self.timers.fit += started.elapsed();
            if rc == GPR_SUCCESS {
                self.stats.fixed_appends += 1;
                self.fitted_rows = total;
                self.held = total;
                self.stale = false;
                return Ok(());
            }
            if rc != GPR_ERR_UNSUPPORTED {
                self.held = 0;
                return Err(SiError::runtime(format!(
                    "gpr_model_append_fixed_checked on {n_new} rows: {}",
                    self.capi.error()
                )));
            }
        }
        let first = if window > 0 && total > window {
            total - window
        } else {
            0
        };
        let n = total - first;
        let n_c = checked_c_int(n, "n_train")?;
        let d_c = checked_c_int(d, "gp_dof")?;
        let x_slice = &self.rows_x[first * d..];
        let e_slice = &self.rows_e[first..];
        let g_slice = &self.rows_g[first * d..];
        let started = Instant::now();
        let rc = unsafe {
            if let Some(train) = self.capi.model_train_checked {
                train(
                    self.model,
                    x_slice.as_ptr(),
                    x_slice.len(),
                    e_slice.as_ptr(),
                    e_slice.len(),
                    g_slice.as_ptr(),
                    g_slice.len(),
                    n_c,
                    d_c,
                )
            } else {
                (self.capi.model_train)(
                    self.model,
                    x_slice.as_ptr(),
                    e_slice.as_ptr(),
                    g_slice.as_ptr(),
                    n_c,
                    d_c,
                )
            }
        };
        self.timers.fit += started.elapsed();
        if rc != GPR_SUCCESS {
            self.held = 0;
            return Err(SiError::runtime(format!(
                "gpr_model_train on {n} rows: {}",
                self.capi.error()
            )));
        }
        self.stats.fits += 1;
        self.fitted_rows = total;
        self.held = if first == 0 { total } else { 0 };
        self.stale = false;
        Ok(())
    }

    /// `gpr_model_train` on every row. The judged policy's first fit, and the
    /// cold refit after a contradicted or unappendable row.
    fn retrain_all(&mut self) -> Result<(), SiError> {
        let n = self.rows_e.len();
        let d = self.gp_dof;
        let n_c = checked_c_int(n, "n_train")?;
        let d_c = checked_c_int(d, "gp_dof")?;
        let started = Instant::now();
        let rc = unsafe {
            if let Some(train) = self.capi.model_train_checked {
                train(
                    self.model,
                    self.rows_x.as_ptr(),
                    self.rows_x.len(),
                    self.rows_e.as_ptr(),
                    self.rows_e.len(),
                    self.rows_g.as_ptr(),
                    self.rows_g.len(),
                    n_c,
                    d_c,
                )
            } else {
                (self.capi.model_train)(
                    self.model,
                    self.rows_x.as_ptr(),
                    self.rows_e.as_ptr(),
                    self.rows_g.as_ptr(),
                    n_c,
                    d_c,
                )
            }
        };
        self.timers.fit += started.elapsed();
        if rc != GPR_SUCCESS {
            self.held = 0;
            return Err(SiError::runtime(format!(
                "gpr_model_train on {n} rows: {}",
                self.capi.error()
            )));
        }
        self.stats.fits += 1;
        self.fitted_rows = n;
        self.held = n;
        self.stale = false;
        Ok(())
    }

    /// The waiting rows join one at a time. Each is judged against the model
    /// as it stands, which changes nothing, and then appended, which advances
    /// `held` at once, so a failure part way leaves the rows already appended
    /// counted and the rest waiting: a retry judges and appends nothing twice.
    /// A contradicted row, a row that cannot be judged, or a refused append
    /// refits cold on every row.
    fn fit_judged(&mut self, api: JudgeApi, sigmas: f64) -> Result<(), SiError> {
        let held_c = checked_c_int(self.held, "held_rows")?;
        if unsafe { (api.n_observations)(self.model) } != held_c {
            return self.fit_cold();
        }
        while self.held < self.rows_e.len() {
            if !self.row_is_explained(api, self.held, sigmas)? {
                return self.fit_cold();
            }
            if !self.append_row(api, self.held)? {
                return self.fit_cold();
            }
        }
        self.stale = false;
        Ok(())
    }

    /// Row `r` against the posterior that holds the rows before it.
    ///
    /// A variance that is negative or not finite cannot vouch for the row, and
    /// neither can a bar `sigmas * variance.sqrt()` that is not finite. False
    /// refits cold. It is not acceptance. The row is `gp_dof` wide.
    fn row_is_explained(&mut self, api: JudgeApi, r: usize, sigmas: f64) -> Result<bool, SiError> {
        let d = self.gp_dof;
        let d_c = checked_c_int(d, "gp_dof")?;
        let x = &self.rows_x[r * d..(r + 1) * d];
        let (mut e, mut var_e) = ([0.0], [0.0]);
        let (mut g, mut var_g) = (vec![0.0; d], vec![0.0; d]);
        let rc = unsafe {
            (api.predict_batch_checked)(
                self.model,
                x.as_ptr(),
                d,
                e.as_mut_ptr(),
                1,
                g.as_mut_ptr(),
                d,
                var_e.as_mut_ptr(),
                1,
                var_g.as_mut_ptr(),
                d,
                1,
                d_c,
            )
        };
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_predict_batch_checked: {}",
                self.capi.error()
            )));
        }
        let accepts = |target: f64, mean: f64, variance: f64| {
            matches!(judged_component(target, mean, variance, sigmas), Ok(()))
        };
        let explained = accepts(self.rows_e[r], e[0], var_e[0])
            && (0..d).all(|a| accepts(self.rows_g[r * d + a], g[a], var_g[a]));
        self.stats.rows_judged += 1;
        if !explained {
            self.stats.rows_contradicted += 1;
        }
        Ok(explained)
    }

    /// Row `r` at the fitted hyperparameters. False when gpridge cannot extend
    /// the live posterior in place. Any other failure leaves the model's state
    /// unknown, so `held` is cleared and the next fit is cold: the row is
    /// neither lost nor counted twice.
    fn append_row(&mut self, api: JudgeApi, r: usize) -> Result<bool, SiError> {
        let d = self.gp_dof;
        let d_c = checked_c_int(d, "gp_dof")?;
        let next_held_c = checked_c_int(r + 1, "held_rows")?;
        let x = &self.rows_x[r * d..(r + 1) * d];
        let e = &self.rows_e[r..r + 1];
        let g = &self.rows_g[r * d..(r + 1) * d];
        let rc = unsafe {
            (api.append_fixed_checked)(
                self.model,
                x.as_ptr(),
                d,
                e.as_ptr(),
                1,
                g.as_ptr(),
                d,
                1,
                d_c,
            )
        };
        match rc {
            GPR_SUCCESS => {
                let stored = unsafe { (api.n_observations)(self.model) };
                if stored != next_held_c {
                    self.held = 0;
                    return Err(SiError::runtime(format!(
                        "gpr_model_append_fixed_checked: the model holds {stored} rows after row {r} was appended"
                    )));
                }
                self.held = r + 1;
                self.stats.appends += 1;
                Ok(true)
            }
            GPR_ERR_UNSUPPORTED => {
                self.stats.appends_refused += 1;
                Ok(false)
            }
            _ => {
                self.held = 0;
                Err(SiError::runtime(format!(
                    "gpr_model_append_fixed_checked on row {r}: {}",
                    self.capi.error()
                )))
            }
        }
    }

    /// Predictive energy and per-coordinate gradient variances on the mobile block
    /// from `gpr_model_predict_variance_checked` (ABI 1.12).
    ///
    /// The batch method [`Self::predict_variance`] stays the training-window API.
    /// A negative sample is refused by the same predicate as [`Self::predict_variance`].
    pub fn predict_variance_at(&mut self, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        if x.len() != self.n_dof {
            return Err(SiError::value(
                "predict_variance coordinate length mismatch",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SiError::OutsidePredictionSupport(x.to_vec()));
        }
        self.fit()?;
        if self.rows_e.is_empty() {
            return Err(SiError::OutsidePredictionSupport(x.to_vec()));
        }
        let predict = self.capi.model_predict_variance_checked.ok_or_else(|| {
            SiError::runtime(
                "gpr_model_predict_variance_checked is absent from this gpridge library",
            )
        })?;
        let gd_c = checked_c_int(self.gp_dof, "gp_dof")?;
        let mut x_gp = Vec::with_capacity(self.gp_dof);
        x_gp.extend_from_slice(x);
        x_gp.extend_from_slice(&self.fixed_tail);
        let mut supported: c_int = 0;
        let started = Instant::now();
        let support_rc = unsafe {
            (self.capi.model_prediction_supported_checked)(
                self.model,
                x_gp.as_ptr(),
                x_gp.len(),
                gd_c,
                &mut supported,
            )
        };
        self.timers.variance += started.elapsed();
        if support_rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_prediction_supported_checked: {}",
                self.capi.error()
            )));
        }
        if supported == 0 {
            return Err(SiError::OutsidePredictionSupport(x.to_vec()));
        }
        let mut var_e = 0.0_f64;
        let mut var_g = vec![0.0_f64; self.gp_dof];
        let started = Instant::now();
        let rc = unsafe {
            predict(
                self.model,
                x_gp.as_ptr(),
                x_gp.len(),
                &mut var_e,
                var_g.as_mut_ptr(),
                var_g.len(),
                gd_c,
            )
        };
        self.timers.variance += started.elapsed();
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_predict_variance_checked: {}",
                self.capi.error()
            )));
        }
        refuse_unusable_predictive_variance(std::iter::once(&var_e).chain(var_g.iter()))?;
        let mobile_var_g = var_g[..self.n_dof].to_vec();
        Ok((var_e, mobile_var_g))
    }

    /// Saddle Hessian plus the posterior-mean Hessian of the residual.
    pub fn hessian(&mut self, x: &[f64]) -> Result<Vec<f64>, SiError> {
        if !self.has_saddle_hessian {
            return Err(SiError::runtime(
                "GpCurvaturePes::hessian is disabled when initialized without_saddle_hessian; use Pes::directional",
            ));
        }
        let d = self.n_dof;
        if self.gp_dof != d {
            return Err(SiError::runtime(
                "GpCurvaturePes::hessian requires gp_dof == n_dof (no fixed tail)",
            ));
        }
        if x.len() != d || x.iter().any(|v| !v.is_finite()) {
            return Err(SiError::value(
                "hessian query length or non-finite coordinate",
            ));
        }
        self.fit()?;
        let d_c = checked_c_int(d, "n_dof")?;
        let d2 = d
            .checked_mul(d)
            .ok_or_else(|| SiError::value("hessian size overflow"))?;
        let mut h = vec![0.0; d2];
        let started = Instant::now();
        let rc = unsafe {
            (self.capi.model_predict_hessian)(self.model, x.as_ptr(), h.as_mut_ptr(), d_c)
        };
        self.timers.curvature += started.elapsed();
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_predict_hessian: {}",
                self.capi.error()
            )));
        }
        if h.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        for (v, s) in h.iter_mut().zip(self.saddle.hessian(x).iter()) {
            *v += s;
        }
        // 1e308 + 1e308 overflows after both blocks were finite.
        if h.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFiniteCurvature);
        }
        self.stats.gp_hessians += 1;
        Ok(h)
    }

    /// Query the runtime OpenMP / MPI / linear-algebra backend capabilities of
    /// the loaded `libgpridge` shared library.
    pub fn runtime_info(&self) -> GprRuntimeInfo {
        let mpi_initialized = self
            .capi
            .mpi_initialized
            .map(|f| unsafe { f() != 0 })
            .unwrap_or(false);
        let mpi_world_rank = self
            .capi
            .mpi_world_rank
            .map(|f| unsafe { f() })
            .unwrap_or(0);
        let mpi_world_size = self
            .capi
            .mpi_world_size
            .map(|f| unsafe { f().max(1) })
            .unwrap_or(1);
        let omp_max_threads = self
            .capi
            .omp_max_threads
            .map(|f| unsafe { f().max(1) })
            .unwrap_or(1);
        let default_backend = self
            .capi
            .backend_name
            .map(|f| unsafe {
                let p = f(0);
                if p.is_null() {
                    "unknown".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            })
            .unwrap_or_else(|| "eigen_cpu".to_string());
        GprRuntimeInfo {
            mpi_initialized,
            mpi_world_rank,
            mpi_world_size,
            omp_max_threads,
            default_backend,
            has_batch_hessian: self.capi.model_mean_hessian_batch_checked.is_some(),
            has_trace_variance: self.capi.model_hessian_trace_variance_checked.is_some(),
        }
    }

    /// Batched posterior-mean Hessian plus the saddle Hessian across `n` geometries.
    /// Uses `gpr_model_mean_hessian_batch_checked` (ABI 1.20, OpenMP-parallel in C++)
    /// when present and `gp_dof == n_dof`, falling back to per-point `hessian()`.
    pub fn hessian_batch(&mut self, xs: &[f64], n: usize) -> Result<Vec<f64>, SiError> {
        let d = self.n_dof;
        if n.checked_mul(d) != Some(xs.len()) {
            return Err(SiError::value("hessian_batch coordinate length mismatch"));
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        let d2 = d
            .checked_mul(d)
            .ok_or_else(|| SiError::value("hessian_batch d^2 overflow"))?;
        let total_h = n
            .checked_mul(d2)
            .ok_or_else(|| SiError::value("hessian_batch n * d^2 overflow"))?;
        if let (true, true, Some(batch_fn)) = (
            self.has_saddle_hessian,
            self.gp_dof == d && !self.rows_e.is_empty(),
            self.capi.model_mean_hessian_batch_checked,
        ) {
            if xs.iter().any(|v| !v.is_finite()) {
                return Err(SiError::value(
                    "hessian_batch received non-finite coordinate",
                ));
            }
            self.fit()?;
            let n_c = checked_c_int(n, "n_points")?;
            let d_c = checked_c_int(d, "n_dof")?;
            let mut h = vec![0.0; total_h];
            let started = Instant::now();
            let rc = unsafe {
                batch_fn(
                    self.model,
                    std::ptr::null(),
                    xs.as_ptr(),
                    xs.len(),
                    n_c,
                    d_c,
                    h.as_mut_ptr(),
                    h.len(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                )
            };
            self.timers.curvature += started.elapsed();
            if rc == GPR_SUCCESS {
                if h.iter().any(|v| !v.is_finite()) {
                    return Err(SiError::NonFiniteCurvature);
                }
                for m in 0..n {
                    let expansion = self.saddle.hessian(&xs[m * d..(m + 1) * d]);
                    for (v, s) in h[m * d2..(m + 1) * d2].iter_mut().zip(expansion.iter()) {
                        *v += s;
                    }
                }
                if h.iter().any(|v| !v.is_finite()) {
                    return Err(SiError::NonFiniteCurvature);
                }
                self.stats.gp_hessians += n as u64;
                return Ok(h);
            }
        }
        let mut h = Vec::with_capacity(total_h);
        for i in 0..n {
            h.extend_from_slice(&self.hessian(&xs[i * d..(i + 1) * d])?);
        }
        Ok(h)
    }

    /// Exact analytical posterior variance $\operatorname{Var}[\operatorname{tr}(A\,dH(x))]$
    /// from `gpr_model_hessian_trace_variance_checked` (ABI 1.20). `A` weighs the mobile
    /// block. It is the variance of the surface itself, without the noise of an observation.
    pub fn hessian_trace_variance(
        &mut self,
        x: &[f64],
        weight_matrix: &[f64],
    ) -> Result<f64, SiError> {
        let d = self.n_dof;
        if x.len() != d
            || d.checked_mul(d) != Some(weight_matrix.len())
            || x.iter().chain(weight_matrix).any(|v| !v.is_finite())
        {
            return Err(SiError::value(
                "hessian_trace_variance invalid geometry or weight_matrix",
            ));
        }
        if self.rows_e.is_empty() {
            return Err(SiError::runtime(
                "hessian_trace_variance requires at least one training observation",
            ));
        }
        self.fit()?;
        let trace_fn = self
            .capi
            .model_hessian_trace_variance_checked
            .ok_or_else(|| {
                SiError::runtime(
                    "gpr_model_hessian_trace_variance_checked is absent from this gpridge library",
                )
            })?;
        let full = self.gp_dof;
        let full_c = checked_c_int(full, "gp_dof")?;
        let mut x_gp = Vec::with_capacity(full);
        x_gp.extend_from_slice(x);
        x_gp.extend_from_slice(&self.fixed_tail);
        let mut weight = vec![0.0; full * full];
        for (row, mobile) in weight
            .chunks_exact_mut(full)
            .zip(weight_matrix.chunks_exact(d))
        {
            row[..d].copy_from_slice(mobile);
        }
        let mut out_var = 0.0_f64;
        let started = Instant::now();
        let rc = unsafe {
            trace_fn(
                self.model,
                std::ptr::null(),
                x_gp.as_ptr(),
                x_gp.len(),
                1,
                full_c,
                weight.as_ptr(),
                weight.len(),
                &mut out_var,
                1,
                std::ptr::null_mut(),
            )
        };
        self.timers.variance += started.elapsed();
        if rc != GPR_SUCCESS {
            return Err(SiError::runtime(format!(
                "gpr_model_hessian_trace_variance_checked: {}",
                self.capi.error()
            )));
        }
        refuse_unusable_predictive_variance(std::iter::once(&out_var))?;
        Ok(out_var)
    }

    /// Surrogate energies and gradients: the saddle quadratic plus the
    /// posterior mean of the residual, for `n` geometries.
    pub fn predict(&mut self, xs: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let d = self.n_dof;
        let expected_len = n
            .checked_mul(d)
            .ok_or_else(|| SiError::value("predict batch size overflow"))?;
        if xs.len() != expected_len {
            return Err(SiError::value("predict coordinate length mismatch"));
        }
        if xs.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge prediction input"),
            });
        }
        self.fit()?;
        let mut e = vec![0.0; n];
        let mut g = vec![0.0; expected_len];
        if self.rows_e.is_empty() {
            // Nothing fitted: the prior alone, the saddle quadratic.
        } else if self.gp_dof != d {
            let gd = self.gp_dof;
            let gd_c = checked_c_int(gd, "gp_dof")?;
            const PREDICT_BLOCK: usize = 64;
            let started = Instant::now();
            let mut start = 0;
            while start < n {
                let m = PREDICT_BLOCK.min(n - start);
                let m_c = checked_c_int(m, "predict_batch")?;
                let mut block_x = Vec::with_capacity(m * gd);
                for i in 0..m {
                    block_x.extend_from_slice(&xs[(start + i) * d..(start + i + 1) * d]);
                    block_x.extend_from_slice(&self.fixed_tail);
                }
                let mut block_g = vec![0.0; m * gd];
                let rc = unsafe {
                    (self.capi.model_predict_batch_checked)(
                        self.model,
                        block_x.as_ptr(),
                        block_x.len(),
                        e[start..start + m].as_mut_ptr(),
                        m,
                        block_g.as_mut_ptr(),
                        block_g.len(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                        0,
                        m_c,
                        gd_c,
                    )
                };
                if rc != GPR_SUCCESS {
                    return Err(SiError::runtime(format!(
                        "gpr_model_predict_batch_checked: {}",
                        self.capi.error()
                    )));
                }
                for i in 0..m {
                    if !e[start + i].is_finite() {
                        return Err(SiError::runtime(
                            "gpridge batch prediction returned non-finite energy",
                        ));
                    }
                    let src = &block_g[i * gd..i * gd + d];
                    if src.iter().any(|v| !v.is_finite()) {
                        return Err(SiError::runtime(
                            "gpridge batch prediction returned non-finite gradient",
                        ));
                    }
                    g[(start + i) * d..(start + i + 1) * d].copy_from_slice(src);
                }
                start += m;
            }
            self.timers.predict += started.elapsed();
        } else {
            // In blocks of PREDICT_BLOCK geometries: one call builds the
            // cross-covariance of every query with every training row and
            // its gradient, which for a 1025-node orbit against ~1700
            // training points outgrows the node's memory.
            const PREDICT_BLOCK: usize = 64;
            let d_c = checked_c_int(d, "n_dof")?;
            let started = Instant::now();
            let mut start = 0;
            while start < n {
                let m = PREDICT_BLOCK.min(n - start);
                let m_c = checked_c_int(m, "predict_batch")?;
                let x_block = &xs[start * d..(start + m) * d];
                let e_block = &mut e[start..start + m];
                let g_block = &mut g[start * d..(start + m) * d];
                let rc = unsafe {
                    (self.capi.model_predict_batch_checked)(
                        self.model,
                        x_block.as_ptr(),
                        x_block.len(),
                        e_block.as_mut_ptr(),
                        e_block.len(),
                        g_block.as_mut_ptr(),
                        g_block.len(),
                        std::ptr::null_mut(),
                        0,
                        std::ptr::null_mut(),
                        0,
                        m_c,
                        d_c,
                    )
                };
                if rc != GPR_SUCCESS {
                    return Err(SiError::runtime(format!(
                        "gpr_model_predict_batch_checked: {}",
                        self.capi.error()
                    )));
                }
                start += m;
            }
            self.timers.predict += started.elapsed();
        }
        for i in 0..n {
            let (e_q, g_q) = self.saddle.energy_gradient(&xs[i * d..(i + 1) * d]);
            e[i] += e_q;
            for a in 0..d {
                g[i * d + a] += g_q[a];
            }
        }
        if e.iter().any(|v| !v.is_finite()) || g.iter().any(|v| !v.is_finite()) {
            return Err(SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge prediction"),
            });
        }
        self.stats.gp_predictions += n as u64;
        Ok((e, g))
    }

    /// Surrogate values, gradients and curvature, no true call.
    fn surrogate_batch(&mut self, xs: &[f64], n: usize, deriv: u8) -> Result<PesDeriv, SiError> {
        let (energy, gradient) = self.predict(xs, n)?;
        let hessian = if deriv >= 2 {
            Some(self.hessian_batch(xs, n)?)
        } else {
            None
        };
        Ok(PesDeriv {
            energy,
            gradient: if deriv >= 1 { Some(gradient) } else { None },
            hessian,
        })
    }

    fn curvature_batch(&mut self, xs: &[f64], n: usize) -> Result<PesDeriv, SiError> {
        let d = self.n_dof;
        let started = Instant::now();
        let got = self.oracle.try_evaluate(xs, n, d, 1)?;
        self.timers.oracle += started.elapsed();
        self.stats.true_energy_calls += n as u64;
        self.stats.true_gradient_calls += n as u64;
        let gradient = got.gradient.clone().ok_or_else(|| {
            SiError::runtime("the true surface answered deriv 1 without a gradient")
        })?;
        self.try_learn(xs, n, &got.energy, &gradient)?;
        let hessian = self.hessian_batch(xs, n)?;
        Ok(PesDeriv {
            energy: got.energy,
            gradient: Some(gradient),
            hessian: Some(hessian),
        })
    }

    /// Oracle batch used by the orbit step. A refused callback is [`Err`]
    /// from [`Pes::try_evaluate`] and is not learned, including while learning
    /// is frozen.
    fn evaluate_checked(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if n_dof != self.n_dof {
            return Err(SiError::value(format!(
                "GpCurvaturePes: n_dof ({n_dof}) differs from the saddle ({})",
                self.n_dof
            )));
        }
        if n_geom.checked_mul(n_dof) != Some(xs.len()) {
            return Err(SiError::value(
                "GpCurvaturePes: coordinate batch length mismatch",
            ));
        }
        match (deriv, self.phase) {
            (_, Phase::Surrogate) => self.surrogate_batch(xs, n_geom, deriv),
            (0, _) => {
                let started = Instant::now();
                let got = self.oracle.try_evaluate(xs, n_geom, n_dof, 0)?;
                self.timers.oracle += started.elapsed();
                self.stats.true_energy_calls += n_geom as u64;
                Ok(got)
            }
            (1, _) => {
                let started = Instant::now();
                let got = self.oracle.try_evaluate(xs, n_geom, n_dof, 1)?;
                self.timers.oracle += started.elapsed();
                self.stats.true_energy_calls += n_geom as u64;
                self.stats.true_gradient_calls += n_geom as u64;
                if let Some(g) = &got.gradient {
                    self.try_learn(xs, n_geom, &got.energy, g)?;
                }
                Ok(got)
            }
            (_, Phase::Saddle) => {
                let started = Instant::now();
                let got = self.oracle.try_evaluate(xs, n_geom, n_dof, 2)?;
                self.timers.oracle += started.elapsed();
                self.stats.true_energy_calls += n_geom as u64;
                self.stats.true_gradient_calls += n_geom as u64;
                self.stats.true_hessian_calls += n_geom as u64;
                if let Some(g) = &got.gradient {
                    self.try_learn(xs, n_geom, &got.energy, g)?;
                }
                Ok(got)
            }
            (_, Phase::Hill) if self.policy == HillPolicy::True => {
                let started = Instant::now();
                let got = self.oracle.try_evaluate(xs, n_geom, n_dof, 2)?;
                self.timers.oracle += started.elapsed();
                self.stats.true_energy_calls += n_geom as u64;
                self.stats.true_gradient_calls += n_geom as u64;
                self.stats.true_hessian_calls += n_geom as u64;
                Ok(got)
            }
            (_, Phase::Orbit) if self.orbit_from_surface => {
                let started = Instant::now();
                let got = self.oracle.try_evaluate(xs, n_geom, n_dof, 2)?;
                self.timers.oracle += started.elapsed();
                self.stats.true_energy_calls += n_geom as u64;
                self.stats.true_gradient_calls += n_geom as u64;
                self.stats.true_hessian_calls += n_geom as u64;
                if let Some(g) = &got.gradient {
                    self.try_learn(xs, n_geom, &got.energy, g)?;
                }
                Ok(got)
            }
            _ => self.curvature_batch(xs, n_geom),
        }
    }
}

impl<O: Pes> Drop for GpCurvaturePes<O> {
    fn drop(&mut self) {
        unsafe {
            (self.capi.model_destroy)(self.model);
            (self.capi.atoms_destroy)(self.atoms);
        }
    }
}

impl<O: Pes> Pes for GpCurvaturePes<O> {
    /// Posterior curvature replaces the inner Hessian in the phases that read
    /// the fit. Certificate majorants stay on the trait default: they bound
    /// the inner analytic Hessian, and the posterior is a different operator.
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|error| panic!("gpridge evaluate: {error}"))
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        self.evaluate_checked(xs, n_geom, n_dof, deriv)
    }

    fn curvature_without_surface_calls(&self) -> bool {
        !self.curvature_from_surface()
    }

    fn curvature_depends_on_phase(&self) -> bool {
        self.orbit_from_surface != (self.policy == HillPolicy::True)
            || self.oracle.curvature_depends_on_phase()
    }

    fn values_without_surface_calls(&self) -> bool {
        self.phase == Phase::Surrogate
    }

    /// The posterior always has a directional derivative. In the phases
    /// that read the surface the answer is the surface's own, so a caller
    /// falls back to `product` on a surface with forces and products only.
    fn has_directional_second_derivative(&self) -> bool {
        !self.curvature_from_surface() || self.oracle.has_directional_second_derivative()
    }

    /// `H(x) v` from the surface in the phases that read its curvature, and
    /// from the process otherwise.
    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        if self.curvature_from_surface() {
            let phase = match self.phase {
                Phase::Saddle => 0,
                Phase::Orbit => 1,
                Phase::Hill => 2,
                Phase::Surrogate => 3,
            };
            self.stats.directional_products[phase][2] += 1;
            let started = Instant::now();
            let product = self.oracle.product(x, v);
            self.timers.oracle += started.elapsed();
            return product;
        }
        Ok(self.directional(x, v)?.value)
    }

    /// From the surface where its products are used. Those of the process are
    /// derivatives of one smooth function and carry no noise.
    fn independent_product(&mut self, x: &[f64], v: &[f64]) -> Result<Option<Vec<f64>>, SiError> {
        if !self.curvature_from_surface() {
            return Ok(None);
        }
        let started = Instant::now();
        let product = self.oracle.independent_product(x, v);
        self.timers.oracle += started.elapsed();
        product
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
        // The wrapped surface labels its own evaluation ledger by phase.
        self.oracle.set_phase(phase);
    }

    /// One Hessian product from the curvature source selected for this phase.
    fn directional(&mut self, x: &[f64], v: &[f64]) -> Result<DirectionalProduct, SiError> {
        if x.len() != self.n_dof || v.len() != self.n_dof {
            return Err(SiError::value("gpridge directional length"));
        }
        let phase = match self.phase {
            Phase::Saddle => 0,
            Phase::Orbit => 1,
            Phase::Hill => 2,
            Phase::Surrogate => 3,
        };
        // The same routing as `product`: the saddle spectrum, the true-Hill
        // determinant and a surface-curvature orbit read the surface. The
        // saddle spectrum enters the rate through ln 2 sinh, so a posterior
        // carrying prior rungs' observations would move the rate.
        let (source, product) = if self.curvature_from_surface() {
            let started = Instant::now();
            let product = self.oracle.directional(x, v);
            self.timers.oracle += started.elapsed();
            (2, product?)
        } else {
            let source = usize::from(!self.rows_e.is_empty());
            (source, gpridge_directional::directional(self, x, v)?)
        };
        self.stats.directional_products[phase][source] += 1;
        Ok(product)
    }

    fn spatial_dimension(&self) -> Option<usize> {
        self.oracle.spatial_dimension()
    }

    fn periodic(&self) -> bool {
        self.oracle.periodic()
    }

    fn rigid_symmetry(
        &self,
        x: &[f64],
        masses: &[f64],
    ) -> Result<crate::rigid::RigidSymmetry, crate::error::SiError> {
        self.oracle.rigid_symmetry(x, masses)
    }
}

// SAFETY: `GpCurvaturePes` uniquely owns its opaque `atoms` and `model` C API
// handles, accesses them exclusively through `&mut self` (the type is
// intentionally `!Sync`), and destroys both in `Drop`. `Capi` stores a
// `libloading::Library` (which is `Send + Sync`) plus raw function pointers;
// `full_gradient_hook` requires `Send`, and all remaining fields are `Send`
// whenever `O: Send`.
unsafe impl<O: Pes + Send> Send for GpCurvaturePes<O> {}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn valid_cfg() -> GprModelConfig {
        GprModelConfig {
            sigma2: 1.0e-8,
            jitter_sigma2: 1.0e-10,
            magn_sigma2: 1.0,
            const_sigma2: 1.0,
            prior_mu: 0.0,
            prior_nu: 1.0,
            prior_s2: 1.0,
            optim_alg: 0,
            max_iter: 100,
            tol_func: 1.0e-6,
            tol_sol: 1.0e-6,
            report_level: 0,
            tp_hyperprior_a: 1.0,
            tp_hyperprior_b: 1.0,
            use_zbl_prior_mean: 0,
            use_ff_prior_mean: 0,
            use_hssvd_backend: 0,
        }
    }

    #[test]
    fn validate_model_config_rejects_invalid_and_non_finite() {
        let cfg = valid_cfg();
        assert!(validate_model_config(&cfg).is_ok());
        let mut bad = cfg;
        bad.sigma2 = 0.0;
        assert!(matches!(
            validate_model_config(&bad),
            Err(SiError::Value(ref msg))
                if msg == "GprModelConfig contains out-of-range parameter"
        ));
        let mut bad_nan = cfg;
        bad_nan.jitter_sigma2 = f64::NAN;
        assert!(matches!(
            validate_model_config(&bad_nan),
            Err(SiError::Value(ref msg))
                if msg == "GprModelConfig.jitter_sigma2 must be finite, got NaN"
        ));
        let mut bad_iter = cfg;
        bad_iter.max_iter = -1;
        assert!(matches!(
            validate_model_config(&bad_iter),
            Err(SiError::Value(ref msg))
                if msg == "GprModelConfig contains out-of-range parameter"
        ));
    }

    #[test]
    fn checked_c_int_rejects_overflow_at_boundary() {
        assert_eq!(checked_c_int(0, "dim").unwrap(), 0);
        assert_eq!(
            checked_c_int(c_int::MAX as usize, "dim").unwrap(),
            c_int::MAX
        );
        let overflow = (c_int::MAX as usize)
            .checked_add(1)
            .expect("usize must exceed c_int::MAX on 64-bit targets");
        let err = checked_c_int(overflow, "gp_dof").expect_err("c_int::MAX + 1 must fail");
        assert!(err.to_string().contains("exceeds c_int::MAX"));
        assert!(checked_c_int(usize::MAX, "n_train").is_err());
    }

    #[test]
    fn predict_variance_batch_passes_gp_dof_plus_fixed_tail() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tail = [7.0, 8.0, 9.0];
        let (packed, dof) = variance_query(&xs, 2, 3, 6, &tail).expect("fixed tail");
        assert_eq!(dof, 6);
        assert_eq!(
            packed,
            vec![1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(packed.len(), 2 * dof);

        let (plain, plain_dof) = variance_query(&xs, 2, 3, 3, &[]).expect("no tail");
        assert_eq!(plain_dof, 3);
        assert_eq!(plain, xs);

        let err = variance_query(&xs, 2, 3, 3, &tail).expect_err("n_dof is not gp_dof");
        assert!(matches!(
            err,
            SiError::Value(ref msg)
                if msg == "predict_variance: gp_dof is not n_dof plus fixed_tail"
        ));
    }

    /// `xs` is two mobile geometries of length `n_dof`. The tail is non-empty,
    /// so the C call sees `n * gp_dof` coordinates and a gradient of that
    /// length. The returned gradient is the mobile prefix of each row.
    #[test]
    fn predict_variance_and_predict_variance_at_return_the_mobile_prefix() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let n = 2;
        let n_dof = 3;
        let mut pes = variance_stub_pes();
        let (energy, gradient) = pes.predict_variance(&xs, n).expect("batch variance");
        assert_eq!(energy, vec![0.0; n]);
        assert_eq!(gradient.len(), n * n_dof);
        assert_eq!(gradient, vec![0.0, 1.0, 2.0, 6.0, 7.0, 8.0]);

        let (energy_at, gradient_at) = pes.predict_variance_at(&xs[..n_dof]).expect("one geometry");
        assert_eq!(energy_at, 0.0);
        assert_eq!(gradient_at.len(), n_dof);
        assert_eq!(gradient_at, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn predict_variance_refuses_a_negative_fixed_tail_component() {
        let message = "predict_variance: gpridge returned a negative or non-finite variance";
        let x = [1.0, 2.0, 3.0];
        let mut pes = variance_stub_configured(
            stub_batch_negative_tail,
            stub_variance_negative_tail,
            vec![0.0],
        );
        let batch = pes.predict_variance(&x, 1).expect_err("batch tail");
        let point = pes.predict_variance_at(&x).expect_err("point tail");
        assert!(matches!(
            batch,
            SiError::Runtime(ref msg) if msg == message
        ));
        assert!(matches!(
            point,
            SiError::Runtime(ref msg) if msg == message
        ));
    }

    #[test]
    fn predict_refuses_a_non_finite_query_on_a_zero_hessian() {
        let mut pes = variance_stub_pes();
        pes.rows_e.clear();
        pes.phase = Phase::Surrogate;
        let input = pes
            .predict(&[f64::NAN, 0.0, 0.0], 1)
            .expect_err("NaN geometry");
        assert!(matches!(
            input,
            SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge prediction input")
            }
        ));
        assert_eq!(input.to_string(), "gpridge prediction input is not finite");
        let wrapped = pes
            .try_evaluate(&[f64::NAN, 0.0, 0.0], 1, 3, 0)
            .expect_err("try_evaluate");
        assert!(matches!(
            wrapped,
            SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge prediction input")
            }
        ));
        pes.saddle.g[0] = f64::NAN;
        let output = pes
            .predict(&[0.0, 0.0, 0.0], 1)
            .expect_err("NaN saddle gradient");
        assert!(matches!(
            output,
            SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge prediction")
            }
        ));
        assert_eq!(output.to_string(), "gpridge prediction is not finite");
    }

    #[test]
    fn an_overflowing_saddle_residual_is_not_stored_or_marked_seen() {
        assert!(1.0e308_f64.is_finite() && (-1.0e308_f64).is_finite());
        let mut pes = variance_stub_configured(stub_batch_checked, stub_variance, Vec::new());
        pes.gp_dof = 3;
        pes.fixed_tail.clear();
        pes.saddle.e = -1.0e308;
        let x = [0.0, 0.0, 0.0];
        let gradient = [0.0, 0.0, 0.0];
        let err = pes
            .learn_full_points(&x, 1, &[1.0e308], &gradient)
            .expect_err("1e308 - (-1e308)");
        assert!(matches!(
            err,
            SiError::NonFinite {
                quantity: std::borrow::Cow::Borrowed("gpridge residual")
            }
        ));
        assert_eq!(err.to_string(), "gpridge residual is not finite");
        assert_eq!(pes.stats.observations, 0);
        assert!(pes.rows_e.is_empty());
        assert!(!pes.seen.iter().any(|key| key == &vec![0u64; 3]));
        pes.learn_full_points(&x, 1, &[1.0], &gradient)
            .expect("a later finite sample of the same geometry");
        assert_eq!(pes.stats.observations, 1);
        assert!(pes.rows_e[0].is_finite());
    }

    extern "C" fn stub_hessian_huge(_: *mut c_void, _: *const f64, h: *mut f64, d: c_int) -> c_int {
        if d != 3 || h.is_null() {
            return 1;
        }
        unsafe {
            for value in std::slice::from_raw_parts_mut(h, 9) {
                *value = 1.0e308;
            }
        }
        GPR_SUCCESS
    }

    #[test]
    fn a_summed_hessian_overflow_is_refused_before_surrogate_batch_returns_it() {
        let mut pes = variance_stub_configured(stub_batch_checked, stub_variance, Vec::new());
        pes.gp_dof = 3;
        pes.fixed_tail.clear();
        pes.has_saddle_hessian = true;
        pes.saddle.h = vec![1.0e308; 9];
        pes.capi.model_predict_hessian = stub_hessian_huge;
        pes.phase = Phase::Surrogate;
        let err = pes.hessian(&[0.0, 0.0, 0.0]).expect_err("1e308 + 1e308");
        assert!(matches!(err, SiError::NonFiniteCurvature));
        assert_eq!(pes.stats.gp_hessians, 0);
        let forwarded = pes
            .try_evaluate(&[0.0, 0.0, 0.0], 1, 3, 2)
            .expect_err("surrogate batch");
        assert!(matches!(forwarded, SiError::NonFiniteCurvature));
    }

    /// What a surface says about a phase is what its ledger counts there.
    #[test]
    fn a_phase_says_which_values_need_no_true_call() {
        for phase in [Phase::Saddle, Phase::Orbit, Phase::Hill, Phase::Surrogate] {
            for (policy, orbit_from_surface) in [
                (HillPolicy::Gp, false),
                (HillPolicy::True, false),
                (HillPolicy::Gp, true),
            ] {
                for order in 0..=2 {
                    let mut pes =
                        variance_stub_configured(stub_batch_checked, stub_variance, Vec::new());
                    pes.gp_dof = 3;
                    pes.fixed_tail.clear();
                    (pes.phase, pes.policy) = (phase, policy);
                    pes.orbit_from_surface = orbit_from_surface;
                    let values = u64::from(!pes.values_without_surface_calls());
                    let hessians = u64::from(!pes.curvature_without_surface_calls());
                    // `Silent` has no gradient to learn, and is counted all the same.
                    let _ = pes.try_evaluate(&[0.0; 3], 1, 3, order);
                    let expected = (values, if order == 2 { hessians } else { 0 });
                    assert_eq!(
                        (pes.stats.true_energy_calls, pes.stats.true_hessian_calls),
                        expected,
                        "{phase:?}, {policy:?}, {orbit_from_surface}, order {order}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_determinant_of_the_fit_reads_no_hessian_of_the_search_on_the_surface() {
        for policy in [HillPolicy::Gp, HillPolicy::True] {
            for orbit_from_surface in [false, true] {
                let mut pes = variance_stub_pes();
                (pes.policy, pes.orbit_from_surface) = (policy, orbit_from_surface);
                let from_surface = [Phase::Orbit, Phase::Hill].map(|phase| {
                    pes.phase = phase;
                    !pes.curvature_without_surface_calls()
                });
                assert_eq!(
                    pes.curvature_depends_on_phase(),
                    from_surface[0] != from_surface[1],
                    "{policy:?}, {orbit_from_surface}"
                );
            }
        }
    }

    struct Silent;

    impl Pes for Silent {
        fn evaluate(&mut self, _: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            PesDeriv {
                energy: Vec::new(),
                gradient: None,
                hessian: None,
            }
        }
    }

    fn variance_stub_pes() -> GpCurvaturePes<Silent> {
        variance_stub_configured(stub_batch_checked, stub_variance, vec![0.0])
    }

    fn variance_stub_configured(
        batch: ModelPredictBatchChecked,
        point: ModelPredictVarianceChecked,
        rows_e: Vec<f64>,
    ) -> GpCurvaturePes<Silent> {
        let capi = Capi {
            _lib: unsafe { Library::new("libc.so.6") }
                .expect("host libc holds the unused capi handle"),
            atoms_create: None,
            atoms_create_simple: stub_atoms_create_simple,
            atoms_destroy: stub_destroy,
            model_create: stub_model_create,
            model_destroy: stub_destroy,
            model_config_defaults: stub_config,
            model_init: stub_init,
            model_train: stub_train,
            model_train_checked: None,
            model_append_fixed_checked: None,
            model_set_hssvd_backend: None,
            model_predict_hessian: stub_hessian,
            model_predict_hessian_action_checked: stub_hessian_action,
            model_prediction_supported_checked: stub_supported,
            model_predict_variance_checked: Some(point),
            model_predict_batch: stub_batch,
            model_predict_batch_checked: batch,
            model_mean_hessian_batch_checked: None,
            model_hessian_trace_variance_checked: None,
            model_posterior_covariance_batch_checked: None,
            backend_name: None,
            mpi_initialized: None,
            mpi_world_rank: None,
            mpi_world_size: None,
            omp_max_threads: None,
            judge: None,
            last_error: stub_last_error,
        };
        GpCurvaturePes {
            oracle: Silent,
            capi,
            atoms: std::ptr::null_mut(),
            model: std::ptr::null_mut(),
            n_dof: 3,
            gp_dof: 6,
            fixed_tail: vec![7.0, 8.0, 9.0],
            has_saddle_hessian: false,
            policy: HillPolicy::Gp,
            orbit_from_surface: false,
            refit: RefitPolicy::Cold,
            phase: Phase::Saddle,
            saddle: SaddleQuadratic {
                x: vec![0.0; 3],
                e: 0.0,
                g: vec![0.0; 3],
                h: vec![0.0; 9],
                distances: None,
            },
            held: 0,
            training_window: 0,
            fixed_refits: false,
            rows_x: Vec::new(),
            rows_e,
            rows_g: Vec::new(),
            seen: HashSet::new(),
            refused: 0,
            stale: false,
            freeze_learning: true,
            full_gradient_hook: None,
            fitted_rows: 0,
            stats: GpStats::default(),
            timers: GpTimers::default(),
        }
    }

    fn coords_match(ptr: *const f64, len: usize, expect: &[f64]) -> bool {
        if ptr.is_null() || len != expect.len() {
            return false;
        }
        unsafe { std::slice::from_raw_parts(ptr, len) == expect }
    }

    extern "C" fn stub_destroy(_: *mut c_void) {}

    extern "C" fn stub_atoms_create_simple(_: c_int) -> *mut c_void {
        std::ptr::null_mut()
    }

    extern "C" fn stub_model_create(_: c_int) -> *mut c_void {
        std::ptr::null_mut()
    }

    extern "C" fn stub_config() -> GprModelConfig {
        GprModelConfig {
            sigma2: 0.0,
            jitter_sigma2: 0.0,
            magn_sigma2: 0.0,
            const_sigma2: 0.0,
            prior_mu: 0.0,
            prior_nu: 0.0,
            prior_s2: 0.0,
            optim_alg: 0,
            max_iter: 0,
            tol_func: 0.0,
            tol_sol: 0.0,
            report_level: 0,
            tp_hyperprior_a: 0.0,
            tp_hyperprior_b: 0.0,
            use_zbl_prior_mean: 0,
            use_ff_prior_mean: 0,
            use_hssvd_backend: 0,
        }
    }

    extern "C" fn stub_init(_: *mut c_void, _: *const GprModelConfig, _: *mut c_void) -> c_int {
        GPR_SUCCESS
    }

    extern "C" fn stub_train(
        _: *mut c_void,
        _: *const f64,
        _: *const f64,
        _: *const f64,
        _: c_int,
        _: c_int,
    ) -> c_int {
        GPR_SUCCESS
    }

    extern "C" fn stub_hessian(_: *mut c_void, _: *const f64, _: *mut f64, _: c_int) -> c_int {
        GPR_SUCCESS
    }

    extern "C" fn stub_hessian_action(
        _: *mut c_void,
        _: *const f64,
        _: usize,
        _: *const f64,
        _: usize,
        _: *mut f64,
        _: usize,
        _: c_int,
    ) -> c_int {
        GPR_SUCCESS
    }

    extern "C" fn stub_batch(
        _: *mut c_void,
        _: *const f64,
        _: *mut f64,
        _: *mut f64,
        _: *mut f64,
        _: *mut f64,
        _: c_int,
        _: c_int,
    ) -> c_int {
        GPR_SUCCESS
    }

    extern "C" fn stub_last_error() -> *const c_char {
        b"stub refused the variance query\0".as_ptr().cast()
    }

    /// Index-valued gradient. A correct split keeps slots `0..n_dof` of each
    /// `gp_dof` row. The query is refused unless `x` is the padded tail layout,
    /// so an unpadded geometry never produces that prefix.
    extern "C" fn stub_batch_checked(
        _: *mut c_void,
        x: *const f64,
        x_len: usize,
        _: *mut f64,
        _: usize,
        _: *mut f64,
        _: usize,
        var_e: *mut f64,
        var_e_len: usize,
        var_g: *mut f64,
        var_g_len: usize,
        n: c_int,
        dof: c_int,
    ) -> c_int {
        const PACKED: [f64; 12] = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        if n != 2
            || dof != 6
            || var_e.is_null()
            || var_g.is_null()
            || var_e_len != 2
            || var_g_len != PACKED.len()
            || !coords_match(x, x_len, &PACKED)
        {
            return 1;
        }
        unsafe {
            for slot in std::slice::from_raw_parts_mut(var_e, var_e_len) {
                *slot = 0.0;
            }
            for (i, slot) in std::slice::from_raw_parts_mut(var_g, var_g_len)
                .iter_mut()
                .enumerate()
            {
                *slot = i as f64;
            }
        }
        GPR_SUCCESS
    }

    extern "C" fn stub_supported(
        _: *mut c_void,
        x: *const f64,
        x_len: usize,
        gd: c_int,
        supported: *mut c_int,
    ) -> c_int {
        const PACKED: [f64; 6] = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0];
        if gd != 6 || supported.is_null() || !coords_match(x, x_len, &PACKED) {
            return 1;
        }
        unsafe {
            *supported = 1;
        }
        GPR_SUCCESS
    }

    extern "C" fn stub_variance(
        _: *mut c_void,
        x: *const f64,
        x_len: usize,
        var_e: *mut f64,
        var_g: *mut f64,
        var_g_len: usize,
        gd: c_int,
    ) -> c_int {
        const PACKED: [f64; 6] = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0];
        if gd != 6
            || var_e.is_null()
            || var_g.is_null()
            || var_g_len != PACKED.len()
            || !coords_match(x, x_len, &PACKED)
        {
            return 1;
        }
        unsafe {
            *var_e = 0.0;
            for (i, slot) in std::slice::from_raw_parts_mut(var_g, var_g_len)
                .iter_mut()
                .enumerate()
            {
                *slot = i as f64;
            }
        }
        GPR_SUCCESS
    }

    extern "C" fn stub_batch_negative_tail(
        _: *mut c_void,
        x: *const f64,
        x_len: usize,
        _: *mut f64,
        _: usize,
        _: *mut f64,
        _: usize,
        var_e: *mut f64,
        var_e_len: usize,
        var_g: *mut f64,
        var_g_len: usize,
        n: c_int,
        dof: c_int,
    ) -> c_int {
        const PACKED: [f64; 6] = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0];
        const GRADIENT: [f64; 6] = [0.0, 1.0, 2.0, -1e-16, 0.0, 0.0];
        if n != 1
            || dof != 6
            || var_e.is_null()
            || var_g.is_null()
            || var_e_len != 1
            || var_g_len != GRADIENT.len()
            || !coords_match(x, x_len, &PACKED)
        {
            return 1;
        }
        unsafe {
            *var_e = 0.0;
            std::slice::from_raw_parts_mut(var_g, var_g_len).copy_from_slice(&GRADIENT);
        }
        GPR_SUCCESS
    }

    extern "C" fn stub_variance_negative_tail(
        _: *mut c_void,
        x: *const f64,
        x_len: usize,
        var_e: *mut f64,
        var_g: *mut f64,
        var_g_len: usize,
        gd: c_int,
    ) -> c_int {
        const PACKED: [f64; 6] = [1.0, 2.0, 3.0, 7.0, 8.0, 9.0];
        const GRADIENT: [f64; 6] = [0.0, 1.0, 2.0, -1e-16, 0.0, 0.0];
        if gd != 6
            || var_e.is_null()
            || var_g.is_null()
            || var_g_len != GRADIENT.len()
            || !coords_match(x, x_len, &PACKED)
        {
            return 1;
        }
        unsafe {
            *var_e = 0.0;
            std::slice::from_raw_parts_mut(var_g, var_g_len).copy_from_slice(&GRADIENT);
        }
        GPR_SUCCESS
    }

    #[test]
    fn a_finite_sigmas_and_a_huge_variance_overflow_the_bar_and_refit_unjudgeable() {
        let sigmas = 1e200_f64;
        let variance = 1e300_f64;
        assert!(sigmas.is_finite());
        assert!(variance.is_finite());
        let bar = sigmas * variance.sqrt();
        assert!(bar.is_infinite(), "{bar}");
        assert!(matches!(
            judged_component(1.0, 0.0, variance, sigmas),
            Err(JudgedRefusal::Unjudgeable)
        ));
        assert!(matches!(
            judged_component(1.0, 0.0, 1.0, f64::NAN),
            Err(JudgedRefusal::Unjudgeable)
        ));
        assert!(matches!(
            judged_component(f64::INFINITY, 0.0, f64::INFINITY, 1.0),
            Err(JudgedRefusal::Unjudgeable)
        ));
        assert!(matches!(judged_component(0.5, 0.0, 1.0, 1.0), Ok(())));
        assert!(matches!(
            judged_component(3.0, 0.0, 1.0, 1.0),
            Err(JudgedRefusal::Contradicted)
        ));
    }

    /// An oracle that is never asked: every row is learned from outside.
    struct Rest;

    impl Pes for Rest {
        fn evaluate(&mut self, _xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            PesDeriv {
                energy: vec![0.0; n_geom],
                gradient: (deriv >= 1).then(|| vec![0.0; n_geom * n_dof]),
                hessian: (deriv >= 2).then(|| vec![0.0; n_geom * n_dof * n_dof]),
            }
        }
    }

    /// Harmonic dimer, `kappa (r - 1.3)^2 / 2`: energy and gradient.
    fn harmonic(x: &[f64]) -> (f64, Vec<f64>) {
        const KAPPA: f64 = 3.0;
        let bond: Vec<f64> = (0..3).map(|axis| x[3 + axis] - x[axis]).collect();
        let distance = bond.iter().map(|c| c * c).sum::<f64>().sqrt();
        let stretch = distance - 1.3;
        let mut gradient = vec![0.0; x.len()];
        for axis in 0..3 {
            let component = KAPPA * stretch * bond[axis] / distance;
            gradient[3 + axis] = component;
            gradient[axis] = -component;
        }
        (0.5 * KAPPA * stretch * stretch, gradient)
    }

    fn dimer(bond: f64, lateral: f64) -> Vec<f64> {
        vec![0.0, 0.0, 0.0, bond, lateral, 0.0]
    }

    /// The gpridge library named by `GPR_CAPI`.
    ///
    /// Callers are `#[ignore = "needs GPR_CAPI"]`. Including one of them
    /// without that library fails here, so a missing library is not a pass.
    fn library() -> PathBuf {
        std::env::var_os("GPR_CAPI")
            .map(PathBuf::from)
            .unwrap_or_else(|| panic!("GPR_CAPI: NotPresent"))
    }

    fn saddle_hessian(d: usize) -> Vec<f64> {
        let mut h = vec![0.0; d * d];
        for i in 0..d {
            h[i * d + i] = (i + 1) as f64;
        }
        h
    }

    fn process(library: &Path) -> GpCurvaturePes<Rest> {
        let x_ts = dimer(1.2, 0.02);
        GpCurvaturePes::new(
            Rest,
            library,
            &x_ts,
            0.0,
            &saddle_hessian(6),
            HillPolicy::Gp,
            |cfg| {
                cfg.sigma2 = 1.0e-12;
                cfg.jitter_sigma2 = 1.0e-10;
            },
        )
        .expect("gpridge")
    }

    fn asymmetric(d: usize) -> Vec<f64> {
        (0..d * d)
            .map(|k| {
                let (i, j) = (k / d, k % d);
                (1 + i + 2 * j) as f64 * 0.37 + if i == j { 5.0 } else { 0.0 }
            })
            .collect()
    }

    #[test]
    fn the_saddle_quadratic_energy_and_gradient_are_derivatives_of_one_another() {
        let d = 6;
        let h = asymmetric(d);
        let x0 = dimer(1.2, 0.02);
        let quadratic = SaddleQuadratic::new(&x0, 0.7, &h).expect("finite expansion");
        let x: Vec<f64> = (0..d).map(|a| x0[a] + 0.1 * (a as f64 - 2.0)).collect();
        let (_, g) = quadratic.energy_gradient(&x);
        let step = 1.0 / 1024.0;
        for a in 0..d {
            let mut up = x.clone();
            let mut down = x.clone();
            up[a] += step;
            down[a] -= step;
            let (e_up, _) = quadratic.energy_gradient(&up);
            let (e_down, _) = quadratic.energy_gradient(&down);
            let derivative = (e_up - e_down) / (2.0 * step);
            assert!(
                (derivative - g[a]).abs() <= 1e-12 * (1.0 + g[a].abs()),
                "coordinate {a}: energy slope {derivative:e}, gradient {:e}",
                g[a]
            );
        }
    }

    #[test]
    fn the_saddle_quadratic_gradient_is_the_symmetric_part_times_the_displacement() {
        let d = 6;
        let h = asymmetric(d);
        let x0 = dimer(1.2, 0.02);
        let quadratic = SaddleQuadratic::new(&x0, 0.0, &h).expect("finite expansion");
        let x: Vec<f64> = (0..d).map(|a| x0[a] + 0.05 * (a as f64 + 1.0)).collect();
        let (_, g) = quadratic.energy_gradient(&x);
        for a in 0..d {
            let expected: f64 = (0..d)
                .map(|b| 0.5 * (h[a * d + b] + h[b * d + a]) * (x[b] - x0[b]))
                .sum();
            assert_eq!(g[a], expected);
        }
    }

    /// The check comes before the library is opened.
    #[test]
    fn a_saddle_hessian_with_one_triangle_is_refused() {
        let mut h = saddle_hessian(6);
        h[1] = 0.5;
        let x_ts = dimer(1.2, 0.02);
        let none = Path::new("no-such-library");
        let refused = GpCurvaturePes::new(Rest, none, &x_ts, 0.0, &h, HillPolicy::Gp, |_| {});
        let error = refused.err().expect("one triangle").to_string();
        assert!(
            error.contains("saddle_hessian: the Hessian has one triangle only"),
            "{error}"
        );
    }

    #[test]
    fn a_symmetric_saddle_hessian_is_kept_to_the_bit() {
        let d = 6;
        let mut h = asymmetric(d);
        for i in 0..d {
            for j in 0..i {
                h[j * d + i] = h[i * d + j];
            }
        }
        let quadratic = SaddleQuadratic::new(&dimer(1.2, 0.02), 0.0, &h).expect("finite expansion");
        assert_eq!(quadratic.h, h);
    }

    #[test]
    fn a_mean_of_finite_entries_that_would_overflow_is_formed_without_overflowing() {
        let d = 6;
        let x0 = dimer(1.2, 0.02);
        let big = f64::MAX;
        let mut h = vec![0.0; d * d];
        h[1] = 0.9 * big;
        h[d] = 0.8 * big;
        h[2 * d + 3] = -0.9 * big;
        h[3 * d + 2] = -0.8 * big;
        h[4 * d + 5] = big;
        h[5 * d + 4] = big;
        assert!((h[1] + h[d]).is_infinite(), "the plain sum overflows");
        let quadratic = SaddleQuadratic::new(&x0, 0.0, &h).expect("finite expansion");
        assert!(quadratic.h.iter().all(|v| v.is_finite()));
        assert_eq!(quadratic.h[1], quadratic.h[d]);
        assert_eq!(quadratic.h[1], 0.5 * h[1] + 0.5 * h[d]);
        assert_eq!(quadratic.h[2 * d + 3], quadratic.h[3 * d + 2]);
        assert_eq!(
            quadratic.h[2 * d + 3],
            0.5 * h[2 * d + 3] + 0.5 * h[3 * d + 2]
        );
        assert_eq!(
            quadratic.h[4 * d + 5],
            big,
            "a symmetric pair at the top keeps its value"
        );
        assert_eq!(quadratic.h[5 * d + 4], big);
    }

    #[test]
    fn a_symmetric_part_that_is_not_finite_refuses_the_expansion() {
        let d = 6;
        let x0 = dimer(1.2, 0.02);
        for (upper, lower) in [
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::INFINITY, 1.0),
            (f64::INFINITY, f64::NEG_INFINITY),
        ] {
            let mut h = vec![0.0; d * d];
            h[1] = upper;
            h[d] = lower;
            let refused = SaddleQuadratic::new(&x0, 0.0, &h);
            assert!(
                matches!(refused, Err(SiError::Value(_))),
                "{upper} and {lower} must refuse the expansion"
            );
        }
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_saddle_that_is_not_finite_is_refused() {
        let library = library();
        let x_ts = dimer(1.2, 0.02);
        let mut h = saddle_hessian(6);
        h[7] = f64::NAN;
        let refused = GpCurvaturePes::new(Rest, &library, &x_ts, 0.0, &h, HillPolicy::Gp, |_| {});
        assert!(matches!(
            refused,
            Err(SiError::Value(ref msg)) if msg == "saddle Hessian contains non-finite entries"
        ));
        let refused = GpCurvaturePes::new(
            Rest,
            &library,
            &x_ts,
            f64::INFINITY,
            &saddle_hessian(6),
            HillPolicy::Gp,
            |_| {},
        );
        assert!(matches!(
            refused,
            Err(SiError::Value(ref msg)) if msg == "saddle reference contains non-finite values"
        ));
    }

    fn rows(points: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut xs = Vec::new();
        let mut energy = Vec::new();
        let mut gradient = Vec::new();
        for x in points {
            let (e, g) = harmonic(x);
            xs.extend_from_slice(x);
            energy.push(e);
            gradient.extend_from_slice(&g);
        }
        (xs, energy, gradient)
    }

    fn four() -> Vec<Vec<f64>> {
        (0..4)
            .map(|i| dimer(1.0 + 0.15 * f64::from(i), 0.05 * f64::from(i)))
            .collect()
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_non_finite_energy_is_refused_and_the_geometry_learns_again_with_corrected_values() {
        let library = library();
        let mut pes = process(&library);
        let points = four();
        let (xs, mut energy, gradient) = rows(&points);
        let good = energy[2];
        energy[2] = f64::NAN;
        pes.learn_points(&xs, 4, &energy, &gradient);
        assert_eq!(pes.stats.observations, 3, "the finite rows joined");
        assert_eq!(pes.stats.rows_refused, 1);
        assert_eq!(pes.seen.len(), 3, "the refused geometry is not marked seen");
        let refused = pes
            .hessian(&points[0])
            .expect_err("the refusal is reported");
        assert!(matches!(
            refused,
            SiError::Runtime(ref msg)
                if msg == "1 row(s) with a non-finite geometry, energy or gradient were not learned; their geometries stay unseen"
        ));

        energy[2] = good;
        pes.learn_points(&xs, 4, &energy, &gradient);
        assert_eq!(pes.stats.observations, 4, "only the corrected row is new");
        assert_eq!(pes.seen.len(), 4);
        assert_eq!(pes.rows_e.len(), 4);
        assert_eq!(pes.rows_x.len(), 4 * 6);
        assert_eq!(pes.rows_g.len(), 4 * 6);
        pes.hessian(&points[0])
            .expect("the refusal is reported once");
        assert_eq!(pes.stats.fits, 1);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_non_finite_gradient_or_geometry_is_refused_and_recovers_the_same_way() {
        let library = library();
        let mut pes = process(&library);
        let points = four();
        let (xs, energy, mut gradient) = rows(&points);
        gradient[3 * 6 + 4] = f64::INFINITY;
        pes.learn_points(&xs, 4, &energy, &gradient);
        assert_eq!(pes.stats.observations, 3);
        assert_eq!(pes.stats.rows_refused, 1);
        let refused = pes
            .hessian(&points[0])
            .expect_err("the refusal is reported");
        assert!(matches!(
            refused,
            SiError::Runtime(ref msg)
                if msg == "1 row(s) with a non-finite geometry, energy or gradient were not learned; their geometries stay unseen"
        ));

        let (_, _, corrected) = rows(&points);
        pes.learn_points(&xs, 4, &energy, &corrected);
        assert_eq!(pes.stats.observations, 4);
        pes.hessian(&points[0]).expect("fits on the corrected rows");

        let mut bad_geometry = dimer(1.6, 0.0);
        bad_geometry[2] = f64::NAN;
        pes.learn_points(&bad_geometry, 1, &[0.0], &[0.0; 6]);
        assert_eq!(pes.stats.rows_refused, 2);
        assert_eq!(pes.stats.observations, 4);
        let refused = pes
            .hessian(&points[0])
            .expect_err("the refusal is reported");
        assert!(matches!(
            refused,
            SiError::Runtime(ref msg)
                if msg == "1 row(s) with a non-finite geometry, energy or gradient were not learned; their geometries stay unseen"
        ));
        assert!(pes.hessian(&points[0]).is_ok());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn rows_that_were_always_finite_never_report_a_refusal() {
        let library = library();
        let mut pes = process(&library);
        let (xs, energy, gradient) = rows(&four());
        pes.learn_points(&xs, 4, &energy, &gradient);
        pes.hessian(&dimer(1.1, 0.0)).expect("fit");
        assert_eq!(pes.stats.rows_refused, 0);
        assert_eq!(pes.stats.fits, 1);
        assert_eq!(pes.stats.observations, 4);
    }

    /// The harmonic dimer itself as an oracle; the process takes any `Pes`.
    struct Harmonic;

    impl Pes for Harmonic {
        fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
            let mut energy = Vec::new();
            let mut gradient = Vec::new();
            for x in xs.chunks(n_dof).take(n_geom) {
                let (e, g) = harmonic(x);
                energy.push(e);
                gradient.extend_from_slice(&g);
            }
            PesDeriv {
                energy,
                gradient: (deriv >= 1).then_some(gradient),
                hessian: (deriv >= 2).then(|| vec![0.0; n_geom * n_dof * n_dof]),
            }
        }
    }

    /// The judging scale of these tests, a caller's choice like any other.
    const SIGMAS: f64 = 3.0;

    type MarginalLikelihoodFit = unsafe extern "C" fn(
        *mut c_void,
        *const f64,
        usize,
        *const f64,
        usize,
        *const f64,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut f64,
        usize,
    ) -> c_int;

    /// A process holding the four dimers of [`four`] after its first (cold)
    /// fit. The default fit leaves gpridge's HS-SVD posterior, which cannot
    /// take an appended row; `cholesky` refits the same rows by marginal
    /// likelihood, outside the process, which leaves a Cholesky factor that can.
    fn trained<O: Pes>(
        oracle: O,
        library: &Path,
        policy: RefitPolicy,
        cholesky: bool,
    ) -> GpCurvaturePes<O> {
        let x_ts = dimer(1.2, 0.02);
        let mut pes = GpCurvaturePes::new(
            oracle,
            library,
            &x_ts,
            0.0,
            &saddle_hessian(6),
            HillPolicy::Gp,
            |cfg| {
                cfg.sigma2 = 1.0e-12;
                cfg.jitter_sigma2 = 1.0e-10;
            },
        )
        .expect("gpridge")
        .with_refit_policy(policy)
        .expect("the gpridge under test has the calls");
        // A judged fit selects the Cholesky factor. The default keeps none.
        if !cholesky {
            let select = pes.capi.model_set_hssvd_backend.expect("symbol");
            assert_eq!(unsafe { select(pes.model, 0) }, GPR_SUCCESS);
        }
        let (xs, energy, gradient) = rows(&four());
        pes.learn_points(&xs, 4, &energy, &gradient);
        pes.hessian(&x_ts).expect("first fit");
        assert_eq!((pes.stats.fits, pes.held), (1, 4));
        if cholesky {
            let mut report = [0.0f64; 6];
            let mut lengthscale = [0.0f64; 1];
            let rc = unsafe {
                let fit: Symbol<MarginalLikelihoodFit> = pes
                    .capi
                    ._lib
                    .get(b"gpr_model_train_marginal_likelihood_checked\0")
                    .expect("symbol");
                fit(
                    pes.model,
                    pes.rows_x.as_ptr(),
                    pes.rows_x.len(),
                    pes.rows_e.as_ptr(),
                    pes.rows_e.len(),
                    pes.rows_g.as_ptr(),
                    pes.rows_g.len(),
                    4,
                    6,
                    report.as_mut_ptr().cast(),
                    lengthscale.as_mut_ptr(),
                    lengthscale.len(),
                )
            };
            assert_eq!(rc, GPR_SUCCESS, "{}", pes.capi.error());
        }
        pes
    }

    fn stored<O: Pes>(pes: &GpCurvaturePes<O>) -> c_int {
        let n_observations: ModelNObservations =
            unsafe { sym(&pes.capi._lib, b"gpr_model_n_observations\0") }.expect("symbol");
        unsafe { n_observations(pes.model) }
    }

    /// Posterior mean and variance of the residual process at `x`, by the
    /// unchecked batch call, which the judge does not use.
    fn posterior<O: Pes>(pes: &GpCurvaturePes<O>, x: &[f64]) -> (f64, f64, Vec<f64>, Vec<f64>) {
        let (mut e, mut var_e) = ([0.0], [0.0]);
        let (mut g, mut var_g) = (vec![0.0; 6], vec![0.0; 6]);
        let rc = unsafe {
            (pes.capi.model_predict_batch)(
                pes.model,
                x.as_ptr(),
                e.as_mut_ptr(),
                g.as_mut_ptr(),
                var_e.as_mut_ptr(),
                var_g.as_mut_ptr(),
                1,
                6,
            )
        };
        assert_eq!(rc, GPR_SUCCESS, "{}", pes.capi.error());
        (e[0], var_e[0], g, var_g)
    }

    /// A row whose residual target is exactly `e_res`, `g_res`.
    fn learn_residual<O: Pes>(pes: &mut GpCurvaturePes<O>, x: &[f64], e_res: f64, g_res: &[f64]) {
        let (e_q, g_q) = pes.saddle.energy_gradient(x);
        let gradient: Vec<f64> = (0..6).map(|a| g_res[a] + g_q[a]).collect();
        pes.learn_points(x, 1, &[e_res + e_q], &gradient);
    }

    fn probe() -> Vec<f64> {
        dimer(1.27, 0.03)
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_judged_policy_finds_its_calls_in_the_library() {
        let mut capi = Capi::open(&library()).expect("library");
        assert!(capi.judge.is_none());
        capi.enable_judging().expect("calls");
        assert!(capi.judge.is_some());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_sigmas_are_the_callers_and_must_be_positive_and_finite() {
        let library = library();
        for sigmas in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let refused = process(&library).with_refit_policy(RefitPolicy::Judged { sigmas });
            assert!(
                matches!(
                    refused,
                    Err(SiError::Value(ref msg))
                        if msg == "RefitPolicy::Judged: sigmas must be positive and finite"
                ),
                "{sigmas}"
            );
        }
        assert!(process(&library)
            .with_refit_policy(RefitPolicy::Judged {
                sigmas: f64::MIN_POSITIVE
            })
            .is_ok());
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_default_refits_cold_on_every_batch_and_judges_nothing() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Cold, false);
        assert_eq!(pes.refit_policy(), RefitPolicy::Cold);
        assert!(
            pes.capi.judge.is_none(),
            "the default looks up no judging call"
        );
        learn_residual(&mut pes, &probe(), 0.0, &[0.0; 6]);
        pes.hessian(&probe()).expect("fit");
        assert_eq!(pes.stats.fits, 2);
        learn_residual(&mut pes, &dimer(1.31, 0.04), 0.0, &[0.0; 6]);
        pes.hessian(&probe()).expect("fit");
        assert_eq!(pes.stats.fits, 3);
        let s = pes.stats;
        assert_eq!(
            (
                s.appends,
                s.appends_refused,
                s.rows_judged,
                s.rows_contradicted
            ),
            (0, 0, 0, 0)
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_cold_policy_chosen_by_name_is_the_default() {
        let library = library();
        let mut by_default = trained(Rest, &library, RefitPolicy::default(), false);
        let mut by_name = trained(Rest, &library, RefitPolicy::Cold, false);
        for pes in [&mut by_default, &mut by_name] {
            learn_residual(pes, &probe(), 0.01, &[0.0; 6]);
            pes.hessian(&probe()).expect("fit");
        }
        assert_eq!(by_default.stats, by_name.stats);
        let a = by_default.predict(&probe(), 1).expect("predict");
        let b = by_name.predict(&probe(), 1).expect("predict");
        assert_eq!(a.0[0].to_bits(), b.0[0].to_bits());
        assert!(a
            .1
            .iter()
            .zip(&b.1)
            .all(|(u, v)| u.to_bits() == v.to_bits()));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_judged_first_fit_is_the_cold_fit() {
        let library = library();
        let pes = trained(
            Rest,
            &library,
            RefitPolicy::Judged { sigmas: SIGMAS },
            false,
        );
        let s = pes.stats;
        assert_eq!(
            (s.fits, s.rows_judged, s.appends, s.appends_refused),
            (1, 0, 0, 0)
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn an_explained_row_is_appended_and_counted_by_the_model() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        let (mean, var_e, gradient, var_g) = posterior(&pes, &probe());
        assert!(
            var_e > 0.0 && var_g.iter().all(|v| *v > 0.0),
            "the probe is a place the data leave open"
        );
        let within = 0.5 * SIGMAS * var_e.sqrt();
        learn_residual(&mut pes, &probe(), mean + within, &gradient);
        pes.hessian(&probe()).expect("append");
        let s = pes.stats;
        assert_eq!((s.fits, s.appends, s.appends_refused), (1, 1, 0));
        assert_eq!((s.rows_judged, s.rows_contradicted), (1, 0));
        assert_eq!((pes.held, stored(&pes)), (5, 5));
        assert!(!pes.stale);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_energy_alone_beyond_the_sigmas_is_contradicted_and_refits_cold() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        let (mean, var_e, gradient, _) = posterior(&pes, &probe());
        let beyond = 2.0 * SIGMAS * var_e.sqrt();
        learn_residual(&mut pes, &probe(), mean + beyond, &gradient);
        pes.hessian(&probe()).expect("cold refit");
        let s = pes.stats;
        assert_eq!(
            (s.fits, s.appends, s.rows_judged, s.rows_contradicted),
            (2, 0, 1, 1)
        );
        assert_eq!((pes.held, stored(&pes)), (5, 5));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn one_gradient_component_beyond_the_sigmas_is_contradicted() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        let (mean, _, mut gradient, var_g) = posterior(&pes, &probe());
        gradient[4] += 2.0 * SIGMAS * var_g[4].sqrt();
        learn_residual(&mut pes, &probe(), mean, &gradient);
        pes.hessian(&probe()).expect("cold refit");
        let s = pes.stats;
        assert_eq!(
            (s.fits, s.appends, s.rows_judged, s.rows_contradicted),
            (2, 0, 1, 1)
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_threshold_is_the_callers_sigmas() {
        let library = library();
        let mut verdicts = Vec::new();
        for sigmas in [SIGMAS, 4.0 * SIGMAS] {
            let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas }, true);
            let (mean, var_e, gradient, _) = posterior(&pes, &probe());
            learn_residual(
                &mut pes,
                &probe(),
                mean + 2.0 * SIGMAS * var_e.sqrt(),
                &gradient,
            );
            pes.hessian(&probe()).expect("fit");
            verdicts.push((pes.stats.rows_contradicted, pes.stats.appends));
        }
        assert_eq!(verdicts, vec![(1, 0), (0, 1)]);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn rows_are_judged_in_order_against_the_posterior_that_holds_the_rows_before_them() {
        let library = library();
        let policy = RefitPolicy::Judged { sigmas: SIGMAS };
        let first = probe();
        let mut second = probe();
        second[4] += 1.0e-3;
        let mut pes = trained(Rest, &library, policy, true);
        let (mean, var_e, gradient, _) = posterior(&pes, &first);
        let shift = 0.99 * SIGMAS * var_e.sqrt();
        let (first_target, second_target) = (mean + shift, mean - shift);

        // The posterior that holds the first row, from a twin process that
        // saw the first row alone.
        let mut twin = trained(Rest, &library, policy, true);
        learn_residual(&mut twin, &first, first_target, &gradient);
        twin.hessian(&first).expect("append");
        let (after, var_after, _, _) = posterior(&twin, &second);
        let (before, var_before, _, _) = posterior(&pes, &second);
        assert!(
            (second_target - before).abs() <= SIGMAS * var_before.sqrt(),
            "against the posterior before the batch the second row is explained"
        );
        assert!(
            (second_target - after).abs() > SIGMAS * var_after.sqrt(),
            "against the posterior that holds the first row it is contradicted"
        );

        learn_residual(&mut pes, &first, first_target, &gradient);
        learn_residual(&mut pes, &second, second_target, &gradient);
        pes.hessian(&first).expect("fit");
        let s = pes.stats;
        assert_eq!((s.rows_judged, s.appends, s.rows_contradicted), (2, 1, 1));
        assert_eq!(
            s.fits, 2,
            "the second row, contradicted by the first, refits cold"
        );
        assert_eq!((pes.held, stored(&pes)), (6, 6));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_posterior_that_cannot_take_an_append_is_refused_by_code_and_refits_cold() {
        let library = library();
        let mut pes = trained(
            Rest,
            &library,
            RefitPolicy::Judged { sigmas: SIGMAS },
            false,
        );
        let (mean, _, gradient, _) = posterior(&pes, &probe());
        let api = pes.capi.judge.expect("gate passed");
        let rc = unsafe {
            (api.append_fixed_checked)(
                pes.model,
                probe().as_ptr(),
                6,
                [mean].as_ptr(),
                1,
                gradient.as_ptr(),
                6,
                1,
                6,
            )
        };
        assert_eq!(
            rc, GPR_ERR_UNSUPPORTED,
            "the HS-SVD posterior refuses by code"
        );
        assert_eq!(
            stored(&pes),
            4,
            "a refused append leaves the model as it was"
        );
        learn_residual(&mut pes, &probe(), mean, &gradient);
        pes.hessian(&probe()).expect("cold refit");
        let s = pes.stats;
        assert_eq!((s.appends, s.appends_refused, s.fits), (0, 1, 2));
        assert_eq!((s.rows_judged, s.rows_contradicted), (1, 0));
        assert_eq!((pes.held, stored(&pes)), (5, 5));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn fitting_again_with_nothing_waiting_changes_nothing() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        let (mean, _, gradient, _) = posterior(&pes, &probe());
        learn_residual(&mut pes, &probe(), mean, &gradient);
        pes.hessian(&probe()).expect("append");
        let before = (pes.stats, pes.held, stored(&pes));
        pes.hessian(&probe()).expect("again");
        pes.hessian(&probe()).expect("and again");
        assert_eq!(before.0.fits, pes.stats.fits);
        assert_eq!(
            (before.0.appends, before.0.rows_judged),
            (pes.stats.appends, pes.stats.rows_judged)
        );
        assert_eq!((before.1, before.2), (pes.held, stored(&pes)));
    }

    static FAILURES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static REAL_APPEND: std::sync::OnceLock<ModelAppendFixedChecked> = std::sync::OnceLock::new();
    static FAULT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    const FAULT_NONE: usize = 0;
    const FAULT_ERROR: usize = 1;
    const FAULT_SILENT: usize = 2;

    /// The published append, except that the call that follows `FAILURES`
    /// successful ones fails: with an error status (`FAULT_ERROR`), or with a
    /// success that appended nothing (`FAULT_SILENT`).
    unsafe extern "C" fn faulty_append(
        model: *mut c_void,
        x: *const f64,
        x_len: usize,
        e: *const f64,
        e_len: usize,
        g: *const f64,
        g_len: usize,
        n: c_int,
        d: c_int,
    ) -> c_int {
        use std::sync::atomic::Ordering;
        let fault = FAULT.load(Ordering::SeqCst);
        if fault != FAULT_NONE {
            if FAILURES.load(Ordering::SeqCst) == 0 {
                FAULT.store(FAULT_NONE, Ordering::SeqCst);
                return if fault == FAULT_ERROR {
                    -99
                } else {
                    GPR_SUCCESS
                };
            }
            FAILURES.fetch_sub(1, Ordering::SeqCst);
        }
        (REAL_APPEND.get().expect("real append"))(model, x, x_len, e, e_len, g, g_len, n, d)
    }

    fn three_explained_rows(pes: &mut GpCurvaturePes<Rest>) {
        for k in 0..3 {
            let mut x = probe();
            x[4] += 0.04 * f64::from(k);
            let (mean, _, gradient, _) = posterior(pes, &x);
            learn_residual(pes, &x, mean, &gradient);
        }
    }

    fn failing_after(pes: &mut GpCurvaturePes<Rest>, successes: usize, fault: usize) {
        use std::sync::atomic::Ordering;
        let mut api = pes.capi.judge.expect("gate passed");
        REAL_APPEND.get_or_init(|| api.append_fixed_checked);
        api.append_fixed_checked = faulty_append;
        pes.capi.judge = Some(api);
        FAILURES.store(successes, Ordering::SeqCst);
        FAULT.store(fault, Ordering::SeqCst);
    }

    /// The faults share statics, so the two retry tests take turns.
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_failed_append_part_way_through_a_batch_is_a_typed_error_and_the_retry_counts_each_row_once(
    ) {
        let library = library();
        let _turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        three_explained_rows(&mut pes);
        failing_after(&mut pes, 1, FAULT_ERROR);
        let error = pes.hessian(&probe()).expect_err("the second append fails");
        assert!(matches!(error, SiError::Runtime(_)), "{error:?}");
        assert!(pes.stale, "the rows are still waiting");
        assert_eq!(pes.stats.appends, 1, "the first row was appended once");
        assert_eq!(
            pes.held, 0,
            "the model's state after a failed append is not trusted"
        );
        pes.hessian(&probe()).expect("the retry");
        assert_eq!(pes.rows_e.len(), 7);
        assert_eq!(stored(&pes), 7, "every row is in the model exactly once");
        assert_eq!(pes.held, 7);
        assert!(!pes.stale);
        assert_eq!(pes.stats.appends, 1, "the retry appended nothing twice");
        assert_eq!(pes.stats.fits, 2);
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn an_append_that_reports_success_without_adding_the_row_is_a_typed_error() {
        let library = library();
        let _turn = TURN.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        three_explained_rows(&mut pes);
        failing_after(&mut pes, 0, FAULT_SILENT);
        let error = pes.hessian(&probe()).expect_err("the count disagrees");
        assert!(matches!(error, SiError::Runtime(_)), "{error:?}");
        assert_eq!((pes.stats.appends, pes.held), (0, 0));
        assert!(pes.stale);
        pes.hessian(&probe()).expect("the retry");
        assert_eq!((stored(&pes), pes.held, pes.rows_e.len()), (7, 7, 7));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_judged_process_recovers_a_geometry_whose_first_row_was_not_finite() {
        let library = library();
        let mut pes = trained(Rest, &library, RefitPolicy::Judged { sigmas: SIGMAS }, true);
        let x = probe();
        let (mean, _, gradient, _) = posterior(&pes, &x);
        let (e_q, g_q) = pes.saddle.energy_gradient(&x);
        let mut broken: Vec<f64> = (0..6).map(|a| gradient[a] + g_q[a]).collect();
        broken[1] = f64::NAN;
        pes.learn_points(&x, 1, &[mean + e_q], &broken);
        let refused = pes.hessian(&x).expect_err("the refusal is reported");
        assert!(matches!(
            refused,
            SiError::Runtime(ref msg)
                if msg == "1 row(s) with a non-finite geometry, energy or gradient were not learned; their geometries stay unseen"
        ));
        assert_eq!(
            (
                pes.stats.rows_refused,
                pes.stats.rows_judged,
                pes.rows_e.len()
            ),
            (1, 0, 4)
        );
        learn_residual(&mut pes, &x, mean, &gradient);
        pes.hessian(&x).expect("the corrected row");
        assert_eq!((pes.stats.appends, pes.held, stored(&pes)), (1, 5, 5));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn the_process_takes_any_oracle() {
        let library = library();
        let mut pes = trained(
            Harmonic,
            &library,
            RefitPolicy::Judged { sigmas: SIGMAS },
            true,
        );
        pes.set_phase(Phase::Hill);
        let batch = [dimer(1.22, 0.01), dimer(1.33, 0.05), dimer(1.41, 0.02)].concat();
        let got = pes.evaluate(&batch, 3, 6, 2);
        assert_eq!(got.hessian.expect("curvature").len(), 3 * 36);
        let s = pes.stats;
        assert_eq!(
            s.rows_judged,
            s.appends + s.appends_refused + s.rows_contradicted
        );
        assert_eq!((pes.held, stored(&pes)), (7, 7));
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn abi_126_batch_hessian_and_trace_variance_work_against_libgpridge() {
        let library = library();
        let mut pes = trained(
            Harmonic,
            &library,
            RefitPolicy::Judged { sigmas: SIGMAS },
            true,
        );
        let xs = [dimer(1.22, 0.01), dimer(1.33, 0.05)].concat();
        let batch = pes.hessian_batch(&xs, 2).expect("ABI 1.26 batch Hessian");
        assert_eq!(batch.len(), 2 * 36);
        assert!(batch.iter().all(|v| v.is_finite()));
        let single0 = pes.hessian(&xs[..6]).expect("single Hessian");
        let max_diff = batch[..36]
            .iter()
            .zip(&single0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-6, "batch vs single Hessian diff {max_diff}");

        let mut eye = vec![0.0_f64; 36];
        for i in 0..6 {
            eye[i * 6 + i] = 1.0;
        }
        let var = pes
            .hessian_trace_variance(&xs[..6], &eye)
            .expect("ABI 1.26 Hessian trace variance");
        assert!(var.is_finite() && var >= 0.0, "trace variance {var}");
    }

    struct Saddle;

    impl Pes for Saddle {
        fn evaluate(&mut self, xs: &[f64], _: usize, _: usize, _: u8) -> PesDeriv {
            let slopes = |x: &[f64]| [-0.04 * x[0], 0.08 * x[1], 0.1 * x[2]];
            let energy = |x: &[f64]| slopes(x).iter().zip(x).map(|(g, c)| 0.5 * g * c).sum();
            PesDeriv {
                energy: xs.chunks_exact(3).map(energy).collect(),
                gradient: Some(xs.chunks_exact(3).flat_map(slopes).collect()),
                hessian: None,
            }
        }
    }

    unsafe extern "C" fn every_variance_rounds_to_zero(
        _: *mut c_void,
        _: *const c_void,
        _: *const f64,
        _: usize,
        _: c_int,
        _: c_int,
        _: *const f64,
        _: usize,
        out: *mut f64,
        points: usize,
        _: *mut c_void,
    ) -> c_int {
        unsafe { std::slice::from_raw_parts_mut(out, points) }.fill(0.0);
        GPR_SUCCESS
    }

    /// What is known along a path through the saddle of one atom between the atoms `held`,
    /// when gpridge gives each variance of a curvature as zero.
    fn known_without_variance(
        held: &[f64],
        gradient_noise: f64,
    ) -> Result<crate::dft::OrbitCurvature, SiError> {
        let atoms = 1 + held.len() / 3;
        let spec = GpAtomsSpec {
            atom_types: vec![0; atoms],
            atomic_nrs: vec![1; atoms],
            fixed_tail: held.to_vec(),
        };
        let mut pes = GpCurvaturePes::without_saddle_hessian(
            Saddle,
            &library(),
            &[0.0; 3],
            0.0,
            &spec,
            HillPolicy::Gp,
            |cfg| {
                cfg.sigma2 = 1e-10;
                cfg.jitter_sigma2 = 1e-12;
            },
        )
        .expect("a process");
        pes.capi.model_hessian_trace_variance_checked = Some(every_variance_rounds_to_zero);
        // Pulls along the distances to the held atoms, which add up to zero.
        let around = held.to_vec();
        pes.set_full_gradient_hook(move |oracle, x| {
            let mut full = oracle.evaluate(x, 1, 3, 1).gradient.expect("a gradient");
            let norm = around.iter().map(|h| h * h).sum::<f64>() / 3.0;
            for h in around.chunks_exact(3) {
                let pull = -(0..3).map(|a| full[a] * h[a]).sum::<f64>() / norm;
                full.extend((0..3).map(|a| pull * (h[a] - x[a])));
            }
            Ok(full)
        });
        let beside = [
            [0.1, 0.0, 0.0],
            [0.0, 0.05, 0.0],
            [0.0, 0.0, 0.05],
            [0.0; 3],
        ];
        let places: Vec<f64> = [1.0, -1.0]
            .iter()
            .flat_map(|side| beside.as_flattened().iter().map(move |c| side * c))
            .take(7 * 3)
            .collect();
        pes.acquire(&places, 7)?;
        let masses = [1822.8885; 3];
        crate::dft::learn_curvature_along_orbit(
            &mut pes,
            &crate::dft::HillVerifyOrbit {
                coeff: &[0.0, 0.0, 0.0, 0.05, 0.0, 0.0],
                correction: &[0.0; 6],
                k_count: 2,
                beta: 1.1 * std::f64::consts::TAU / (0.04_f64 / masses[0]).sqrt(),
                masses: &masses,
                min_nq: 8,
                tol: 1e-4,
                motion: crate::spectral::ExternalMotion::None,
            },
            gradient_noise,
            0.05,
            &mut crate::CallCounter::default(),
        )
    }

    const TETRAHEDRON: [f64; 12] = [
        -2.8, -2.8, -2.8, 2.8, 2.8, -2.8, 2.8, -2.8, 2.8, -2.8, 2.8, 2.8,
    ];

    /// gpridge gives a variance below its own rounding as zero. That curvature is known, and
    /// the forces that it comes from still have their noise.
    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_curvature_with_a_variance_below_the_rounding_has_the_noise_of_the_forces() {
        let known = known_without_variance(&TETRAHEDRON, 1e-4).expect("an error");
        assert_eq!((known.deviation, known.forces), (0.0, 0), "{known:?}");
        assert!(
            known.noise > 0.0 && known.error >= known.noise + known.beside,
            "{known:?}"
        );
        let louder = known_without_variance(&TETRAHEDRON, 2e-4).expect("an error");
        assert!(
            (louder.noise / known.noise - 2.0).abs() < 1e-9,
            "{louder:?}"
        );
    }

    #[test]
    #[ignore = "needs GPR_CAPI"]
    fn a_surface_without_one_of_the_motions_is_a_refusal_at_a_variance_of_zero() {
        // An atom alone: the surface has no distance that could change.
        for noise in [1e-4, 1e-8] {
            let alone = known_without_variance(&[], noise).expect_err("nothing is known");
            assert!(alone.to_string().contains("no variance"), "{alone}");
        }
        // Without a noise there is nothing that the error could have instead.
        let silent = known_without_variance(&TETRAHEDRON, 0.0).expect_err("no noise given");
        assert!(silent.to_string().contains("no variance"), "{silent}");
    }

    #[test]
    fn an_expansion_with_a_gradient_is_consistent() {
        let x0 = dimer(1.2, 0.02);
        let slope = [1.5, -2.25, 0.75, -1.5, 2.25, -0.75];
        let mut quadratic = SaddleQuadratic::new(&x0, -12.5, &asymmetric(6)).expect("finite");
        quadratic.g = slope.to_vec();
        assert_eq!(quadratic.energy_gradient(&x0), (-12.5, slope.to_vec()));

        let x: Vec<f64> = (0..6).map(|a| x0[a] + 0.07 * (a as f64 - 2.5)).collect();
        let (_, g) = quadratic.energy_gradient(&x);
        let step = 1.0 / 1024.0;
        for a in 0..6 {
            let energy = |shift: f64| {
                let mut moved = x.clone();
                moved[a] += shift;
                quadratic.energy_gradient(&moved).0
            };
            let derivative = (energy(step) - energy(-step)) / (2.0 * step);
            assert!((derivative - g[a]).abs() <= 1e-11, "coordinate {a}");
        }
    }

    #[test]
    fn a_reference_of_the_wrong_shape_is_refused() {
        let missing = Path::new("/nonexistent/libgpridge.so");
        for (x, g, h) in [(0, 0, 0), (4, 4, 16), (3, 2, 9), (3, 3, 4)] {
            let (x, g, h) = (vec![0.0; x], vec![0.0; g], vec![0.0; h]);
            let refused = GpCurvaturePes::new_with_gradient(
                Rest,
                missing,
                &x,
                0.0,
                &g,
                &h,
                HillPolicy::Gp,
                |_| {},
            );
            assert!(matches!(refused, Err(SiError::Value(_))));
        }
    }

    #[test]
    fn a_surface_can_move_to_another_thread() {
        fn assert_send<T: Send>() {}
        assert_send::<GpCurvaturePes<Silent>>();
    }
}
