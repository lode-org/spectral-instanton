//! Response-enriched channels and the global coherent-channel enclosure on the
//! CCI H₃ finite-difference CAP slab.
//!
//! The surface is the Minnesota POTLIB `cci` deposit served by potlibc,
//! either directly (`--potlibc path/to/libpotlibc.so`, bohr and hartree) or
//! through rgpot's potlibc engine (`--engine path/to/libpotlibc_engine.so`),
//! with `POTLIBC_PLUGIN_DIR` naming the plugin directory. The archived full-grid reference
//! `fd4-.08-8-4.5-.16-.03-481.json` supplies the collision energies and the
//! reactant levels; `full` recomputes its transmissions.
//!
//! ```text
//! si-cci-certificate --potlibc LIB --reference REF --out DIR full
//! si-cci-certificate ... enriched 6:12 6:16 5:11
//! si-cci-certificate ... inertia 6 12
//! si-cci-certificate ... panels 6 12
//! si-cci-certificate ... verify 6 12
//! si-cci-certificate ... wing 6 12 30
//! si-cci-certificate ... local 5
//! si-cci-certificate ... hybrid 6 12 30 [--target 1e-7] [--all]
//! si-cci-certificate ... thermal 6 12 30
//! ```
//!
//! Energy loops run in parallel under rayon; `RAYON_NUM_THREADS=1` gives the
//! single-thread timings.

#![cfg_attr(not(test), deny(clippy::disallowed_methods))]
#![cfg_attr(test, allow(clippy::disallowed_methods))]

use std::ffi::{c_char, c_int, CString};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use rayon::prelude::*;
use rgpot_core::engine::{EnginePotential, EngineRequest, PotlibcConfig};
use serde::Deserialize;
use serde_json::json;
use twofloat::TwoFloat;

use spectral_instanton::cap_slab_channels::{
    diatom_levels, full_slab, local_closed_check, wing_direct, ChannelBasis, FullSparse, Hybrid,
    LocalClosed, SlabDomain, SlabParams, WeightedModel,
};
use spectral_instanton::coherent_certificate::{
    clenshaw_curtis_rule, panel_cover, rule_rates, thermal_enclosure, verified_inertia,
    ThermalModel,
};
use spectral_instanton::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use spectral_instanton::SiError;

/// Mass of the mass-scaled Jacobi coordinate of H + H₂ (electron masses).
const H_MASS: f64 = 1.00782503223 * 1822.888486209;

/// Archived CCI H₃ collinear slab geometry `fd4-.08-8-4.5-.16-.03`.
fn cci_reference_slab() -> SlabParams {
    let length = 8.0;
    SlabParams {
        dx: 0.08,
        length,
        cap_start: 4.5,
        v_cut: 0.16,
        cap_strength: 0.03,
        mass: H_MASS,
        wedge_slope: 3f64.sqrt(),
        wedge_offset: 0.3,
        y_stop: 3f64.sqrt() * length + 6.0,
    }
}

/// Collinear H₃ Cartesian geometries (bohr) for skewed `(x, y)`, with
/// `R₁₂ = (√2 y + √6 x)/2` and `R₂₃ = (√2 y − √6 x)/2` rounded once.
fn collinear_bohr(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let s2 = TwoFloat::from(2.0).sqrt();
    let s6 = TwoFloat::from(6.0).sqrt();
    let mut cart = Vec::with_capacity(9 * xs.len());
    for (&x, &y) in xs.iter().zip(ys) {
        let a = f64::from((s2 * y + s6 * x) / 2.0);
        let b = f64::from((s2 * y - s6 * x) / 2.0);
        cart.extend_from_slice(&[0.0, 0.0, 0.0, 0.0, 0.0, a, 0.0, 0.0, a + b]);
    }
    cart
}

/// Primary route: CCI H₃ via rgpot's potlibc engine using `rgpot_core::engine::PotlibcConfig`.
struct RgpotPotlib {
    engine: EnginePotential,
}

impl RgpotPotlib {
    fn open(library: &Path, surface: &str) -> Result<Self, SiError> {
        let config = PotlibcConfig::new(surface, 0)
            .map_err(|e| SiError::value(format!("potlibc config({surface}): {e}")))?;
        let engine = unsafe { EnginePotential::load(library, config.as_bytes()) }.map_err(|e| {
            SiError::runtime(format!("load rgpot engine {}: {e}", library.display()))
        })?;
        Ok(Self { engine })
    }

    fn skewed(&mut self, xs: &[f64], ys: &[f64]) -> Result<Vec<f64>, SiError> {
        let cart: Vec<f64> = collinear_bohr(xs, ys)
            .iter()
            .map(|v| v * BOHR_TO_ANGSTROM)
            .collect();
        let z = [1i32, 1, 1];
        let cell = [100.0, 0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0, 100.0];
        let n = xs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let boxes: Vec<f64> = (0..n).flat_map(|_| cell).collect();
        match self.engine.force_batch(&z, &cart, &boxes) {
            Ok(ev) => Ok(ev.iter().map(|r| r.energy / HARTREE_TO_EV).collect()),
            Err(_) => cart
                .chunks_exact(9)
                .map(|g| {
                    let req = EngineRequest {
                        positions: g,
                        atomic_numbers: &z,
                        box_matrix: &cell,
                    };
                    self.engine
                        .force(&req)
                        .map(|r| r.energy / HARTREE_TO_EV)
                        .map_err(|e| SiError::runtime(format!("rgpot engine: {e}")))
                })
                .collect(),
        }
    }
}

type PotlibcCreate = unsafe extern "C" fn(*const c_char, *mut *mut std::ffi::c_void) -> c_int;
type PotlibcDestroy = unsafe extern "C" fn(*mut std::ffi::c_void);
type PotlibcEvaluate =
    unsafe extern "C" fn(*mut std::ffi::c_void, usize, *const f64, *mut f64, *mut f64) -> c_int;
type PotlibcHvp =
    unsafe extern "C" fn(*mut std::ffi::c_void, usize, *const f64, *const f64, *mut f64) -> c_int;
type PotlibcGradientJet = unsafe extern "C" fn(
    *mut std::ffi::c_void,
    usize,
    usize,
    *const f64,
    *const f64,
    *mut f64,
    *mut JetReport,
) -> c_int;

/// `POTLIBC_ERROR_UNSUPPORTED` in `potlibc_status`.
const POTLIBC_ERROR_UNSUPPORTED: c_int = 10;

/// `potlibc_jet_report`.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
struct JetReport {
    operations: i64,
    scale: f64,
}

/// Optional direct `libpotlibc.so` parity and derivative adapter (kept private to this benchmark driver).
struct Potlibc {
    _lib: libloading::Library,
    handle: *mut std::ffi::c_void,
    destroy: PotlibcDestroy,
    evaluate: PotlibcEvaluate,
    hvp: Option<PotlibcHvp>,
    gradient_jet: Option<PotlibcGradientJet>,
}

// Calls on one handle never overlap: every method takes `&mut self`.
unsafe impl Send for Potlibc {}

impl Potlibc {
    fn open(library: &Path, surface: &str) -> Result<Self, SiError> {
        let lib = unsafe { libloading::Library::new(library) }
            .map_err(|e| SiError::runtime(format!("open {}: {e}", library.display())))?;
        let create: PotlibcCreate = *unsafe { lib.get::<PotlibcCreate>(b"potlibc_create\0") }
            .map_err(|e| SiError::runtime(format!("potlibc_create: {e}")))?;
        let destroy: PotlibcDestroy =
            *unsafe { lib.get::<PotlibcDestroy>(b"potlibc_destroy\0") }
                .map_err(|e| SiError::runtime(format!("potlibc_destroy: {e}")))?;
        let evaluate: PotlibcEvaluate =
            *unsafe { lib.get::<PotlibcEvaluate>(b"potlibc_evaluate\0") }
                .map_err(|e| SiError::runtime(format!("potlibc_evaluate: {e}")))?;
        let hvp: Option<PotlibcHvp> =
            unsafe { lib.get::<PotlibcHvp>(b"potlibc_hessian_vector_product\0") }
                .ok()
                .map(|f| *f);
        let gradient_jet: Option<PotlibcGradientJet> =
            unsafe { lib.get::<PotlibcGradientJet>(b"potlibc_gradient_jet\0") }
                .ok()
                .map(|f| *f);
        let id = CString::new(surface).map_err(|_| SiError::value("surface id has a NUL"))?;
        let mut handle = std::ptr::null_mut();
        let status = unsafe { create(id.as_ptr(), &mut handle) };
        if status != 0 || handle.is_null() {
            return Err(SiError::runtime(format!(
                "potlibc_create({surface}) status {status}"
            )));
        }
        Ok(Self {
            _lib: lib,
            handle,
            destroy,
            evaluate,
            hvp,
            gradient_jet,
        })
    }

    fn energies(&mut self, x: &[f64], atoms: usize) -> Result<Vec<f64>, SiError> {
        let count = x.len() / (3 * atoms);
        let mut e = vec![0.0; count];
        if count == 0 {
            return Ok(e);
        }
        let status = unsafe {
            (self.evaluate)(
                self.handle,
                count,
                x.as_ptr(),
                e.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(SiError::runtime(format!(
                "potlibc_evaluate status {status}"
            )));
        }
        Ok(e)
    }

    fn energies_forces(
        &mut self,
        x: &[f64],
        atoms: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), SiError> {
        let count = x.len() / (3 * atoms);
        let mut e = vec![0.0; count];
        let mut f = vec![0.0; x.len()];
        if count == 0 {
            return Ok((e, f));
        }
        let status = unsafe {
            (self.evaluate)(
                self.handle,
                count,
                x.as_ptr(),
                e.as_mut_ptr(),
                f.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(SiError::runtime(format!(
                "potlibc_evaluate status {status}"
            )));
        }
        Ok((e, f))
    }

    fn hessian_products(
        &mut self,
        x: &[f64],
        direction: &[f64],
        atoms: usize,
    ) -> Result<Vec<f64>, SiError> {
        let hvp = self
            .hvp
            .ok_or_else(|| SiError::runtime("potlibc_hessian_vector_product is missing"))?;
        let count = x.len() / (3 * atoms);
        let mut out = vec![0.0; x.len()];
        if count == 0 {
            return Ok(out);
        }
        let status = unsafe {
            hvp(
                self.handle,
                count,
                x.as_ptr(),
                direction.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(SiError::runtime(format!(
                "potlibc_hessian_vector_product status {status}"
            )));
        }
        Ok(out)
    }

    fn gradient_jet(
        &mut self,
        x: &[f64],
        direction: &[f64],
        atoms: usize,
        order: usize,
    ) -> Result<(Vec<f64>, JetReport), SiError> {
        let jet_fn = self.gradient_jet.ok_or(SiError::NoDirectional)?;
        let count = x.len() / (3 * atoms);
        let mut out = vec![0.0; order * x.len()];
        let mut report = JetReport::default();
        let status = unsafe {
            jet_fn(
                self.handle,
                count,
                order,
                x.as_ptr(),
                direction.as_ptr(),
                out.as_mut_ptr(),
                &mut report,
            )
        };
        match status {
            0 => Ok((out, report)),
            POTLIBC_ERROR_UNSUPPORTED => Err(SiError::NoDirectional),
            _ => Err(SiError::runtime(format!(
                "potlibc_gradient_jet status {status}"
            ))),
        }
    }

    fn skewed_jet(&mut self, q: &[f64], deriv: u8) -> Result<SkewedJet, SiError> {
        let n = q.len() / 2;
        let xs: Vec<f64> = (0..n).map(|i| q[2 * i]).collect();
        let ys: Vec<f64> = (0..n).map(|i| q[2 * i + 1]).collect();
        let cart = collinear_bohr(&xs, &ys);
        let jac = SKEW_JACOBIAN;
        let (energy, force) = self.energies_forces(&cart, 3)?;
        let gradient = (deriv >= 1).then(|| {
            (0..n)
                .flat_map(|i| {
                    let fz = [force[9 * i + 2], force[9 * i + 5], force[9 * i + 8]];
                    jac.map(|row| -(row[0] * fz[0] + row[1] * fz[1] + row[2] * fz[2]))
                })
                .collect::<Vec<f64>>()
        });
        let hessian = if deriv >= 2 {
            let mut h = vec![0.0; 4 * n];
            for (col, row) in jac.iter().enumerate() {
                let dir: Vec<f64> = (0..n)
                    .flat_map(|_| [0.0, 0.0, row[0], 0.0, 0.0, row[1], 0.0, 0.0, row[2]])
                    .collect();
                let hd = self.hessian_products(&cart, &dir, 3)?;
                for i in 0..n {
                    let hz = [hd[9 * i + 2], hd[9 * i + 5], hd[9 * i + 8]];
                    for (r, jr) in jac.iter().enumerate() {
                        h[4 * i + 2 * r + col] = jr[0] * hz[0] + jr[1] * hz[1] + jr[2] * hz[2];
                    }
                }
            }
            Some(h)
        } else {
            None
        };
        Ok(SkewedJet {
            energy,
            gradient,
            hessian,
        })
    }

    fn skewed(&mut self, xs: &[f64], ys: &[f64]) -> Result<Vec<f64>, SiError> {
        self.energies(&collinear_bohr(xs, ys), 3)
    }
}

impl Drop for Potlibc {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}

/// `∂X/∂(x, y)` of the collinear geometry, nonzero along the axis only:
/// rows are `x` and `y`, columns atoms 1 to 3.
const SKEW_JACOBIAN: [[f64; 3]; 2] = [
    [0.0, 1.224_744_871_391_589, 0.0],
    [
        0.0,
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::SQRT_2,
    ],
];

#[derive(Debug, Clone)]
struct SkewedJet {
    energy: Vec<f64>,
    gradient: Option<Vec<f64>>,
    hessian: Option<Vec<f64>>,
}

/// Collinear CCI H₃ surface in skewed coordinates as a [`spectral_instanton::Pes`].
struct CollinearCci {
    pot: Potlibc,
}

impl CollinearCci {
    fn lift(x: &[f64], v: &[f64]) -> Result<(Vec<f64>, [f64; 9]), SiError> {
        if x.len() != 2 || v.len() != 2 {
            return Err(SiError::value(
                "the collinear CCI surface has two coordinates",
            ));
        }
        let mut dir = [0.0; 9];
        for atom in 0..3 {
            dir[3 * atom + 2] = SKEW_JACOBIAN[0][atom] * v[0] + SKEW_JACOBIAN[1][atom] * v[1];
        }
        Ok((collinear_bohr(&x[..1], &x[1..]), dir))
    }
}

impl spectral_instanton::Pes for CollinearCci {
    fn evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> spectral_instanton::PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .expect("potlibc collinear CCI evaluation")
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        _n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<spectral_instanton::PesDeriv, SiError> {
        if n_dof != 2 {
            return Err(SiError::value(
                "the collinear CCI surface has two coordinates",
            ));
        }
        let jet = self.pot.skewed_jet(xs, deriv)?;
        Ok(spectral_instanton::PesDeriv {
            energy: jet.energy,
            gradient: jet.gradient,
            hessian: jet.hessian,
        })
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let (cart, dir) = Self::lift(x, v)?;
        let hd = self.pot.hessian_products(&cart, &dir, 3)?;
        Ok(SKEW_JACOBIAN
            .iter()
            .map(|row| (0..3).map(|atom| row[atom] * hd[3 * atom + 2]).sum())
            .collect())
    }

    fn directional(
        &mut self,
        x: &[f64],
        v: &[f64],
    ) -> Result<spectral_instanton::DirectionalProduct, SiError> {
        let (cart, dir) = Self::lift(x, v)?;
        let (jet, report) = self.pot.gradient_jet(&cart, &dir, 3, 3)?;
        let project = |k: usize| -> Vec<f64> {
            SKEW_JACOBIAN
                .iter()
                .map(|row| {
                    (0..3)
                        .map(|atom| row[atom] * jet[9 * k + 3 * atom + 2])
                        .sum()
                })
                .collect()
        };
        Ok(spectral_instanton::DirectionalProduct {
            value: project(0),
            cubic: project(1),
            quartic: project(2),
            ops: u64::try_from(report.operations.max(0)).unwrap_or(u64::MAX),
            scale: report.scale,
        })
    }
}

const TEMPERATURES: [f64; 6] = [172.0, 180.0, 200.0, 250.0, 300.0, 340.0];

#[derive(Parser)]
#[command(about = "CCI H3 response-enriched channels and coherent enclosure")]
struct Cli {
    /// libpotlibc.so, called directly in bohr and hartree.
    #[arg(long, required_unless_present = "engine")]
    potlibc: Option<PathBuf>,
    /// rgpot potlibc engine library (`libpotlibc_engine.so`), used instead of
    /// `--potlibc`.
    #[arg(long, conflicts_with = "potlibc")]
    engine: Option<PathBuf>,
    /// Archived full-grid reference JSON.
    #[arg(long)]
    reference: PathBuf,
    /// Output directory for JSON records.
    #[arg(long, default_value = ".")]
    out: PathBuf,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Repeat the full-grid transmissions and rates.
    Full,
    /// Whole-grid sparse direct CAP flux baseline, `4 Tr[W_L G W_R G*]`.
    Direct {
        /// Also write `H − iW` as Matrix Market and the absorbers as JSON,
        /// for timing other sparse solvers on the same operator.
        #[arg(long)]
        export: bool,
        /// Every `stride`-th energy only; rates need the default 1.
        #[arg(long, default_value_t = 1)]
        stride: usize,
    },
    /// Energy-quadrature error of the Simpson rates: Clenshaw-Curtis panels
    /// of the full-grid transmission at two degrees.
    Quadrature {
        /// Panels over the energy interval.
        #[arg(long, default_value_t = 30)]
        panels: usize,
        /// Lower and higher Clenshaw-Curtis degree per panel.
        #[arg(long, default_value_t = 16)]
        low: usize,
        #[arg(long, default_value_t = 32)]
        high: usize,
    },
    /// Reduced transmissions and rates for `m:k` pairs.
    Enriched { pairs: Vec<String> },
    /// Enriched models with the seed rank chosen from the top energy.
    Threshold,
    /// Reactant H₂ levels from the surface with the third atom at each
    /// distance in `far` (bohr), against the archived levels.
    Levels {
        #[arg(long, value_delimiter = ',', default_value = "20,40,80")]
        far: Vec<f64>,
    },
    /// Local exact high-channel closure comparison for each `k`.
    Closed { ks: Vec<usize> },
    /// Weighted inertia at 17 energies with bisected gamma.
    Inertia { m: usize, k: usize },
    /// Dyadic energy panels over the whole interval.
    Panels { m: usize, k: usize },
    /// Directed-rounding inertia of the hybrid J at eight energies.
    Verify { m: usize, k: usize, cut: usize },
    /// QR wing recursion against direct elimination at eight energies.
    Wing { m: usize, k: usize, cut: usize },
    /// Local closed-channel Schur certificate on every slice.
    Local { m: usize },
    /// Hybrid primal-dual enclosure of the full discrete transmission.
    Hybrid {
        m: usize,
        k: usize,
        cut: usize,
        #[arg(long, default_value_t = 1e-7)]
        target: f64,
        /// All 481 energies instead of eight.
        #[arg(long)]
        all: bool,
    },
    /// Thermal rate intervals from a `hybrid --all` record.
    Thermal { m: usize, k: usize, cut: usize },
    /// Collinear saddle, crossover temperature and the stationary instanton
    /// orbit at `ratio · β_c`, from potlibc's analytic forces and Hessian
    /// products (needs `--potlibc`).
    Saddle {
        #[arg(long, default_value_t = 2.0)]
        ratio: f64,
    },
    /// Certified rates on a composite Clenshaw-Curtis rule: the hybrid
    /// certificate at every node, carried through the positive weights.
    ThermalRule {
        m: usize,
        k: usize,
        cut: usize,
        #[arg(long, default_value_t = 60)]
        panels: usize,
        /// Even degree; the half-degree rule on the same nodes estimates the
        /// rule's own quadrature error.
        #[arg(long, default_value_t = 128)]
        degree: usize,
        #[arg(long, default_value_t = 1e-7)]
        target: f64,
    },
}

#[derive(Deserialize)]
struct Reference {
    energies: Vec<f64>,
    levels: Vec<f64>,
    p: Vec<f64>,
    rates: Vec<f64>,
}

const SAMPLE: [usize; 8] = [0, 15, 50, 100, 150, 250, 350, 480];

fn write(
    out: &Path,
    name: &str,
    value: &serde_json::Value,
) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let path = out.join(name);
    std::fs::write(&path, serde_json::to_string_pretty(value)?)?;
    eprintln!("wrote {}", path.display());
    Ok(())
}

fn thermal(r: &Reference) -> ThermalModel {
    ThermalModel {
        energies: r.energies.clone(),
        levels: r.levels.clone(),
        mass: H_MASS,
    }
}

fn rates(r: &Reference, p: &[f64]) -> Result<Vec<f64>, Box<dyn std::error::Error>> {
    let w = thermal(r).weights(&TEMPERATURES)?;
    Ok(w.iter()
        .map(|row| row.iter().zip(p).map(|(a, b)| a * b).sum())
        .collect())
}

/// Rates and error measures of transmissions `p` against the archive,
/// merged into `row`.
fn error_row(
    r: &Reference,
    p: &[f64],
    mut row: serde_json::Value,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let rt = rates(r, p)?;
    let w = thermal(r).weights(&TEMPERATURES)?;
    let werr = w
        .iter()
        .map(|wr| {
            let num: f64 = wr
                .iter()
                .zip(p.iter().zip(&r.p))
                .map(|(a, (x, y))| a * (x - y).abs())
                .sum();
            let den: f64 = wr.iter().zip(&r.p).map(|(a, y)| a * y).sum();
            num / den
        })
        .fold(0.0, f64::max);
    let err = rt
        .iter()
        .zip(&r.rates)
        .map(|(a, b)| (a / b - 1.0).abs())
        .fold(0.0, f64::max);
    let obj = row.as_object_mut().ok_or("row is an object")?;
    obj.insert("rates".into(), json!(rt));
    obj.insert("max_relative".into(), json!(err));
    obj.insert("max_weighted_spectrum_error".into(), json!(werr));
    obj.insert("threads".into(), json!(rayon::current_num_threads()));
    Ok(row)
}

fn enriched_row(
    domain: &SlabDomain,
    r: &Reference,
    m: usize,
    k: usize,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let s = Instant::now();
    let basis = ChannelBasis::build(domain, m, k, r.energies[0])?;
    let red = basis.reduced(domain);
    let setup = s.elapsed().as_secs_f64();
    let s = Instant::now();
    let p: Vec<f64> = r.energies.par_iter().map(|&e| red.eval(e)).collect();
    let sec = s.elapsed().as_secs_f64();
    let row = error_row(
        r,
        &p,
        json!({"m": m, "k": k, "lead": red.lead_dim(), "center": red.center_dim(),
        "setup": setup, "seconds": sec, "total": setup + sec}),
    )?;
    eprintln!("{row}");
    Ok(row)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    faer::set_global_parallelism(faer::Par::Seq);
    let cli = Cli::parse();
    let reference: Reference = serde_json::from_str(&std::fs::read_to_string(&cli.reference)?)?;
    let es = &reference.energies;
    let t0 = Instant::now();
    let domain = if let Some(lib) = &cli.engine {
        let mut pes = RgpotPotlib::open(lib, "cci")?;
        SlabDomain::new(cci_reference_slab(), |x, y| pes.skewed(x, y))?
    } else {
        let lib = cli.potlibc.as_ref().ok_or("--potlibc or --engine")?;
        let mut pes = Potlibc::open(lib, "cci")?;
        SlabDomain::new(cci_reference_slab(), |x, y| pes.skewed(x, y))?
    };
    let domain_seconds = t0.elapsed().as_secs_f64();
    eprintln!(
        "domain: {} slices, {} points, {:.3} s, threads {}",
        domain.slices.len(),
        domain.dof(),
        domain_seconds,
        rayon::current_num_threads()
    );
    let ref_rates = &reference.rates;
    match cli.cmd {
        Cmd::Full => {
            let full = full_slab(&domain);
            let s = Instant::now();
            let p: Vec<f64> = es.par_iter().map(|&e| full.eval(e)).collect();
            let sec = s.elapsed().as_secs_f64();
            let r = rates(&reference, &p)?;
            let max_p = p
                .iter()
                .zip(&reference.p)
                .map(|(a, b)| (a - b).abs() / b.abs().max(1e-300))
                .fold(0.0, f64::max);
            let max_rate = r
                .iter()
                .zip(ref_rates)
                .map(|(a, b)| (a / b - 1.0).abs())
                .fold(0.0, f64::max);
            write(
                &cli.out,
                "full.json",
                &json!({"dof": domain.dof(), "lead": full.lead_dim(), "center": full.center_dim(),
                    "seconds": sec, "threads": rayon::current_num_threads(), "rates": r,
                    "max_relative_p_vs_archive": max_p, "max_relative_rate_vs_archive": max_rate, "p": p}),
            )?;
        }
        Cmd::Direct { export, stride } => {
            let s = Instant::now();
            let direct = FullSparse::new(&domain)?;
            let setup = s.elapsed().as_secs_f64();
            if export {
                use std::io::Write as _;
                let a = direct.matrix();
                let mut f =
                    std::io::BufWriter::new(std::fs::File::create(cli.out.join("full-grid.mtx"))?);
                writeln!(f, "%%MatrixMarket matrix coordinate complex general")?;
                writeln!(
                    f,
                    "{} {} {}",
                    a.nrows(),
                    a.ncols(),
                    a.symbolic().compute_nnz()
                )?;
                for j in 0..a.ncols() {
                    let rows = a.symbolic().row_idx_of_col_raw(j);
                    let vals = a.val_of_col(j);
                    for (i, v) in rows.iter().zip(vals) {
                        writeln!(f, "{} {} {:e} {:e}", i + 1, j + 1, v.re, v.im)?;
                    }
                }
                let (l, r) = direct.absorbers();
                write(
                    &cli.out,
                    "full-grid-absorbers.json",
                    &json!({"left": l, "right": r, "energies": es}),
                )?;
            }
            let idx: Vec<usize> = (0..es.len()).step_by(stride.max(1)).collect();
            let s = Instant::now();
            let p: Vec<f64> = idx
                .par_iter()
                .map(|&j| direct.eval(es[j]))
                .collect::<Result<_, _>>()?;
            let sec = s.elapsed().as_secs_f64();
            let max_p = p
                .iter()
                .zip(&idx)
                .map(|(a, &j)| (a - reference.p[j]).abs() / reference.p[j].abs().max(1e-300))
                .fold(0.0, f64::max);
            let (r, max_rate) = if idx.len() == es.len() {
                let r = rates(&reference, &p)?;
                let m = r
                    .iter()
                    .zip(ref_rates)
                    .map(|(a, b)| (a / b - 1.0).abs())
                    .fold(0.0, f64::max);
                (Some(r), Some(m))
            } else {
                (None, None)
            };
            let (left, right) = direct.ports();
            write(
                &cli.out,
                if stride > 1 {
                    "direct-stride.json"
                } else {
                    "direct.json"
                },
                &json!({"dof": direct.dim(), "left_ports": left, "right_ports": right, "energies": idx.len(),
                    "stride": stride, "setup": setup, "seconds": sec, "seconds_per_energy": sec / idx.len() as f64,
                    "threads": rayon::current_num_threads(), "rates": r,
                    "max_relative_p_vs_archive": max_p, "max_relative_rate_vs_archive": max_rate, "p": p}),
            )?;
        }
        Cmd::Quadrature { panels, low, high } => {
            let full = full_slab(&domain);
            let model = thermal(&reference);
            let (lo, hi) = (es[0], es[es.len() - 1]);
            let edges: Vec<f64> = (0..=panels)
                .map(|i| lo + (hi - lo) * i as f64 / panels as f64)
                .collect();
            let node = |a: f64, b: f64, d: usize, i: usize| {
                0.5 * (a + b)
                    + 0.5
                        * (b - a)
                        * rgsafemath_core::cos_certified(std::f64::consts::PI * i as f64 / d as f64)
            };
            let mut energies = Vec::new();
            for w in edges.windows(2) {
                for d in [low, high] {
                    energies.extend((0..=d).map(|i| node(w[0], w[1], d, i)));
                }
            }
            energies.sort_by(f64::total_cmp);
            energies.dedup();
            let s = Instant::now();
            let p: Vec<f64> = energies.par_iter().map(|&e| full.eval(e)).collect();
            let sec = s.elapsed().as_secs_f64();
            let lookup: std::collections::HashMap<u64, f64> = energies
                .iter()
                .zip(&p)
                .map(|(e, v)| (e.to_bits(), *v))
                .collect();
            let simpson = rates(&reference, &reference.p)?;
            let mut rows = Vec::new();
            for (ti, &t) in TEMPERATURES.iter().enumerate() {
                let (beta, fac) = model.boltzmann(t);
                let mut total = [0.0f64; 2];
                let mut rounding = [0.0f64; 2];
                for w in edges.windows(2) {
                    for (slot, d) in [low, high].into_iter().enumerate() {
                        let panel = gauss_jacobi_quad::clenshaw_curtis_panel(w[0], w[1], d, |e| {
                            let pe = lookup
                                .get(&e.to_bits())
                                .copied()
                                .ok_or("node outside the sampled set")?;
                            Ok::<_, &str>((
                                pe * rgsafemath_core::exp_certified(-beta * (e - lo)) * fac,
                                0.0,
                            ))
                        })
                        .map_err(|e| format!("Clenshaw-Curtis panel: {e:?}"))?;
                        total[slot] += panel.value;
                        rounding[slot] += panel.rounding;
                    }
                }
                let row = json!({"temperature": t, "simpson_481": simpson[ti],
                    "cc_low": total[0], "cc_high": total[1],
                    "cc_low_vs_high": (total[0] / total[1] - 1.0).abs(),
                    "simpson_vs_cc_high": (simpson[ti] / total[1] - 1.0).abs(),
                    "archive_rate": ref_rates[ti]});
                eprintln!("{row}");
                rows.push(row);
            }
            write(
                &cli.out,
                "quadrature.json",
                &json!({"panels": panels, "low": low, "high": high, "energies": energies.len(),
                    "seconds": sec, "threads": rayon::current_num_threads(), "rows": rows}),
            )?;
        }
        Cmd::Enriched { pairs } => {
            let mut rows = Vec::new();
            for pair in pairs {
                let (m, k) = pair.split_once(':').ok_or("pairs are m:k")?;
                rows.push(enriched_row(&domain, &reference, m.parse()?, k.parse()?)?);
            }
            write(&cli.out, "enriched.json", &json!(rows))?;
        }
        Cmd::Levels { far } => {
            let mut skew: Box<
                dyn FnMut(&[f64], &[f64]) -> Result<Vec<f64>, spectral_instanton::SiError>,
            > = if let Some(lib) = &cli.engine {
                let mut pes = RgpotPotlib::open(lib, "cci")?;
                Box::new(move |x, y| pes.skewed(x, y))
            } else {
                let lib = cli.potlibc.as_ref().ok_or("--potlibc or --engine")?;
                let mut pes = Potlibc::open(lib, "cci")?;
                Box::new(move |x, y| pes.skewed(x, y))
            };
            let (s2, s6) = (2f64.sqrt(), 6f64.sqrt());
            let mut rows = Vec::new();
            for r2 in far {
                let s = Instant::now();
                let lv = diatom_levels(
                    |r1: &[f64], r2: &[f64]| {
                        let x: Vec<f64> = r1.iter().zip(r2).map(|(a, b)| (a - b) / s6).collect();
                        let y: Vec<f64> = r1.iter().zip(r2).map(|(a, b)| (a + b) / s2).collect();
                        skew(&x, &y)
                    },
                    H_MASS,
                    0.004,
                    10.0,
                    r2,
                    reference.levels.len(),
                )?;
                let sec = s.elapsed().as_secs_f64();
                let diff = lv
                    .iter()
                    .zip(&reference.levels)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                let row =
                    json!({"far": r2, "levels": lv, "max_abs_vs_archive": diff, "seconds": sec});
                eprintln!("{row}");
                rows.push(row);
            }
            write(
                &cli.out,
                "levels.json",
                &json!({"archive": reference.levels, "rows": rows}),
            )?;
        }
        Cmd::Threshold => {
            // Seed rank: the most transverse modes below the top energy on any
            // slice, with the longitudinal diagonal shift 2.5 t (the full x
            // kinetic is positive semidefinite, its diagonal is not a bound).
            let emax = es[es.len() - 1];
            let mut m = 1;
            for i in 0..=domain.nx() as isize {
                let a = domain.transverse(i, 2.5);
                let ev = a
                    .self_adjoint_eigenvalues(faer::Side::Lower)
                    .map_err(|e| format!("{e:?}"))?;
                m = m.max(ev.iter().filter(|&&v| v < emax).count());
            }
            let mut rows = Vec::new();
            for k in [m + 2, m + 4, m + 6, m + 8] {
                rows.push(enriched_row(&domain, &reference, m, k)?);
            }
            write(
                &cli.out,
                "threshold.json",
                &json!({"seed": m, "emax": emax, "rows": rows}),
            )?;
        }
        Cmd::Closed { ks } => {
            let mut rows = Vec::new();
            for k in ks {
                let s = Instant::now();
                let model = LocalClosed::new(&domain, k)?;
                let setup = s.elapsed().as_secs_f64();
                let s = Instant::now();
                let p: Vec<f64> = es.par_iter().map(|&e| model.eval(e)).collect();
                let sec = s.elapsed().as_secs_f64();
                let row = error_row(
                    &reference,
                    &p,
                    json!({"k": k, "lead": model.lead, "center": model.center,
                    "setup": setup, "seconds": sec, "total": setup + sec}),
                )?;
                eprintln!("{row}");
                rows.push(row);
            }
            write(&cli.out, "local-closed.json", &json!(rows))?;
        }
        Cmd::Inertia { m, k } => {
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let model = WeightedModel::new(&domain, &basis)?;
            let (lo, hi) = (es[0], es[es.len() - 1]);
            let grid: Vec<f64> = (0..17).map(|i| lo + (hi - lo) * i as f64 / 16.0).collect();
            let rows: Vec<_> = grid.par_iter().map(|&e| model.test(e, 12)).collect();
            for r in &rows {
                eprintln!("{r:?}");
            }
            write(
                &cli.out,
                &format!("inertia-{m}-{k}-weighted.json"),
                &json!({"p": model.p, "floor": model.floor, "rows": rows}),
            )?;
        }
        Cmd::Panels { m, k } => {
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let model = WeightedModel::new(&domain, &basis)?;
            let (lo, hi) = (es[0], es[es.len() - 1]);
            let gamma = 0.5 * (model.floor - hi);
            let s = Instant::now();
            let cover = panel_cover(lo, hi, 40_000, |c, h| model.panel_test(c, h, gamma))?;
            let sec = s.elapsed().as_secs_f64();
            let covered: f64 = cover.panels.iter().map(|p| p.hi - p.lo).sum();
            let widths: Vec<f64> = cover.panels.iter().map(|p| p.hi - p.lo).collect();
            write(
                &cli.out,
                "energy-panels.json",
                &json!({"gamma": gamma, "tests": cover.tests, "factorizations": 2 * cover.tests,
                    "accepted": cover.panels.len(), "failed": cover.failed, "seconds": sec,
                    "coverage": covered / (hi - lo),
                    "min_panel": widths.iter().copied().fold(f64::INFINITY, f64::min),
                    "max_panel": widths.iter().copied().fold(0.0, f64::max),
                    "panels": cover.panels}),
            )?;
        }
        Cmd::Verify { m, k, cut } => {
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let hy = Hybrid::new(&domain, &basis, cut)?;
            let rows: Vec<_> = SAMPLE
                .par_iter()
                .map(|&j| -> Result<serde_json::Value, String> {
                    let e = es[j];
                    let (sigma, _) = hy.wing(e).map_err(|x| x.to_string())?;
                    let (gamma, _) = hy.gap(e, &sigma).ok_or("no gap")?;
                    let jm = hy.j_matrix(e, &sigma, gamma);
                    let s = Instant::now();
                    let v = verified_inertia(&jm).map_err(|x| x.to_string())?;
                    Ok(json!({"energy": e, "gamma": gamma, "p": hy.p, "verified": v.exact && v.negative_lower == hy.p,
                        "shift": v.shift, "residual_minus": v.residual_minus, "residual_plus": v.residual_plus,
                        "negative_lower": v.negative_lower, "positive_lower": v.positive_lower,
                        "min_pivot": v.minus.min_pivot.min(v.plus.min_pivot),
                        "growth": v.minus.growth.max(v.plus.growth), "seconds": s.elapsed().as_secs_f64()}))
                })
                .collect::<Result<_, _>>()?;
            write(&cli.out, "represented-inertia.json", &json!(rows))?;
        }
        Cmd::Wing { m, k, cut } => {
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let hy = Hybrid::new(&domain, &basis, cut)?;
            let mut rows = Vec::new();
            for &j in &SAMPLE {
                let e = es[j];
                let s = Instant::now();
                let (sd, fd) = wing_direct(&hy, e)?;
                let direct = s.elapsed().as_secs_f64();
                let s = Instant::now();
                let (sq, fr) = hy.wing(e)?;
                let qr = s.elapsed().as_secs_f64();
                let n = sd.nrows();
                let (mut ds, mut ns, mut df, mut nf) = (0.0, 0.0, 0.0, 0.0);
                for a in 0..n {
                    for b in 0..n {
                        let d = sd[(a, b)] - sq[(a, b)];
                        ds += d.re * d.re + d.im * d.im;
                        ns += sd[(a, b)].re.powi(2) + sd[(a, b)].im.powi(2);
                        let g: f64 = (0..fr.ncols()).map(|c| fr[(a, c)] * fr[(b, c)]).sum();
                        df += (g - fd[(a, b)]).powi(2);
                        nf += fd[(a, b)].powi(2);
                    }
                }
                rows.push(
                    json!({"energy": e, "direct_seconds": direct, "qr_seconds": qr,
                    "selfenergy_rel": (ds / ns).sqrt(), "flux_rel": (df / nf).sqrt(), "ports": n}),
                );
                eprintln!("{}", rows.last().unwrap());
            }
            write(&cli.out, "optical-wing.json", &json!(rows))?;
        }
        Cmd::Local { m } => {
            let nx = domain.nx() as isize;
            let (lo, hi) = (es[0], es[es.len() - 1]);
            let mut rows = Vec::new();
            for k in [m + 2, m + 4, m + 6, m + 8, m + 11] {
                let checks: Vec<_> = (0..=nx)
                    .into_par_iter()
                    .flat_map(|i| {
                        (0..9)
                            .map(|q| {
                                local_closed_check(
                                    &domain,
                                    i,
                                    m,
                                    k,
                                    lo,
                                    lo + (hi - lo) * q as f64 / 8.0,
                                )
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let checks: Vec<_> = checks.into_iter().flatten().collect();
                let rel = |f: &dyn Fn(
                    &spectral_instanton::coherent_certificate::ClosedSchurCheck,
                ) -> f64| {
                    checks
                        .iter()
                        .map(|c| f(c) / c.sigma_norm.max(1e-300))
                        .fold(0.0, f64::max)
                };
                let row = json!({"k": k, "max_local_rel_error": rel(&|c| c.error),
                    "max_local_rel_bound": rel(&|c| c.bound),
                    "max_residual_identity_error": rel(&|c| c.identity_defect),
                    "max_signed_bound_violation": rel(&|c| c.loewner_violation)});
                eprintln!("{row}");
                rows.push(row);
            }
            write(&cli.out, "local_certificate.json", &json!(rows))?;
        }
        Cmd::Hybrid {
            m,
            k,
            cut,
            target,
            all,
        } => {
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let hy = Hybrid::new(&domain, &basis, cut)?;
            eprintln!("hybrid p {} q {} ports {}", hy.p, hy.q, hy.bp.len());
            let idx: Vec<usize> = if all {
                (0..es.len()).collect()
            } else {
                SAMPLE.to_vec()
            };
            let s = Instant::now();
            let rows: Vec<_> = idx
                .par_iter()
                .map(|&j| {
                    hy.solve(es[j], target)
                        .map(|r| (j, r))
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<_, _>>()?;
            let wall = s.elapsed().as_secs_f64();
            let out: Vec<_> = rows
                .iter()
                .map(|(j, r)| {
                    let truth = reference.p[*j];
                    json!({"index": j, "row": r, "reference": truth,
                        "enclosed": r.enclosure.lower <= truth && truth <= r.enclosure.upper,
                        "relative_radius": (r.enclosure.upper - r.enclosure.center) / truth,
                        "corrected_error": (r.enclosure.center - truth).abs() / truth})
                })
                .collect();
            let enclosed = out
                .iter()
                .filter(|r| r["enclosed"].as_bool() == Some(true))
                .count();
            write(
                &cli.out,
                &format!("hybrid-{k}-{cut}{}.json", if all { "-all" } else { "" }),
                &json!({"p": hy.p, "q": hy.q, "ports": hy.bp.len(), "wall_seconds": wall,
                    "threads": rayon::current_num_threads(), "enclosed": enclosed, "n": out.len(), "rows": out}),
            )?;
        }
        Cmd::Saddle { ratio } => {
            use spectral_instanton::{
                action_tolerance, cosine_path, find_instanton, imaginary_mode, kinetic_integrals,
                CallCounter, ExternalMotion, Pes,
            };
            let lib = cli
                .potlibc
                .as_ref()
                .ok_or("saddle needs --potlibc for Hessian products")?;
            let mut pot = Potlibc::open(lib, "cci")?;
            let s = Instant::now();
            let mut q = [0.0, 2.485];
            let mut newton = 0;
            let mut last_step = f64::INFINITY;
            let (e_ts, h_ts) = loop {
                let jet = pot.skewed_jet(&q, 2)?;
                let g = jet.gradient.ok_or("gradient")?;
                let h = jet.hessian.ok_or("hessian")?;
                let det = h[0] * h[3] - h[1] * h[2];
                let dq = [
                    -(h[3] * g[0] - h[1] * g[1]) / det,
                    -(-h[2] * g[0] + h[0] * g[1]) / det,
                ];
                // Newton steps shrink quadratically until roundoff in the
                // analytic gradient; stop at the first step that does not.
                let step = rgsafemath_core::hypot_certified(dq[0], dq[1]);
                if step >= last_step || step == 0.0 || newton == 50 {
                    break (jet.energy[0], h);
                }
                q[0] += dq[0];
                q[1] += dq[1];
                last_step = step;
                newton += 1;
            };
            let masses = [H_MASS, H_MASS];
            let lam = 0.5 * (h_ts[0] + h_ts[3])
                - (0.25 * (h_ts[0] - h_ts[3]).powi(2) + h_ts[1] * h_ts[2]).sqrt();
            let omega_unweighted = (-lam).sqrt();
            let omega = omega_unweighted / H_MASS.sqrt();
            let beta_c = 2.0 * std::f64::consts::PI / omega;
            let kb = 3.166811563e-6;
            let t_c = 1.0 / (kb * beta_c);
            let saddle_seconds = s.elapsed().as_secs_f64();
            let (mode, _) = imaginary_mode(&h_ts, &masses)?;
            let hm: Vec<f64> = (0..2)
                .map(|r| h_ts[2 * r] * mode[0] + h_ts[2 * r + 1] * mode[1])
                .collect();
            let rayleigh = mode[0] * hm[0] + mode[1] * hm[1];
            // The period from the same Rayleigh quotient `find_instanton`
            // uses for its crossover, so `ratio = 2` is one exact halving.
            let mass_dot: f64 = mode.iter().zip(&masses).map(|(v, m)| v * m * v).sum();
            let beta_c_rayleigh = 2.0 * std::f64::consts::PI * (mass_dot / -rayleigh).sqrt();
            let beta = ratio * beta_c_rayleigh;
            let mut pes = CollinearCci { pot };
            let mut counter = CallCounter::default();
            let s = Instant::now();
            let inst = find_instanton(
                &q,
                e_ts,
                rayleigh,
                &mode,
                &masses,
                ExternalMotion::None,
                beta,
                &mut pes,
                &mut counter,
                action_tolerance(),
            )?;
            let orbit_seconds = s.elapsed().as_secs_f64();
            let nq = inst.k_count * 8;
            let tau: Vec<f64> = (0..nq).map(|i| i as f64 * beta / nq as f64).collect();
            let path = cosine_path(&inst.coeff, inst.k_count, 2, beta, &tau);
            let v = pes.evaluate(&path, nq, 2, 0).energy;
            let pot_sum: f64 = v.iter().map(|e| e - e_ts).sum();
            let (kinetic, _) = kinetic_integrals(&inst.coeff, inst.k_count, 2, beta, &masses);
            let action_rel = pot_sum * beta / nq as f64 + kinetic;
            write(
                &cli.out,
                "saddle.json",
                &json!({"saddle": q, "energy": e_ts, "newton": newton, "hessian": h_ts,
                    "omega_unweighted": omega_unweighted, "crossover_kelvin": t_c, "beta_c": beta_c, "beta_c_rayleigh": beta_c_rayleigh,
                    "ratio": ratio, "beta": beta, "k_count": inst.k_count, "index": inst.index,
                    "action_relative_to_saddle": action_rel, "action": action_rel + beta * e_ts,
                    "saddle_seconds": saddle_seconds, "orbit_seconds": orbit_seconds}),
            )?;
        }
        Cmd::ThermalRule {
            m,
            k,
            cut,
            panels,
            degree,
            target,
        } => {
            if degree % 2 != 0 {
                return Err("degree must be even".into());
            }
            let (lo, hi) = (es[0], es[es.len() - 1]);
            let (x, w) = clenshaw_curtis_rule(lo, hi, panels, degree)?;
            let (xh, wh) = clenshaw_curtis_rule(lo, hi, panels, degree / 2)?;
            let full = full_slab(&domain);
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let red = basis.reduced(&domain);
            let hy = Hybrid::new(&domain, &basis, cut)?;
            let s = Instant::now();
            let truth: Vec<f64> = x.par_iter().map(|&e| full.eval(e)).collect();
            let full_seconds = s.elapsed().as_secs_f64();
            let s = Instant::now();
            let p0: Vec<f64> = x.par_iter().map(|&e| red.eval(e)).collect();
            let fast_seconds = s.elapsed().as_secs_f64();
            let s = Instant::now();
            let cert: Vec<_> = x
                .par_iter()
                .map(|&e| hy.solve(e, target).map_err(|err| err.to_string()))
                .collect::<Result<_, _>>()?;
            let cert_seconds = s.elapsed().as_secs_f64();
            let lower: Vec<f64> = cert.iter().map(|r| r.enclosure.lower).collect();
            let upper: Vec<f64> = cert.iter().map(|r| r.enclosure.upper).collect();
            let enclosed = (0..x.len())
                .filter(|&i| lower[i] <= truth[i] && truth[i] <= upper[i])
                .count();
            let max_rel_radius = (0..x.len())
                .map(|i| (upper[i] - lower[i]) / (2.0 * truth[i]))
                .fold(0.0, f64::max);
            let model = thermal(&reference);
            let certified = rule_rates(&model, &TEMPERATURES, &x, &w, &p0, &lower, &upper)?;
            let exact = rule_rates(&model, &TEMPERATURES, &x, &w, &truth, &truth, &truth)?;
            let at: std::collections::HashMap<u64, f64> = x
                .iter()
                .zip(&truth)
                .map(|(e, v)| (e.to_bits(), *v))
                .collect();
            let truth_h: Vec<f64> = xh
                .iter()
                .map(|e| {
                    at.get(&e.to_bits())
                        .copied()
                        .ok_or("half-degree node not among the nodes")
                })
                .collect::<Result<_, _>>()?;
            let half = rule_rates(
                &model,
                &TEMPERATURES,
                &xh,
                &wh,
                &truth_h,
                &truth_h,
                &truth_h,
            )?;
            let simpson = rates(&reference, &reference.p)?;
            let rows: Vec<_> = (0..TEMPERATURES.len())
                .map(|t| {
                    let c = &certified[t];
                    let k_rule = exact[t].original;
                    json!({"rate": c, "full_grid_rule_rate": k_rule,
                        "full_grid_in_interval": c.lower <= k_rule && k_rule <= c.upper,
                        "half_degree_change": (half[t].original / k_rule - 1.0).abs(),
                        "simpson_481": simpson[t],
                        "simpson_vs_rule": (simpson[t] / k_rule - 1.0).abs(),
                        "original_true_error": (c.original - k_rule).abs() / k_rule})
                })
                .collect();
            write(
                &cli.out,
                "thermal-rule.json",
                &json!({"panels": panels, "degree": degree, "nodes": x.len(), "enclosed": enclosed,
                    "max_relative_radius": max_rel_radius, "full_seconds": full_seconds,
                    "fast_seconds": fast_seconds, "certificate_seconds": cert_seconds,
                    "threads": rayon::current_num_threads(), "rows": rows}),
            )?;
        }
        Cmd::Thermal { m, k, cut } => {
            let path = cli.out.join(format!("hybrid-{k}-{cut}-all.json"));
            let rec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
            let rows = rec["rows"].as_array().ok_or("hybrid record has no rows")?;
            let mut center = vec![0.0; es.len()];
            let mut radius = vec![0.0; es.len()];
            for r in rows {
                let j = r["index"].as_u64().ok_or("index")? as usize;
                let enc = &r["row"]["enclosure"];
                let c = enc["center"].as_f64().ok_or("center")?;
                center[j] = c;
                radius[j] = enc["upper"].as_f64().ok_or("upper")? - c;
            }
            let basis = ChannelBasis::build(&domain, m, k, es[0])?;
            let red = basis.reduced(&domain);
            let s = Instant::now();
            let p0: Vec<f64> = es.par_iter().map(|&e| red.eval(e)).collect();
            let fast = s.elapsed().as_secs_f64();
            let t = thermal_enclosure(&thermal(&reference), &TEMPERATURES, &p0, &center, &radius)?;
            let exact = rates(&reference, &reference.p)?;
            let rows: Vec<_> = t
                .iter()
                .zip(&exact)
                .map(|(r, x)| json!({"row": r, "reference": x, "reference_in_interval": r.lower <= *x && *x <= r.upper,
                    "true_relative_error": (r.original - x).abs() / x}))
                .collect();
            write(
                &cli.out,
                "thermal-enclosure.json",
                &json!({"original_seconds": fast, "rows": rows}),
            )?;
        }
    }
    Ok(())
}
