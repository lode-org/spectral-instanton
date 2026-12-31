//! A cold rate for surfaces where only the number of forces and Hessians counts.
//!
//! A Gaussian process of gpridge learns energies, gradients and whole Hessians
//! of an isolated molecule, and the orbit and its determinant are solved on
//! that process. The surface is asked in two stages:
//!
//! 1. Forces fix the orbit. On the way down from the crossover temperature the
//!    orbit is solved on the process, and a force is bought where the process
//!    knows the energy least, until it is sure of all of the orbit and its last
//!    predictions held.
//! 2. Hessians are measured at nested Chebyshev–Lobatto points of the length of
//!    the orbit, 5 at first, and learnt. Then forces are bought halfway between
//!    them. The process has not seen those, so they test its orbit too, and the
//!    next Hessians are measured at the same geometries.
//!
//! The orbit still moves a little after the first Hessians, and the process
//! carries them over with what it knows of the third derivatives. A wrong carry
//! is the same for all numbers of Hessians, so no comparison between them shows
//! it. `ln κ` is therefore formed again with the measured Hessians on the orbit
//! as they are, and the difference counts as error. When only this difference is
//! too large, the Hessians farthest from the orbit are measured again on it. The
//! same calculation counts the negative modes of the orbit with the measured
//! Hessians, and refuses unless there is one.
//!
//! The error estimate is the sum of three changes of `ln κ`: with the last
//! Hessians, with the forces after them, and without the carry. The first can
//! be small by chance where its parts cancel along the orbit. The parts are
//! therefore also added by size, and a fixed share of that sum is the least
//! that the first change counts. It is an estimate and not a bound.

use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::collections::btree_map::Entry;
use std::f64::consts::PI;
use std::path::Path as FilePath;

use libloading::Library;

use crate::carried::invariant_hessian;
use crate::cold::{cold_ln_kappa_with_orbit, ColdOptions, ColdRate, ColdSystem};
use crate::error::SiError;
use crate::gpridge_abi;
use crate::interpolated::{chebyshev_lobatto, ScatteredTable, Path};
use crate::linalg::eigh;
use crate::line::MolecularLine;
use crate::step_error::{measured_step_error, MeasuredAlong, Orbit};
use crate::pes::{whole_hessian, DirectionalProduct, Pes, PesDeriv, Phase};

/// Nested counts of Hessians along the orbit.
const HESSIANS: [usize; 5] = [5, 9, 17, 33, 65];

/// New Hessians count as an error of at least `1 / GAIN` of what they changed,
/// added by size along the orbit. Twice as many places take an error of fourth
/// order down by 16, and the first counts do not reach that.
const GAIN: f64 = 8.0;

/// Displacement along the unstable mode of the two forces beside the saddle, in
/// bohr.
const BESIDE: f64 = 0.25;

/// Ratio between the inverse temperatures at which the orbit is solved on the
/// way down from the crossover.
const COOLING: f64 = 1.2;

/// Standard deviation of the energy accepted along the orbit on the way down,
/// in hartree.
const LOOSE: f64 = 1e-4;

/// Largest standard deviation at the ends of an orbit that the search may walk
/// to, in hartree.
const LOST: f64 = 5e-3;

/// Part of the target that the energies along the orbit may use.
const ENERGY_SHARE: f64 = 1.0 / 3.0;

/// Largest error of the last predicted gradients at a settled orbit, in hartree
/// per bohr. An orbit that moves after its Hessians are measured costs more than
/// the forces that settle it.
const HELD: f64 = 1e-5;

/// How much less noise a rate may have with more Hessians than the first five.
const NOISE_FALLS: f64 = 1.8;

/// Largest noise among the components of a few gradients, by its standard
/// deviation.
const SPREAD: f64 = 4.0;

/// Points of the orbit where the standard deviation is read.
const LOOKED_AT: usize = 65;

/// Forces bought between two solves of the orbit.
const BOUGHT: usize = 3;

/// No force is bought within this part of the orbit's length from a known one.
const NEAR: f64 = 4e-3;

/// A Hessian is measured at a known force within this part of the orbit's
/// length. Farther off, the one force saved costs a whole Hessian later, when
/// the orbit asks for it again at its own place.
const ON_ORBIT: f64 = 4e-4;

/// Orbit solves before the route gives up.
const MAX_SOLVES: usize = 150;

/// With more Hessians the likelihood no longer moves the length scales enough
/// to pay for its maximization.
const FITTED_HESSIANS: usize = 10;

/// Times that Hessians are measured again on one level because the orbit has
/// left their places.
const MOVES: usize = 2;

/// A Hessian is measured again when its distance from the orbit is more than
/// this part of the largest one.
const BEHIND: f64 = 0.25;

/// Index of the saddle point among the points.
const SADDLE: usize = 0;

/// `GPR_SUCCESS`.
const SUCCESS: c_int = 0;

type LastError = unsafe extern "C" fn() -> *const c_char;
type Create = unsafe extern "C" fn(*const c_int, usize) -> *mut c_void;
type Destroy = unsafe extern "C" fn(*mut c_void);
type Observe = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    *const f64,
    usize,
    c_int,
    c_int,
    f64,
    f64,
    f64,
) -> c_int;
type Fit = unsafe extern "C" fn(*mut c_void, c_int, *mut f64) -> c_int;
type Predict = unsafe extern "C" fn(
    *mut c_void,
    *const f64,
    usize,
    c_int,
    c_int,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *mut f64,
    usize,
    *mut f64,
    usize,
) -> c_int;

/// `gpr_hgp_t` of a loaded gpridge.
struct Process {
    handle: *mut c_void,
    create: Create,
    destroy: Destroy,
    observe: Observe,
    fit: Fit,
    predict: Predict,
    last_error: LastError,
    atom_types: Vec<c_int>,
    _library: Library,
}

impl Drop for Process {
    fn drop(&mut self) {
        // SAFETY: the handle is the live one of `create`.
        unsafe { (self.destroy)(self.handle) }
    }
}

impl Process {
    fn open(path: &FilePath, atom_types: Vec<c_int>) -> Result<Self, SiError> {
        let named = |error: libloading::Error| {
            SiError::runtime(format!("gpridge C API {}: {error}", path.display()))
        };
        let library = gpridge_abi::open(path, gpridge_abi::Uses::Hessians)?;
        // SAFETY: the signatures are those of gpr/capi/gpridge_c.h in the
        // versions that `open` accepts.
        unsafe {
            let last_error = *library
                .get::<LastError>(b"gpr_last_error\0")
                .map_err(named)?;
            let create = *library.get::<Create>(b"gpr_hgp_create\0").map_err(named)?;
            let mut process = Self {
                handle: std::ptr::null_mut(),
                create,
                destroy: *library
                    .get::<Destroy>(b"gpr_hgp_destroy\0")
                    .map_err(named)?,
                observe: *library
                    .get::<Observe>(b"gpr_hgp_observe_checked\0")
                    .map_err(named)?,
                fit: *library
                    .get::<Fit>(b"gpr_hgp_fit_checked\0")
                    .map_err(named)?,
                predict: *library
                    .get::<Predict>(b"gpr_hgp_predict_checked\0")
                    .map_err(named)?,
                last_error,
                atom_types,
                _library: library,
            };
            process.clear()?;
            Ok(process)
        }
    }

    /// A process without observations.
    fn clear(&mut self) -> Result<(), SiError> {
        // SAFETY: `atom_types` outlives the call. The old handle is live or null.
        unsafe {
            (self.destroy)(self.handle);
            self.handle = (self.create)(self.atom_types.as_ptr(), self.atom_types.len());
        }
        if self.handle.is_null() {
            return Err(self.refusal("create"));
        }
        Ok(())
    }

    fn refusal(&self, call: &str) -> SiError {
        SiError::runtime(format!("gpr_hgp {call}: {}", message(self.last_error)))
    }

    fn observe(&mut self, point: &Point, noise: Noise) -> Result<(), SiError> {
        let d = point.x.len();
        let (hessian, len) = match &point.hessian {
            Some(hessian) => (hessian.as_ptr(), hessian.len()),
            None => (std::ptr::null(), 0),
        };
        // SAFETY: every pointer comes with the length of its live buffer.
        let status = unsafe {
            (self.observe)(
                self.handle,
                point.x.as_ptr(),
                d,
                &point.energy,
                1,
                point.gradient.as_ptr(),
                d,
                hessian,
                len,
                1,
                d as c_int,
                noise.energy,
                noise.gradient,
                noise.hessian,
            )
        };
        if status == SUCCESS {
            Ok(())
        } else {
            Err(self.refusal("observe"))
        }
    }

    fn fit(&mut self, optimize: bool) -> Result<(), SiError> {
        // SAFETY: the output is optional.
        let status =
            unsafe { (self.fit)(self.handle, c_int::from(optimize), std::ptr::null_mut()) };
        if status == SUCCESS {
            Ok(())
        } else {
            Err(self.refusal("fit"))
        }
    }

    fn predict(&self, xs: &[f64], d: usize, want: Want) -> Result<Prediction, SiError> {
        let n = xs.len() / d;
        let mut out = Prediction {
            energy: vec![0.0; n],
            gradient: vec![0.0; if want.gradient { n * d } else { 0 }],
            hessian: vec![0.0; if want.hessian { n * d * d } else { 0 }],
            deviation: vec![0.0; if want.deviation { n } else { 0 }],
        };
        let at = |values: &mut Vec<f64>| {
            if values.is_empty() {
                (std::ptr::null_mut(), 0)
            } else {
                (values.as_mut_ptr(), values.len())
            }
        };
        let (gradient, hessian, deviation) = (
            at(&mut out.gradient),
            at(&mut out.hessian),
            at(&mut out.deviation),
        );
        // SAFETY: every pointer comes with the length of its live buffer.
        let status = unsafe {
            (self.predict)(
                self.handle,
                xs.as_ptr(),
                xs.len(),
                n as c_int,
                d as c_int,
                out.energy.as_mut_ptr(),
                n,
                gradient.0,
                gradient.1,
                hessian.0,
                hessian.1,
                deviation.0,
                deviation.1,
            )
        };
        if status == SUCCESS {
            Ok(out)
        } else {
            Err(self.refusal("predict"))
        }
    }
}

fn message(last_error: LastError) -> String {
    // SAFETY: gpridge returns null or a string that lives until its next call.
    unsafe {
        let text = last_error();
        if text.is_null() {
            "no message".to_string()
        } else {
            CStr::from_ptr(text).to_string_lossy().into_owned()
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Want {
    gradient: bool,
    hessian: bool,
    deviation: bool,
}

struct Prediction {
    energy: Vec<f64>,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
    deviation: Vec<f64>,
}

/// Standard deviations of what the surface answers, in atomic units.
#[derive(Clone, Copy, Debug, Default)]
pub struct Noise {
    pub energy: f64,
    /// Of each component of a gradient.
    pub gradient: f64,
    /// Of each component of a Hessian-vector product along a unit vector.
    pub hessian: f64,
}

/// What the surface answered at one geometry.
#[derive(Clone)]
pub(crate) struct Point {
    pub x: Vec<f64>,
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub hessian: Option<Vec<f64>>,
}

/// The process as the surface of the cold solver.
struct Learnt {
    process: Process,
    points: Vec<Point>,
    noise: Noise,
    roots: Vec<f64>,
    phase: Phase,
    /// The last orbit that the solver asked about.
    nodes: Vec<f64>,
    /// Hessians of the current fit.
    hessians: HashMap<Vec<u64>, Vec<f64>>,
    /// The orbit, and what turns the Hessians of the process on it into the
    /// measured ones without their carry.
    uncarried: Option<(Path, ScatteredTable)>,
    /// True forces, and true Hessian-vector products behind the Hessians.
    forces: u64,
    products: u64,
    /// True Hessians, with those that were measured again elsewhere.
    measured: usize,
}

/// Direction of the line that the atoms of a linear molecule lie on.
///
/// Noise in the forces has components that this symmetry forbids. They would
/// bend the orbit of a linear molecule a little, and the rotation about a line
/// that is almost straight is singular.
fn axis(x: &[f64]) -> Option<[f64; 3]> {
    // One atom, or several at one place, have no direction.
    if x.chunks_exact(3).all(|atom| atom == &x[..3]) {
        return None;
    }
    let line = MolecularLine::through(x).ok()?;
    line.is_linear().then_some(line.axis)
}

/// The gradient that a collinear geometry can have.
fn along_axis(gradient: &mut [f64], axis: [f64; 3]) {
    for atom in gradient.chunks_exact_mut(3) {
        let along: f64 = atom.iter().zip(axis).map(|(g, u)| g * u).sum();
        for (g, u) in atom.iter_mut().zip(axis) {
            *g = along * u;
        }
    }
}

/// The Hessian that a collinear geometry can have: between two atoms one
/// curvature along the line and one across it.
fn about_axis(hessian: &mut [f64], axis: [f64; 3]) {
    let d = (hessian.len() as f64).sqrt().round() as usize;
    for i in (0..d).step_by(3) {
        for j in (0..d).step_by(3) {
            let (mut along, mut trace) = (0.0, 0.0);
            for a in 0..3 {
                trace += hessian[(i + a) * d + j + a];
                for b in 0..3 {
                    along += axis[a] * hessian[(i + a) * d + j + b] * axis[b];
                }
            }
            let across = 0.5 * (trace - along);
            for a in 0..3 {
                for b in 0..3 {
                    let same = if a == b { across } else { 0.0 };
                    hessian[(i + a) * d + j + b] = same + (along - across) * axis[a] * axis[b];
                }
            }
        }
    }
}

/// The gradient of a surface with noise, without what a collinear `x` forbids.
pub(crate) fn allowed(x: &[f64], mut gradient: Vec<f64>) -> Vec<f64> {
    if let Some(axis) = axis(x) {
        along_axis(&mut gradient, axis);
    }
    gradient
}

/// The Hessian at `x`, without what a collinear `x` forbids.
pub(crate) fn hessian_of<P: Pes>(
    surface: &mut P,
    x: &[f64],
    gradient: &[f64],
    products: &mut u64,
) -> Result<Vec<f64>, SiError> {
    let mut hessian = match whole_hessian(surface, x)? {
        Some(hessian) => hessian,
        None => invariant_hessian(surface, x, gradient, products)?,
    };
    if let Some(axis) = axis(x) {
        about_axis(&mut hessian, axis);
    }
    Ok(hessian)
}

impl Learnt {
    fn d(&self) -> usize {
        self.roots.len()
    }

    fn distance(&self, a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .zip(&self.roots)
            .map(|((a, b), root)| ((a - b) * root).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    fn nearest(&self, x: &[f64]) -> Option<(usize, f64)> {
        self.points
            .iter()
            .map(|point| self.distance(&point.x, x))
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    fn deviations(&self, xs: &[f64]) -> Result<Vec<f64>, SiError> {
        let want = Want {
            deviation: true,
            ..Want::default()
        };
        Ok(self.process.predict(xs, self.d(), want)?.deviation)
    }

    /// Learns the true force at `x`. Returns the largest error of the gradient
    /// that the process had predicted, or `None` before its first fit.
    fn buy_force<P: Pes>(
        &mut self,
        surface: &mut P,
        x: &[f64],
        fitted: bool,
    ) -> Result<Option<f64>, SiError> {
        let miss = if fitted {
            let want = Want {
                gradient: true,
                ..Want::default()
            };
            Some(self.process.predict(x, self.d(), want)?.gradient)
        } else {
            None
        };
        let (energy, gradient) = force(surface, x)?;
        let gradient = allowed(x, gradient);
        self.forces += 1;
        let miss = miss.map(|ours| {
            ours.iter()
                .zip(&gradient)
                .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        });
        let point = Point {
            x: x.to_vec(),
            energy,
            gradient,
            hessian: None,
        };
        self.process.observe(&point, self.noise)?;
        self.points.push(point);
        Ok(miss)
    }

    /// Measures the Hessian at `x`, or at a known force within `near` of it.
    /// Returns the index of the point.
    fn buy_hessian<P: Pes>(
        &mut self,
        surface: &mut P,
        x: &[f64],
        near: f64,
    ) -> Result<usize, SiError> {
        let at = match self.nearest(x) {
            Some((at, distance)) if distance <= near => at,
            _ => {
                let (energy, gradient) = force(surface, x)?;
                let gradient = allowed(x, gradient);
                self.forces += 1;
                self.points.push(Point {
                    x: x.to_vec(),
                    energy,
                    gradient,
                    hessian: None,
                });
                self.points.len() - 1
            }
        };
        if self.points[at].hessian.is_none() {
            surface.set_phase(Phase::Hill);
            let point = &self.points[at];
            let hessian = hessian_of(surface, &point.x, &point.gradient, &mut self.products)?;
            self.measured += 1;
            self.points[at].hessian = Some(hessian);
        }
        Ok(at)
    }

    /// What the measured Hessians of `sites` differ by from those of the process
    /// at the nearest places of the orbit. A process of noisy Hessians says
    /// itself what it learnt at the sites, because the noise that it smooths
    /// over would count as a change along the way.
    fn carries(
        &self,
        path: &Path,
        sites: &BTreeMap<usize, usize>,
    ) -> Result<ScatteredTable, SiError> {
        let mut known = Vec::with_capacity(sites.len());
        for &at in sites.values() {
            let point = &self.points[at];
            let (Some(place), Some(measured)) = (path.nearest(&point.x), &point.hessian) else {
                return Err(SiError::runtime("surrogate: a Hessian without a place"));
            };
            let want = Want {
                hessian: true,
                ..Want::default()
            };
            let learnt = |x: &[f64]| self.process.predict(x, self.d(), want).map(|at| at.hessian);
            let ours = learnt(&path.position(place))?;
            let smooth = if self.noise.hessian > 0.0 {
                Some(learnt(&point.x)?)
            } else {
                None
            };
            let measured = smooth.as_ref().unwrap_or(measured);
            let carry = measured.iter().zip(&ours).map(|(a, b)| a - b).collect();
            known.push((place, carry));
        }
        ScatteredTable::new(known)
    }

    /// `ln κ` with the measured Hessians on the orbit as they are. The solver
    /// counts the negative modes with them too.
    fn without_carry(
        &mut self,
        system: &ColdSystem<'_>,
        beta: f64,
        path: &Path,
        sites: &BTreeMap<usize, usize>,
    ) -> Result<f64, SiError> {
        let carries = self.carries(path, sites)?;
        self.hessians.clear();
        self.uncarried = Some((path.clone(), carries));
        let rate =
            cold_ln_kappa_with_orbit(self, system, beta, ColdOptions::default(), |_, _, _| Ok(()));
        self.uncarried = None;
        self.hessians.clear();
        rate.map(|rate| rate.log_kappa)
    }

    /// The sites whose Hessians are farthest from the orbit.
    fn left_behind(&self, path: &Path, sites: &BTreeMap<usize, usize>) -> Vec<usize> {
        let gaps: Vec<(usize, f64)> = sites
            .iter()
            .map(|(&key, &at)| {
                let x = &self.points[at].x;
                let gap = path
                    .nearest(x)
                    .map_or(0.0, |place| self.distance(x, &path.position(place)));
                (key, gap)
            })
            .collect();
        let most = gaps.iter().fold(0.0_f64, |most, (_, gap)| most.max(*gap));
        gaps.into_iter()
            .filter(|(_, gap)| *gap > BEHIND * most)
            .map(|(key, _)| key)
            .collect()
    }

    /// Measures the Hessian of the point `at` again at `x`. The point keeps its
    /// force: two Hessians this close would make the process singular.
    fn move_hessian<P: Pes>(
        &mut self,
        surface: &mut P,
        at: usize,
        x: &[f64],
    ) -> Result<usize, SiError> {
        if at != SADDLE {
            self.points[at].hessian = None;
        }
        self.buy_hessian(surface, x, 0.0)
    }

    fn measured_along<'a>(
        &'a self,
        orbit: &'a Orbit,
        path: &'a Path,
        sites: &BTreeMap<usize, usize>,
    ) -> Result<MeasuredAlong<'a>, SiError> {
        let want = Want {
            hessian: true,
            ..Want::default()
        };
        let places = MeasuredAlong::places(orbit).concat();
        let hessians = self.process.predict(&places, self.d(), want)?.hessian;
        Ok(MeasuredAlong {
            orbit,
            path,
            sites: sites
                .values()
                .map(|&at| self.points[at].x.as_slice())
                .collect(),
            saddle: &self.points[SADDLE].x,
            saddle_hessian: self.points[SADDLE].hessian.as_deref().unwrap_or_default(),
            hessians: hessians
                .chunks_exact(self.d() * self.d())
                .map(<[f64]>::to_vec)
                .collect(),
        })
    }

    /// Measured minus predicted Hessian at `at`, which the process has not
    /// learnt yet.
    fn miss(&self, at: usize) -> Result<Vec<f64>, SiError> {
        let want = Want {
            hessian: true,
            ..Want::default()
        };
        let point = &self.points[at];
        let ours = self.process.predict(&point.x, self.d(), want)?.hessian;
        let measured = point.hessian.as_deref().unwrap_or(&ours);
        Ok(measured.iter().zip(&ours).map(|(a, b)| a - b).collect())
    }

    fn hessians(&self) -> usize {
        self.points
            .iter()
            .filter(|point| point.hessian.is_some())
            .count()
    }

    fn fit(&mut self, optimize: bool) -> Result<(), SiError> {
        self.hessians.clear();
        self.process.fit(optimize)
    }

    /// Learns all points again. A point cannot gain a Hessian otherwise.
    ///
    /// The new process has lost its length scales. It finds them with the first
    /// [`FITTED_HESSIANS`] and keeps them for the others.
    fn learn_again(&mut self) -> Result<(), SiError> {
        self.process.clear()?;
        let mut hessians = 0;
        let (first, later): (Vec<&Point>, Vec<&Point>) = self.points.iter().partition(|point| {
            hessians += usize::from(point.hessian.is_some());
            point.hessian.is_none() || hessians <= FITTED_HESSIANS
        });
        for point in first {
            self.process.observe(point, self.noise)?;
        }
        self.process.fit(true)?;
        for point in &later {
            self.process.observe(point, self.noise)?;
        }
        if !later.is_empty() {
            self.process.fit(false)?;
        }
        self.hessians.clear();
        Ok(())
    }
}

impl Pes for Learnt {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|_| PesDeriv {
                energy: vec![f64::NAN; n_geom],
                gradient: (deriv > 0).then(|| vec![f64::NAN; n_geom * n_dof]),
                hessian: None,
            })
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if self.phase == Phase::Orbit && deriv > 0 && n_geom > 1 {
            self.nodes = xs.to_vec();
            let ends = [&xs[..n_dof], &xs[xs.len() - n_dof..]];
            for (end, deviation) in ends.iter().zip(self.deviations(&ends.concat())?) {
                if deviation > LOST {
                    return Err(SiError::OutsidePredictionSupport(end.to_vec()));
                }
            }
        }
        let want = Want {
            gradient: deriv > 0,
            ..Want::default()
        };
        let got = self.process.predict(xs, n_dof, want)?;
        Ok(PesDeriv {
            energy: got.energy,
            gradient: (deriv > 0).then_some(got.gradient),
            hessian: None,
        })
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let key: Vec<u64> = x.iter().map(|value| value.to_bits()).collect();
        if !self.hessians.contains_key(&key) {
            let known = self
                .points
                .iter()
                .find(|point| point.x == x)
                .and_then(|point| point.hessian.clone());
            let hessian = match known {
                // A measured Hessian needs no carry.
                Some(hessian) => hessian,
                None => {
                    let want = Want {
                        hessian: true,
                        ..Want::default()
                    };
                    let mut hessian = self.process.predict(x, x.len(), want)?.hessian;
                    if let Some((path, carries)) = &self.uncarried {
                        let carry = carries.at(path.nearest(x).unwrap_or(0.0));
                        hessian.iter_mut().zip(&carry).for_each(|(a, b)| *a += b);
                    }
                    hessian
                }
            };
            self.hessians.insert(key.clone(), hessian);
        }
        Ok(self.hessians[&key]
            .chunks_exact(v.len())
            .map(|row| rgsafemath_core::dot2(row, v))
            .collect())
    }

    fn directional(&mut self, _: &[f64], _: &[f64]) -> Result<DirectionalProduct, SiError> {
        Err(SiError::NoDirectional)
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }

    fn curvature_without_surface_calls(&self) -> bool {
        true
    }

    fn values_without_surface_calls(&self) -> bool {
        true
    }

    fn set_phase(&mut self, phase: Phase) {
        self.phase = phase;
    }

    fn spatial_dimension(&self) -> Option<usize> {
        Some(3)
    }
}

/// Options of [`surrogate_ln_kappa`].
#[derive(Clone, Copy, Debug)]
pub struct SurrogateOptions<'a> {
    /// The gpridge C library, with C ABI 2.0 or 1.30.
    pub library: &'a FilePath,
    /// One label for each atom. Atoms of one element have the same.
    pub atom_types: &'a [i32],
    /// Largest accepted error of `ln κ`: the estimate of [`SurrogateStep`] plus
    /// the bar of the solver.
    pub target: f64,
    /// Random errors of the surface. The process smooths over them.
    pub noise: Noise,
}

/// One value of `ln κ` with its error estimate and the cost up to it.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct SurrogateStep {
    pub ln_kappa: f64,
    /// `|Δ ln κ|` with the last Hessians, or a share of its parts by size when
    /// that is larger. Infinite for the first.
    pub hessian_change: f64,
    /// `|Δ ln κ|` with the forces after them.
    pub force_change: f64,
    /// `|Δ ln κ|` without the carry of the Hessians to the final orbit. `None`
    /// when the other two were above the target already.
    pub carry_change: Option<f64>,
    /// Error from products that are differences of forces. Not in
    /// [`SurrogateStep::error`]. `None` when it was not asked for.
    pub product_error: Option<f64>,
    /// Points of the orbit with a true Hessian.
    pub nodes: usize,
    /// True energies with gradients so far.
    pub forces: u64,
    /// True Hessians so far, with that of the saddle.
    pub hessians: usize,
}

impl SurrogateStep {
    /// The error estimate.
    pub fn error(&self) -> f64 {
        self.hessian_change + self.force_change + self.carry_change.unwrap_or(0.0)
    }
}

/// The rate of [`surrogate_ln_kappa`].
#[derive(Clone, Debug)]
pub struct SurrogateRate {
    /// `forces` and the products count the true surface. `det_bar` and `bar`
    /// contain the error estimate of the last step.
    pub rate: ColdRate,
    /// Every value on the way, the accepted one last.
    pub steps: Vec<SurrogateStep>,
}

/// `ln κ` of an isolated molecule from a Gaussian process that learns true
/// forces and Hessians on the orbit.
///
/// The rate is refused with [`SiError::Coarse`] when the estimate is above the
/// target with 65 Hessians.
pub fn surrogate_ln_kappa<P: Pes>(
    surface: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: SurrogateOptions<'_>,
) -> Result<SurrogateRate, SiError> {
    surrogate_with_orbit(
        surface,
        system,
        beta,
        options,
        None,
        |_, _, _| Ok(()),
        |_, _| Ok(None),
    )
}

/// [`surrogate_ln_kappa`] that hands out the orbit before each determinant.
/// `products` returns the error of `ln κ` from the products behind the Hessians.
/// It counts against the target and is not in the bar of the rate. `saddle` is
/// what is known of the saddle already. The rate doesn't count its calls.
pub(crate) fn surrogate_with_orbit<P: Pes>(
    surface: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    options: SurrogateOptions<'_>,
    saddle: Option<&Point>,
    mut observe: impl FnMut(&[f64], usize, crate::chirp::ChirpMap) -> Result<(), SiError>,
    mut products: impl FnMut(&MeasuredAlong<'_>, f64) -> Result<Option<f64>, SiError>,
) -> Result<SurrogateRate, SiError> {
    let d = system.x_ts.len();
    let target = options.target;
    let noise = options.noise;
    if [noise.energy, noise.gradient, noise.hessian]
        .iter()
        .any(|value| !(value.is_finite() && *value >= 0.0))
    {
        return Err(SiError::value(
            "surrogate: the noise must be finite and not negative",
        ));
    }
    if !(target.is_finite() && target > 0.0 && beta.is_finite() && beta > 0.0) {
        return Err(SiError::value(
            "surrogate: target and beta must be positive and finite",
        ));
    }
    if d != 3 * options.atom_types.len() || !system.molecule {
        return Err(SiError::value(
            "surrogate: it needs a free molecule and one type for each atom",
        ));
    }
    let mut learnt = Learnt {
        process: Process::open(options.library, options.atom_types.to_vec())?,
        points: Vec::new(),
        noise: options.noise,
        roots: system.masses.iter().map(|mass| mass.sqrt()).collect(),
        phase: Phase::Saddle,
        nodes: Vec::new(),
        hessians: HashMap::new(),
        uncarried: None,
        forces: 0,
        products: 0,
        measured: 0,
    };
    if let Some(saddle) = saddle.filter(|saddle| saddle.x == system.x_ts) {
        learnt.points.push(saddle.clone());
        learnt.measured += 1;
    } else {
        learnt.buy_hessian(surface, system.x_ts, 0.0)?;
    }
    let saddle_products = learnt.products;
    // The rate counts energies from this one.
    learnt.points[0].energy = system.e_ts;
    let saddle_hessian = learnt.points[0].hessian.clone().unwrap_or_default();
    let (crossover, mode) = unstable_mode(&saddle_hessian, &learnt.roots)?;
    if beta <= crossover {
        return Err(SiError::value(
            "surrogate: the temperature is not below the crossover of the saddle",
        ));
    }
    learnt.learn_again()?;
    for side in [-BESIDE, BESIDE] {
        let x: Vec<f64> = (system.x_ts.iter().zip(&mode))
            .map(|(x, m)| x + side * m)
            .collect();
        learnt.buy_force(surface, &x, false)?;
    }
    learnt.fit(true)?;
    let mut solves = 0;
    let mut warm = COOLING * crossover;
    while warm * COOLING.sqrt() < beta {
        settle_orbit(
            &mut learnt,
            surface,
            system,
            warm,
            LOOSE,
            f64::INFINITY,
            &mut solves,
        )?;
        warm *= COOLING;
    }
    let sigma = ENERGY_SHARE * target / beta;
    let held = HELD.max(SPREAD * options.noise.gradient);
    let mut path = settle_orbit(&mut learnt, surface, system, beta, sigma, held, &mut solves)?;
    let mut sites: BTreeMap<usize, usize> = BTreeMap::new();
    let mut steps: Vec<SurrogateStep> = Vec::new();
    let mut before: Option<f64> = None;
    let mut refusal = SiError::coarse("surrogate: no rate");
    let mut round = 0;
    let mut number_change = 0.0;
    let mut level = 0;
    let mut misses: HashMap<usize, Vec<f64>> = HashMap::new();
    while level < HESSIANS.len() {
        let nodes = HESSIANS[level];
        let places = chebyshev_lobatto(HESSIANS[HESSIANS.len() - 1]);
        if round == 0 {
            misses.clear();
            let near = ON_ORBIT * path.length();
            let stride = (places.len() - 1) / (nodes - 1);
            for key in (0..places.len()).step_by(stride) {
                if let Entry::Vacant(site) = sites.entry(key) {
                    let at = learnt.buy_hessian(surface, &path.position(places[key]), near)?;
                    site.insert(at);
                    if before.is_some() {
                        misses.insert(at, learnt.miss(at)?);
                    }
                }
            }
        } else {
            for key in learnt.left_behind(&path, &sites) {
                let at = learnt.move_hessian(surface, sites[&key], &path.position(places[key]))?;
                sites.insert(key, at);
            }
        }
        learnt.learn_again()?;
        let with_hessians = match rate_of(&mut learnt, system, beta, &mut observe) {
            Ok((rate, found, _)) => {
                path = found;
                Some(rate.log_kappa)
            }
            Err(Failed::Refused(error)) => {
                refusal = error;
                None
            }
            Err(Failed::Broken(error)) => return Err(error),
        };
        if with_hessians.is_none() && level == HESSIANS.len() - 1 {
            break;
        }
        let near = NEAR * path.length();
        for place in chebyshev_lobatto(2 * nodes - 1)
            .into_iter()
            .skip(1)
            .step_by(2)
        {
            let x = path.position(place);
            if learnt.nearest(&x).is_none_or(|(_, gap)| gap > near) {
                learnt.buy_force(surface, &x, true)?;
            }
        }
        learnt.fit(learnt.hessians() <= FITTED_HESSIANS)?;
        let (mut rate, orbit) = match rate_of(&mut learnt, system, beta, &mut observe) {
            Ok((rate, found, orbit)) => {
                path = found;
                (rate, orbit)
            }
            Err(Failed::Refused(error)) => {
                refusal = error;
                // The process carried a rate with fewer Hessians. More of them
                // only bring it closer to its rounding.
                if steps.last().is_some_and(|last| last.error().is_finite()) {
                    break;
                }
                before = None;
                (round, level, number_change) = (0, level + 1, 0.0);
                continue;
            }
            Err(Failed::Broken(error)) => return Err(error),
        };
        let change = |from: Option<f64>, to: Option<f64>| {
            from.zip(to)
                .map_or(f64::INFINITY, |(from, to)| (to - from).abs())
        };
        if round == 0 && before.is_some() {
            let along = learnt.measured_along(&orbit, &path, &sites)?;
            let by_size = measured_step_error(system, beta, &along, true, |x| {
                let miss = misses.iter().find(|(&at, _)| learnt.points[at].x == x);
                Ok(miss.map_or_else(|| vec![0.0; d * d], |(_, miss)| miss.clone()))
            })?;
            number_change = by_size / GAIN;
        }
        let mut step = SurrogateStep {
            ln_kappa: rate.log_kappa,
            // Hessians that only moved say nothing about their number, so the
            // change that came with the number stays.
            hessian_change: change(before, with_hessians).max(number_change),
            force_change: change(with_hessians, Some(rate.log_kappa)),
            carry_change: None,
            product_error: None,
            nodes,
            forces: learnt.forces,
            hessians: learnt.measured,
        };
        let carried = rate.bar + step.error() <= target;
        if carried {
            let uncarried = learnt.without_carry(system, beta, &path, &sites);
            step.carry_change = Some(change(
                uncarried.as_ref().ok().copied(),
                Some(rate.log_kappa),
            ));
            if let Err(error) = uncarried {
                refusal = error;
            }
        }
        let error = step.error();
        let settled = rate.bar + error <= target;
        // Asked with the first value too: products that are too wrong for the
        // target cost no more Hessians then.
        if settled || steps.is_empty() {
            let room = if settled {
                target - rate.bar - error
            } else {
                target
            };
            let along = learnt.measured_along(&orbit, &path, &sites)?;
            step.product_error = products(&along, room)?;
        }
        eprintln!(
            "surrogate: {} forces, {} Hessians, ln kappa {:.8}, error {error:.1e} \
             (Hessians {:.1e}, forces {:.1e}, carry {})",
            step.forces,
            step.hessians,
            step.ln_kappa,
            step.hessian_change,
            step.force_change,
            step.carry_change
                .map_or("not asked".to_string(), |change| format!("{change:.1e}"))
        );
        steps.push(step);
        let product_error = step.product_error.unwrap_or(0.0);
        // More Hessians lower the part from noise, by `√(17 / 5)` at most.
        let hope = if settled { 1.0 } else { NOISE_FALLS };
        if product_error > hope * target {
            let help = if options.noise.gradient > 0.0 {
                "less noise in the forces or a larger target may help"
            } else {
                "another hvp_step_bohr may err less, and noisy forces need gradient_noise in \
                 [surrogate]"
            };
            return Err(SiError::coarse(format!(
                "surrogate: the differenced products change ln kappa by about {product_error:.1e}, \
                 and the target is {target:.1e}; {help}"
            )));
        }
        if settled && rate.bar + error + product_error <= target {
            rate.forces = learnt.forces;
            rate.saddle_hvps = saddle_products;
            rate.orbit_hvps = 0;
            rate.det_hvps = learnt.products - saddle_products;
            rate.hvps = learnt.products;
            rate.index_products = 0;
            rate.det_bar += error;
            rate.bar += error;
            return Ok(SurrogateRate { rate, steps });
        }
        if error.is_finite() {
            refusal = SiError::coarse(format!(
                "surrogate: the error estimate of ln kappa is {:.1e} with {nodes} Hessians on the \
                 orbit, and the target is {target:.1e}",
                error + product_error
            ));
        }
        before = Some(rate.log_kappa);
        // Only the carry stands in the way: a few Hessians on the orbit as it is
        // now cost less than the next level.
        let rest = rate.bar + error + product_error - step.carry_change.unwrap_or(0.0);
        if carried && (!settled || rest <= target) && round < MOVES {
            round += 1;
            number_change = step.hessian_change;
        } else {
            (round, level, number_change) = (0, level + 1, 0.0);
        }
    }
    Err(refused(refusal, steps.last(), target))
}

/// The refusal after the last level. A solver that fails on the process says
/// nothing about the surface, so the estimate reached before it comes first.
fn refused(error: SiError, last: Option<&SurrogateStep>, target: f64) -> SiError {
    let Some(last) = last.filter(|last| last.error().is_finite()) else {
        return match error {
            SiError::Coarse(_) => error,
            _ => SiError::coarse(format!(
                "surrogate: the learned surface gave no error estimate of ln kappa; its last \
                 solve ended with: {error}"
            )),
        };
    };
    if matches!(error, SiError::Coarse(_)) {
        return error;
    }
    SiError::coarse(format!(
        "surrogate: the error estimate of ln kappa is {:.1e} with {} Hessians on the orbit, and \
         the target is {target:.1e}; more of them did not help, the solver ended with: {error}",
        last.error() + last.product_error.unwrap_or(0.0),
        last.nodes
    ))
}

/// Why a solve on the process gave no rate.
enum Failed {
    /// The process may know better with more data.
    Refused(SiError),
    Broken(SiError),
}

impl From<SiError> for Failed {
    fn from(error: SiError) -> Self {
        match error {
            SiError::Value(_) => Self::Broken(error),
            _ => Self::Refused(error),
        }
    }
}

/// The rate of the process, and its orbit as a path and as a series.
fn rate_of(
    learnt: &mut Learnt,
    system: &ColdSystem<'_>,
    beta: f64,
    observe: &mut impl FnMut(&[f64], usize, crate::chirp::ChirpMap) -> Result<(), SiError>,
) -> Result<(ColdRate, Path, Orbit), Failed> {
    let roots = learnt.roots.clone();
    let mut path = None;
    let rate = cold_ln_kappa_with_orbit(
        learnt,
        system,
        beta,
        ColdOptions::default(),
        |coeff, k_count, map| {
            path = Some((
                Path::of_orbit(&roots, coeff, k_count, map)?,
                Orbit::new(coeff, k_count, map),
            ));
            observe(coeff, k_count, map)
        },
    )?;
    let (path, orbit) =
        path.ok_or_else(|| SiError::runtime("surrogate: the solver found no orbit"))?;
    Ok((rate, path, orbit))
}

/// Solves the orbit on the process and buys forces until the process is sure of
/// the energy along it to `sigma` and its last gradients were right to `held`.
fn settle_orbit<P: Pes>(
    learnt: &mut Learnt,
    surface: &mut P,
    system: &ColdSystem<'_>,
    beta: f64,
    sigma: f64,
    held: f64,
    solves: &mut usize,
) -> Result<Path, SiError> {
    let d = learnt.d();
    let roots = learnt.roots.clone();
    let mut last = f64::INFINITY;
    loop {
        if *solves == MAX_SOLVES {
            return Err(SiError::coarse(format!(
                "surrogate: no settled orbit after {MAX_SOLVES} solves"
            )));
        }
        *solves += 1;
        learnt.nodes.clear();
        let mut found = None;
        let outcome = cold_ln_kappa_with_orbit(
            learnt,
            system,
            beta,
            ColdOptions::default(),
            |coeff, k_count, map| {
                found = Some(Path::of_orbit(&roots, coeff, k_count, map)?);
                Err(SiError::runtime("surrogate: the orbit is found"))
            },
        );
        let (points, length) = match &found {
            Some(path) => {
                let step = 2.0 / (LOOKED_AT - 1) as f64;
                let points: Vec<f64> = (0..LOOKED_AT)
                    .flat_map(|i| path.position(i as f64 * step - 1.0))
                    .collect();
                (points, path.length())
            }
            None => {
                let nodes = std::mem::take(&mut learnt.nodes);
                if nodes.is_empty() {
                    return Err(no_orbit(outcome.err()));
                }
                let length = nodes
                    .chunks_exact(d)
                    .zip(nodes.chunks_exact(d).skip(1))
                    .map(|(a, b)| learnt.distance(a, b))
                    .sum();
                (nodes, length)
            }
        };
        let mut bought = 0;
        let mut miss = 0.0_f64;
        while bought < BOUGHT {
            let mut deviation = learnt.deviations(&points)?;
            for (x, value) in points.chunks_exact(d).zip(&mut deviation) {
                if learnt
                    .nearest(x)
                    .is_some_and(|(_, gap)| gap < NEAR * length)
                {
                    *value = 0.0;
                }
            }
            let Some(at) = (0..deviation.len())
                .max_by(|&a, &b| deviation[a].total_cmp(&deviation[b]))
                .filter(|&at| deviation[at] > 0.0)
            else {
                break;
            };
            let sure = found.is_some() && deviation[at] < sigma;
            if sure && (bought > 0 || last <= held) {
                break;
            }
            let x = points[at * d..(at + 1) * d].to_vec();
            miss = miss.max(learnt.buy_force(surface, &x, true)?.unwrap_or(0.0));
            learnt.fit(false)?;
            bought += 1;
        }
        if bought > 0 {
            last = miss;
            learnt.fit(true)?;
        } else {
            return found.ok_or_else(|| no_orbit(outcome.err()));
        }
    }
}

/// The refusal when more forces near the orbit cannot help its search.
fn no_orbit(error: Option<SiError>) -> SiError {
    match error {
        Some(error @ SiError::Value(_)) => error,
        Some(error) => SiError::coarse(format!(
            "surrogate: no orbit on the learned surface: {error}"
        )),
        None => SiError::coarse("surrogate: no orbit on the learned surface"),
    }
}

/// The inverse temperature below which the saddle has no instanton, and the
/// Cartesian direction of its unstable mode with length 1.
fn unstable_mode(hessian: &[f64], roots: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
    let d = roots.len();
    let weighted: Vec<f64> = (0..d * d)
        .map(|at| hessian[at] / (roots[at / d] * roots[at % d]))
        .collect();
    let (values, vectors) = eigh(&weighted, d)?;
    if values[0] >= 0.0 {
        return Err(SiError::value("surrogate: the saddle has no unstable mode"));
    }
    let mode: Vec<f64> = (0..d).map(|a| vectors[a * d] / roots[a]).collect();
    let norm = rgsafemath_core::dot2(&mode, &mode).sqrt();
    Ok((
        2.0 * PI / (-values[0]).sqrt(),
        mode.iter().map(|m| m / norm).collect(),
    ))
}

/// The true energy and gradient at `x`.
fn force<P: Pes>(surface: &mut P, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
    surface.set_phase(Phase::Orbit);
    let got = surface.try_evaluate(x, 1, x.len(), 1)?;
    match (got.energy.as_slice(), got.gradient) {
        (&[energy], Some(gradient))
            if gradient.len() == x.len()
                && energy.is_finite()
                && gradient.iter().all(|value| value.is_finite()) =>
        {
            Ok((energy, gradient))
        }
        _ => Err(SiError::runtime(
            "surrogate: the surface gave no finite energy and gradient",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_atoms_keeps_only_what_its_symmetry_allows() {
        let unit = [2.0 / 3.0, -1.0 / 3.0, 2.0 / 3.0];
        let on_line = |places: [f64; 3]| -> Vec<f64> {
            (places.iter().flat_map(|t| unit.map(|u| 0.5 + t * u))).collect()
        };
        let x = on_line([0.0, 1.8, -1.7]);
        let line = axis(&x).expect("line");
        let mut bent = x.clone();
        bent[1] += 1e-4;
        assert!(axis(&bent).is_none());
        // Off the line by what the count of the rotations allows.
        let mut turned = x.clone();
        turned[1] += 4e-6;
        assert!(axis(&turned).is_some());
        assert!(axis(&x[..3]).is_none());
        assert!(axis(&[1.0; 6]).is_none());

        let mut gradient = on_line([0.3, -0.2, 0.1])
            .iter()
            .map(|g| g - 0.5)
            .collect::<Vec<_>>();
        let allowed = gradient.clone();
        gradient[0] += 1e-3 * unit[1];
        gradient[1] -= 1e-3 * unit[0];
        along_axis(&mut gradient, line);
        for (g, allowed) in gradient.iter().zip(&allowed) {
            assert!((g - allowed).abs() < 1e-15);
        }

        let mut hessian = vec![0.0; 81];
        for i in 0..9 {
            for j in 0..9 {
                let pair = (1 + i / 3 + j / 3) as f64;
                let (u, v) = (unit[i % 3], unit[j % 3]);
                let same = if i % 3 == j % 3 { 0.1 * pair } else { 0.0 };
                hessian[i * 9 + j] = same + 0.7 * pair * u * v;
            }
        }
        let allowed = hessian.clone();
        about_axis(&mut hessian, line);
        for (h, allowed) in hessian.iter().zip(&allowed) {
            assert!((h - allowed).abs() < 1e-14);
        }
        // A twist of two atoms against each other is no curvature of a line.
        hessian[1] += 1e-3;
        hessian[9] -= 1e-3;
        about_axis(&mut hessian, line);
        for (h, allowed) in hessian.iter().zip(&allowed) {
            assert!((h - allowed).abs() < 1e-14);
        }
    }

    /// A process that predicts nothing but zeros.
    #[cfg(unix)]
    fn flat() -> Process {
        unsafe extern "C" fn silent() -> *const c_char {
            std::ptr::null()
        }
        unsafe extern "C" fn create(_: *const c_int, _: usize) -> *mut c_void {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn destroy(_: *mut c_void) {}
        unsafe extern "C" fn observe(
            _: *mut c_void,
            _: *const f64,
            _: usize,
            _: *const f64,
            _: usize,
            _: *const f64,
            _: usize,
            _: *const f64,
            _: usize,
            _: c_int,
            _: c_int,
            _: f64,
            _: f64,
            _: f64,
        ) -> c_int {
            SUCCESS
        }
        unsafe extern "C" fn fit(_: *mut c_void, _: c_int, _: *mut f64) -> c_int {
            SUCCESS
        }
        unsafe extern "C" fn predict(
            _: *mut c_void,
            _: *const f64,
            _: usize,
            _: c_int,
            _: c_int,
            _: *mut f64,
            _: usize,
            _: *mut f64,
            _: usize,
            _: *mut f64,
            _: usize,
            _: *mut f64,
            _: usize,
        ) -> c_int {
            SUCCESS
        }
        Process {
            handle: std::ptr::null_mut(),
            create,
            destroy,
            observe,
            fit,
            predict,
            last_error: silent,
            atom_types: vec![1],
            _library: libloading::os::unix::Library::this().into(),
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_measured_hessian_gets_no_carry() {
        let roots = vec![1.0; 3];
        let mut coeff = vec![0.0; 3 * 24];
        coeff[3] = 0.1;
        let map = crate::chirp::ChirpMap::plain(0.5 * PI).expect("map");
        let path = Path::of_orbit(&roots, &coeff, 24, map).expect("path");
        let carries = ScatteredTable::new(vec![(-1.0, vec![0.5; 9]), (1.0, vec![0.5; 9])]);
        let (saddle, beside) = ([0.0, 0.02, 0.0], [0.0, 0.03, 0.0]);
        let mut learnt = Learnt {
            process: flat(),
            points: vec![Point {
                x: saddle.to_vec(),
                energy: 0.0,
                gradient: vec![0.0; 3],
                hessian: Some(vec![2.0; 9]),
            }],
            noise: Noise::default(),
            roots,
            phase: Phase::Saddle,
            nodes: Vec::new(),
            hessians: HashMap::new(),
            uncarried: Some((path, carries.expect("carries"))),
            forces: 0,
            products: 0,
            measured: 1,
        };
        let along = [1.0, 0.0, 0.0];
        assert_eq!(learnt.product(&saddle, &along).expect("measured"), [2.0; 3]);
        assert_eq!(learnt.product(&beside, &along).expect("learnt"), [0.5; 3]);
    }
}
