//! Rows of the `golden-rule` command for a molecule that is free to move and turn.
//!
//! The two surfaces come from rgpot engines or are quadratic around the crossing point. A
//! minimum often reaches several crossing points that are rearrangements of the one in the
//! file. The rate is the sum over them, and isotopes can make some of them different.

use std::cell::{OnceCell, RefCell};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use super::correlation::{Behaviour, Correlation};
use super::fixed_energy::{
    descends, flux, log_rate, require_bound_energy, require_rotation, settles, thermal_density,
    Cost, Density, EnergyRecord, NoResult,
};
use super::turning::{Frame, Turning};
use super::{instanton, joined, GoldenRecord, ThermalPaths, INVERSE_CM, KCAL_MOL};
use crate::climb::relax_minimum;
use crate::crossed_lines::CrossedLines;
use crate::dft::{AMU_TO_AU, AU_TIME_S};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    height_of_minimum, lobatto_golden_rule_rate, log_rigid_factor, mass_weighted, minimum_offset,
    largest_component, na_tst_and_wc_rate, per_root_mass, reactant_partition, rigid_part,
    row_major, CrossingPoint, ElementLengths, LobattoGoldenOptions, LobattoGoldenRate,
    LobattoGoldenSeed, NaTstWcRate, ReactantCheck, ReactantWell, RigidSplit, RIGID_FORCE,
};
use crate::pes::{symmetric_hessian, Pes, PesDeriv};
use crate::rearrangements::{
    distance, equivalent_crossings, rearrangements, Crossings, EquivalentCrossings,
};
use crate::spectral::ExternalMotion;
use crate::spin_boson::log_vibrational_partition;
use crate::state_count::{Rotation, Rotor};
use crate::units::KB_HARTREE;
use crate::RgpotGate;
use crate::workflow::saddle::{self, Target};
use crate::workflow::{
    engine_gate, read_xyz, refusal_kind, resolve_path, EngineGate, Refusal, StationaryPoint,
    FOUR_CALL_STEP_BOHR,
};

/// Error of a gradient of an engine that a path has to live with, in hartree/bohr.
const GRADIENT_ERROR: f64 = 3e-6;
/// Smallest tolerance of a path on surfaces of an engine.
const ENGINE_TOLERANCE: f64 = 2e-4;
/// Largest displacement of an atom between the hop and a turning point at the start, in bohr.
const START_REACH: f64 = 0.5;
/// Smallest part of the thermal time on either surface at the start.
const START_SHARE: f64 = 0.1;
/// Distance of an atom from its mirror image where a path and the image are two, in bohr.
const TWO_PATHS: f64 = 0.2;
/// The same distance from which the image can already be a path of its own.
const DOUBTFUL_PATHS: f64 = 0.1;
/// Return of the correlation function from which a rate has a warning.
const DOUBTFUL_RETURN: f64 = 0.05;
/// Factor between the instanton and the integral over the time from which a rate has a warning.
const DOUBTFUL_FACTOR: f64 = 1.2;
/// Largest factor that the energies below the lowest level of the reactant can add to a rate.
const LARGEST_EXCESS: f64 = 2.0;
/// Relative change of `beta` for the mean energy of a rate.
const MEAN_ENERGY_STEP: f64 = 0.01;
/// Largest distance between the crossing points of two quadratic surfaces, in bohr.
const SAME_POINT: f64 = 1e-6;
/// Temperatures from one path to the next one, on the way to a path that the crossing point
/// does not lead to.
const COOLING: f64 = 1.25;
const COOLING_STEPS: i32 = 6;
/// Largest energy of the reactant geometry above the harmonic minimum of a quadratic surface.
const LARGEST_DEPTH: f64 = 1.0 * KCAL_MOL;
/// Largest difference of the two energies at a crossing point over `k_B T` in a classical rate.
const CROSSING_GAP: f64 = 0.05;

/// An rgpot engine and its settings.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EngineConfig {
    /// Shared library of the engine.
    pub engine: PathBuf,
    /// Encoded parameters of the engine. The charge and the spin of the state are in there.
    pub config: PathBuf,
}

/// Where the two surfaces of a molecule come from.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum SurfacesConfig {
    /// Both states from rgpot engines.
    Rgpot {
        /// XYZ file of the minimum of the reactant, which is searched for from there.
        minimum: PathBuf,
        /// XYZ file of the crossing point of lowest energy, with the atoms in the same order.
        crossing: PathBuf,
        reactant: EngineConfig,
        product: EngineConfig,
    },
    /// Energy, gradient and Hessian of both states at the crossing point, and of the
    /// reactant at its minimum.
    Quadratic {
        minimum: PathBuf,
        reactant: PathBuf,
        product: PathBuf,
        /// Height of the crossing point above the minimum of the quadratic surface, in place of
        /// the energies in the files.
        #[serde(default)]
        crossing_height_kcal_mol: Option<f64>,
    },
}

impl SurfacesConfig {
    /// Takes the relative paths from the directory `base`.
    pub(super) fn resolve(&mut self, base: &Path) {
        let paths = match self {
            Self::Rgpot {
                minimum,
                crossing,
                reactant,
                product,
            } => vec![
                minimum,
                crossing,
                &mut reactant.engine,
                &mut reactant.config,
                &mut product.engine,
                &mut product.config,
            ],
            Self::Quadratic {
                minimum,
                reactant,
                product,
                ..
            } => vec![minimum, reactant, product],
        };
        for path in paths {
            resolve_path(base, path);
        }
    }
}

/// One state at one geometry, as a file of a quadratic surface has it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SurfacePoint {
    elements: Vec<String>,
    coordinates_bohr: Vec<f64>,
    energy_hartree: f64,
    gradient_hartree_bohr: Vec<f64>,
    /// Row-major.
    hessian_hartree_bohr2: Vec<f64>,
}

impl SurfacePoint {
    fn read(path: &Path) -> Result<Self, SiError> {
        let text = fs::read_to_string(path)
            .map_err(|error| SiError::runtime(format!("read {}: {error}", path.display())))?;
        let mut point: Self = serde_json::from_str(&text)
            .map_err(|error| SiError::value(format!("{}: {error}", path.display())))?;
        let d = 3 * point.elements.len();
        let lists = [
            (&point.coordinates_bohr, d),
            (&point.gradient_hartree_bohr, d),
            (&point.hessian_hartree_bohr2, d * d),
        ];
        if d == 0 || lists.iter().any(|(list, length)| list.len() != *length) {
            return Err(SiError::value(format!(
                "{}: {} atoms need {d} coordinates, a gradient of this length and its square of \
                 second derivatives",
                path.display(),
                point.elements.len()
            )));
        }
        point.hessian_hartree_bohr2 =
            symmetric_hessian(&point.hessian_hartree_bohr2, d).map_err(|error| {
                SiError::value(format!(
                    "{}: hessian_hartree_bohr2: {error}",
                    path.display()
                ))
            })?;
        Ok(point)
    }
}

/// Quadratic surface around the origin.
#[derive(Clone, Debug)]
struct Quadratic {
    energy: f64,
    gradient: Vec<f64>,
    /// Row-major.
    hessian: Vec<f64>,
}

impl Pes for Quadratic {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        for x in xs.chunks_exact(n_dof) {
            let force: Vec<f64> = self
                .hessian
                .chunks_exact(n_dof)
                .map(|row| exact_dot_f64(row, x))
                .collect();
            energy.push(exact_sum_f64(&[
                self.energy,
                exact_dot_f64(&self.gradient, x),
                0.5 * exact_dot_f64(&force, x),
            ]));
            gradient.extend(force.iter().zip(&self.gradient).map(|(a, b)| a + b));
        }
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then(|| self.hessian.repeat(n_geom)),
        }
    }
}

impl Quadratic {
    /// The minimum and its energy, or `None` without a minimum.
    fn bottom(&self) -> Option<(Vec<f64>, f64)> {
        let n = self.gradient.len();
        let curvatures = linalg::eigvalsh_values(&self.hessian, n).ok()?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return None;
        }
        let shift = linalg::solve(&self.hessian, n, &self.gradient).ok()?;
        let energy = self.energy - 0.5 * exact_dot_f64(&self.gradient, &shift);
        Some((shift.iter().map(|value| -value).collect(), energy))
    }
}

/// A quadratic surface along the directions of its own curvatures.
struct Principal {
    energy: f64,
    curvatures: Vec<f64>,
    slopes: Vec<f64>,
    /// The directions as rows.
    directions: Vec<Vec<f64>>,
}

/// A path of one surface that leaves the hop, turns after half of `time` and comes back,
/// along one direction of the surface: `tanh(w t / 2) / w`, `1 / cosh(w t / 2)` and
/// `(1 / cosh(w t / 2) - 1) / w^2`. A direction that curves down has `w^2 < 0` and circular
/// functions. `None` from half a period on, where the way back is no longer the shortest.
fn round_trip(curvature: f64, time: f64) -> Option<[f64; 3]> {
    let half = 0.5 * time;
    let angle = curvature.abs().sqrt() * half;
    if angle < 1e-4 {
        return Some([half, 1.0, -0.5 * half * half]);
    }
    let rate = curvature.abs().sqrt();
    let (slope, inverse) = if curvature > 0.0 {
        (angle.tanh() / rate, 1.0 / angle.cosh())
    } else if angle < 0.5 * PI {
        (angle.tan() / rate, 1.0 / angle.cos())
    } else {
        return None;
    };
    Some([slope, inverse, (inverse - 1.0) / curvature])
}

impl Principal {
    fn new(surface: &Quadratic) -> Result<Self, SiError> {
        let n = surface.gradient.len();
        let (curvatures, columns) = linalg::eigh(&surface.hessian, n)?;
        let directions: Vec<Vec<f64>> = (0..n)
            .map(|k| columns.iter().skip(k).step_by(n).copied().collect())
            .collect();
        let along = |direction: &Vec<f64>| exact_dot_f64(direction, &surface.gradient);
        Ok(Self {
            energy: surface.energy,
            curvatures,
            slopes: directions.iter().map(along).collect(),
            directions,
        })
    }

    /// Second derivative by the hop of half of the action of a round trip, row-major, and
    /// its first derivative with the hop at the origin.
    fn pull(&self, time: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        let n = self.slopes.len();
        let mut matrix = vec![0.0; n * n];
        let mut vector = vec![0.0; n];
        for (k, direction) in self.directions.iter().enumerate() {
            let [slope, ..] = round_trip(self.curvatures[k], time)?;
            for (i, a) in direction.iter().enumerate() {
                vector[i] += slope * self.slopes[k] * a;
                for (j, b) in direction.iter().enumerate() {
                    matrix[i * n + j] += slope * self.curvatures[k] * a * b;
                }
            }
        }
        Some((matrix, vector))
    }

    /// Turning point of a round trip from `hop`, and its energy, which is that of the path.
    fn turning(&self, hop: &[f64], time: f64) -> Option<(Vec<f64>, f64)> {
        let mut point = vec![0.0; hop.len()];
        let mut energy = self.energy;
        for (k, direction) in self.directions.iter().enumerate() {
            let [_, inverse, fall] = round_trip(self.curvatures[k], time)?;
            let at = inverse * exact_dot_f64(direction, hop) + fall * self.slopes[k];
            energy += at * (self.slopes[k] + 0.5 * self.curvatures[k] * at);
            for (value, a) in point.iter_mut().zip(direction) {
                *value += at * a;
            }
        }
        Some((point, energy))
    }
}

/// The path between two quadratic surfaces, in closed form.
///
/// For given times the hop solves a linear equation. Both round trips then have the same
/// energy at one part of the thermal time only, since the action is concave in it as long as
/// the path is the shortest one. A surface that curves down gives such a path for a limited
/// time, and a start with more time on it leads the search to a path that is no minimum.
fn closed_path(surfaces: &[Quadratic; 2], beta: f64) -> Option<Start> {
    /// Halvings of the part of the time, more than a start needs.
    const HALVINGS: usize = 40;
    let states = [
        Principal::new(&surfaces[0]).ok()?,
        Principal::new(&surfaces[1]).ok()?,
    ];
    let n = surfaces[0].gradient.len();
    let limit = |state: &Principal| {
        let lowest = state.curvatures.first().copied().unwrap_or(0.0);
        if lowest < 0.0 {
            PI / (-lowest).sqrt()
        } else {
            beta
        }
    };
    // Time on the product.
    let mut range = [
        (beta - limit(&states[0])).max(0.0),
        limit(&states[1]).min(beta),
    ];
    let mut bracket = [false; 2];
    let mut found = None;
    for _ in 0..HALVINGS {
        let time = 0.5 * (range[0] + range[1]);
        let times = [beta - time, time];
        let pulls = [states[0].pull(times[0])?, states[1].pull(times[1])?];
        let sum =
            |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        let matrix = sum(&pulls[0].0, &pulls[1].0);
        let (stiffness, columns) = linalg::eigh(&matrix, n).ok()?;
        let longer = if stiffness[0] > 0.0 {
            let load: Vec<f64> = sum(&pulls[0].1, &pulls[1].1).iter().map(|v| -v).collect();
            let hop = linalg::solve(&matrix, n, &load).ok()?;
            let (reactant, below) = states[0].turning(&hop, times[0])?;
            let (product, above) = states[1].turning(&hop, times[1])?;
            let longer = above > below;
            bracket[usize::from(!longer)] = true;
            found = Some(Start {
                share: times[0] / beta,
                hop,
                turning: [reactant, product],
            });
            longer
        } else {
            // The surface that curves down along the unstable direction has too much time.
            let soft: Vec<f64> = columns.iter().step_by(n).copied().collect();
            let [reactant, product] = [0, 1].map(|k| {
                let rows = pulls[k].0.chunks_exact(n);
                let image: Vec<f64> = rows.map(|row| exact_dot_f64(row, &soft)).collect();
                exact_dot_f64(&image, &soft)
            });
            reactant < product
        };
        range[usize::from(!longer)] = time;
    }
    found.filter(|_| bracket == [true; 2])
}

/// Surface of an engine with its energies from `zero`.
struct EngineSide<'a> {
    engine: &'a RefCell<EngineGate>,
    zero: f64,
}

impl Pes for EngineSide<'_> {
    /// Not a number where the engine fails, which no path passes.
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.try_evaluate(xs, n_geom, n_dof, deriv)
            .unwrap_or_else(|_| PesDeriv {
                energy: vec![f64::NAN; n_geom],
                gradient: (deriv >= 1).then(|| vec![f64::NAN; n_geom * n_dof]),
                hessian: (deriv >= 2).then(|| vec![f64::NAN; n_geom * n_dof * n_dof]),
            })
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        let mut engine = self.engine.borrow_mut();
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        let mut hessian = Vec::new();
        for x in xs.chunks_exact(n_dof) {
            let (value, slope) = engine.one(x)?;
            energy.push(value - self.zero);
            gradient.extend(slope);
            if deriv >= 2 {
                hessian.extend(engine.checked_hessian(x, FOUR_CALL_STEP_BOHR)?);
            }
        }
        Ok(PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian: (deriv >= 2).then_some(hessian),
        })
    }
}

/// One state to second order at one geometry, in Cartesian coordinates.
struct State {
    energy: f64,
    gradient: Vec<f64>,
    hessian: Vec<f64>,
}

impl State {
    fn of_engine(engine: &RefCell<EngineGate>, x: &[f64]) -> Result<Self, SiError> {
        let mut engine = engine.borrow_mut();
        let (energy, gradient) = engine.settled(x)?;
        let hessian = engine.checked_hessian(x, FOUR_CALL_STEP_BOHR)?;
        Ok(Self {
            energy,
            gradient,
            hessian,
        })
    }

    fn of_point(point: SurfacePoint) -> Self {
        Self {
            energy: point.energy_hartree,
            gradient: point.gradient_hartree_bohr,
            hessian: point.hessian_hartree_bohr2,
        }
    }
}

/// What a molecule was read as.
#[derive(Clone, Debug, Serialize)]
pub struct MoleculeSummary {
    pub elements: Vec<String>,
    pub masses_amu: Vec<f64>,
    /// The minimum of the reactant, where it is not the geometry of the file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum: Option<StationaryPoint>,
    /// Vibrations of the reactant minimum as wavenumbers.
    pub reactant_frequencies_cm1: Vec<f64>,
    /// Energy of the reactant at the crossing point above the minimum.
    pub crossing_height_kcal_mol: f64,
    /// Energy of the product minus that of the reactant at the crossing point.
    pub crossing_gap_kcal_mol: f64,
}

/// The crossing points of one kind in a row.
#[derive(Clone, Debug, Serialize)]
pub struct ChannelRecord {
    /// Masses of the atoms at the crossing point, in the order of the atoms in its file.
    pub masses_amu: Vec<f64>,
    /// Number of these crossing points around the minimum.
    pub equivalent_crossings: usize,
    /// Rate through all of them.
    pub rate_per_s: Option<f64>,
    /// Estimated error of the logarithm of the rate, as `ln_rate_error` at a temperature and
    /// as [`EnergyRecord::ln_error`] without the density of states at an energy.
    pub ln_error: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    /// Temperature at which the thermal instanton has the energy of the row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stationary_temperature_k: Option<f64>,
    pub refusal: Option<Refusal>,
}

/// A path of one channel and its logarithm of the rate or of `N(E)`, for one crossing point.
struct Solved {
    log: f64,
    error: Option<f64>,
    beta: f64,
    next_order: Option<f64>,
    /// What steepest descent leaves of it, for a row at an energy.
    remainder: f64,
    /// Logarithm of [`EnergyRecord::time_integral_factor`].
    log_time_factor: Option<f64>,
    path: LobattoGoldenRate,
    check: Check,
    excess: Excess,
}

/// The part of a rate from energies where the reactant has no states.
///
/// A rate is the integral of `N(E) exp(-beta E)`. The reactant has no states below its lowest
/// level, but the surface that the rate comes from can go on there, and does so without end
/// when it curves down at the crossing point.
#[derive(Clone, Copy)]
enum Excess {
    /// At most this logarithm of the factor by which the rate is too large.
    Small(f64),
    /// The mean energy of the rate is below the lowest level by this.
    BelowLevel(f64),
    /// The path is below the minimum by this, on a quadratic surface without a mean energy.
    PathBelowMinimum(f64),
    /// The same on the surface of an engine.
    LowerPoint(f64),
    /// The surfaces have no path next to `beta`.
    Unknown,
}

impl Excess {
    fn require_states(self) -> Result<(), NoResult> {
        const NO_STATES: &str = "of the reactant, where the reactant has no states:";
        const WAYS_OUT: &str = "Take a rate at a fixed energy, or engines, which know the surface \
                                away from the crossing point";
        let (kind, reason) = match self {
            Self::Small(_) | Self::Unknown => return Ok(()),
            Self::BelowLevel(below) => (
                "below-lowest-level",
                format!(
                    "the mean energy of the rate is {:.2} kcal/mol below the lowest level \
                     {NO_STATES} its quadratic surface at the crossing point goes on there, and \
                     the rate would be too large. {WAYS_OUT}",
                    below / KCAL_MOL
                ),
            ),
            Self::PathBelowMinimum(below) => (
                "below-minimum",
                format!(
                    "the path is {:.2} kcal/mol below the minimum {NO_STATES} its quadratic \
                     surface at the crossing point goes on there, and the rate would be too large. \
                     {WAYS_OUT}",
                    below / KCAL_MOL
                ),
            ),
            Self::LowerPoint(below) => (
                "below-minimum",
                format!(
                    "the path is {:.2} kcal/mol below the minimum {NO_STATES} its surface has a \
                     lower point on the way, and the rate would be too large. Start from the \
                     minimum there",
                    below / KCAL_MOL
                ),
            ),
        };
        Err(NoResult::new(kind, reason))
    }
}

/// What the quadratic surfaces and the images of a path say about its rate.
struct Check {
    /// `None` where the quadratic surfaces have no path. The inner one is `None` when a
    /// singularity separates the path from the integral over the time.
    quadratic: Option<Option<Behaviour>>,
    /// Distance of the path from its farthest image, in bohr.
    image: f64,
}

/// The channels of a row put together.
struct Total {
    log: f64,
    error: Option<f64>,
    /// The mean of the factors of the channels.
    time_factor: Option<f64>,
}

/// A molecule with the energies of both states from the minimum of the reactant.
pub(super) struct Molecule {
    elements: Vec<String>,
    /// Of the atoms, in daltons.
    masses_amu: Vec<f64>,
    minimum: Vec<f64>,
    reactant: State,
    frequencies: Vec<f64>,
    crossing: Vec<f64>,
    /// The reactant and the product at the crossing point.
    crossed: [State; 2],
    /// Without engines the surfaces are quadratic around the crossing point.
    engines: Option<Engines>,
    crossings: Crossings,
    /// Whether an energy contains the rotation.
    rotates: bool,
}

struct Engines {
    states: [RefCell<EngineGate>; 2],
    /// Energy of the reactant minimum.
    zero: f64,
    /// The minimum where it is not the geometry of the file, and what noise leaves of the way
    /// to it.
    minimum: Option<StationaryPoint>,
    left: saddle::Left,
    /// Minimum of the product below the crossing point, once it was looked for.
    product: OnceCell<Option<Well>>,
}

impl Engines {
    fn new(states: [RefCell<EngineGate>; 2], zero: f64) -> Self {
        Self {
            states,
            zero,
            minimum: None,
            left: saddle::Left::default(),
            product: OnceCell::new(),
        }
    }

    /// Minimum that the product relaxes to from the crossing point. There is none when the
    /// molecule falls apart, or when the engine fails on the way.
    fn product_well(&self, crossing: &[f64], linear: bool, cost: &mut Cost) -> Option<&Well> {
        let relax = || -> Option<Well> {
            let engine = &mut *self.states[1].borrow_mut();
            let before = engine.calls();
            let shared = RgpotGate::new(|x: &[f64]| engine.one(x));
            let motion = ExternalMotion::Molecule { linear };
            let relaxed = relax_minimum(shared, crossing, motion)
                .map(|(_, coordinates, report, _)| (coordinates, report));
            cost.gradients += (engine.calls() - before) as usize;
            let (coordinates, report) = relaxed.ok()?;
            if !(report.grad_norm <= rgmin::Control::default().gtol) {
                return None;
            }
            cost.hessians += 1;
            Some(Well {
                energy: report.value - self.zero,
                hessian: engine
                    .checked_hessian(&coordinates, FOUR_CALL_STEP_BOHR)
                    .ok()?,
                coordinates,
            })
        };
        self.product.get_or_init(relax).as_ref()
    }
}

/// A minimum of an engine, with its energy from the minimum of the reactant.
struct Well {
    coordinates: Vec<f64>,
    energy: f64,
    hessian: Vec<f64>,
}

/// The minimum of the reactant next to `file`, and what noise leaves of the way to it.
///
/// The vibrations change in first order with the distance from the minimum. A file with three
/// decimals so misses the rate by far more than the path does, and its energy does not show it.
fn relaxed_reactant(
    engine: &RefCell<EngineGate>,
    file: &[f64],
    masses: &[f64],
) -> Result<(Option<StationaryPoint>, Vec<f64>, saddle::Left), SiError> {
    let mut engine = engine.borrow_mut();
    let before = engine.calls();
    let search = saddle::locate(Target::Minimum, &mut *engine, file, masses, true, false)?;
    let forces = engine.calls() - before;
    let Some(found) = search.found else {
        return Ok((None, file.to_vec(), search.left));
    };
    let (energy, _) = engine.settled(file)?;
    let mut point = found.shift(&found.x, file, energy);
    point.forces = forces;
    Ok((Some(point), found.x, search.left))
}

/// Masses of all coordinates in atomic units.
fn coordinate_masses(masses_amu: &[f64]) -> Vec<f64> {
    let atoms = masses_amu.iter();
    atoms.flat_map(|mass| [mass * AMU_TO_AU; 3]).collect()
}

fn mass_count() -> SiError {
    SiError::value("model.masses_amu must contain one value per atom")
}

impl Molecule {
    /// The molecule with the energy of its rotation in the energies of the rows.
    pub fn rotating(self, rotates: bool) -> Self {
        Self { rotates, ..self }
    }

    pub fn read(masses_amu: &[f64], surfaces: &SurfacesConfig) -> Result<Self, SiError> {
        if !masses_amu
            .iter()
            .all(|mass| mass.is_finite() && *mass > 0.0)
        {
            return Err(SiError::value(
                "model.masses_amu values must be positive and finite",
            ));
        }
        match surfaces {
            SurfacesConfig::Rgpot {
                minimum,
                crossing,
                reactant,
                product,
            } => {
                let minimum = read_xyz(minimum, Some(masses_amu))?;
                let crossing = read_xyz(crossing, Some(masses_amu))?;
                let open = |state: &EngineConfig| {
                    // A free molecule has no periodic images.
                    let check_images = false;
                    engine_gate(
                        &state.engine,
                        &state.config,
                        None,
                        None,
                        check_images,
                        &minimum,
                    )
                    .map(|(engine, _, _)| RefCell::new(engine))
                };
                let states = [open(reactant)?, open(product)?];
                let masses = coordinate_masses(masses_amu);
                let (moved, bottom, left) =
                    relaxed_reactant(&states[0], &minimum.coordinates_bohr, &masses)?;
                let well = State::of_engine(&states[0], &bottom)?;
                let at_crossing = |engine| State::of_engine(engine, &crossing.coordinates_bohr);
                let crossed = [at_crossing(&states[0])?, at_crossing(&states[1])?];
                let zero = well.energy;
                let engines = Engines {
                    minimum: moved,
                    left,
                    ..Engines::new(states, zero)
                };
                Self::new(
                    masses_amu,
                    (minimum.symbols, bottom, well),
                    (crossing.symbols, crossing.coordinates_bohr, crossed),
                    Some(engines),
                )
            }
            SurfacesConfig::Quadratic {
                minimum,
                reactant,
                product,
                crossing_height_kcal_mol,
            } => {
                let mut minimum = SurfacePoint::read(minimum)?;
                let mut reactant = SurfacePoint::read(reactant)?;
                let mut product = SurfacePoint::read(product)?;
                if reactant.elements != product.elements
                    || distance(&reactant.coordinates_bohr, &product.coordinates_bohr) > SAME_POINT
                {
                    return Err(SiError::value(
                        "the reactant and the product of quadratic surfaces have to be at one crossing point",
                    ));
                }
                if masses_amu.len() != minimum.elements.len() {
                    return Err(mass_count());
                }
                let (depth, _) = height_of_minimum(
                    &minimum.coordinates_bohr,
                    &minimum.gradient_hartree_bohr,
                    &minimum.hessian_hartree_bohr2,
                    &coordinate_masses(masses_amu),
                    true,
                )?;
                if depth.abs() > LARGEST_DEPTH {
                    return Err(SiError::value(format!(
                        "the geometry of the reactant is {:.2} kcal/mol above the minimum of its \
                         quadratic surface, and at most {:.2} is accepted",
                        depth / KCAL_MOL,
                        LARGEST_DEPTH / KCAL_MOL
                    )));
                }
                minimum.energy_hartree -= depth;
                let in_files = (reactant.energy_hartree - minimum.energy_hartree) / KCAL_MOL;
                if let Some(height) = crossing_height_kcal_mol {
                    let energy = minimum.energy_hartree + height * KCAL_MOL;
                    (reactant.energy_hartree, product.energy_hartree) = (energy, energy);
                } else if in_files <= 0.0 {
                    return Err(SiError::value(format!(
                        "the crossing point is {in_files:.2} kcal/mol above the minimum of the \
                         reactant in the files of the surfaces, and it has to be above it"
                    )));
                }
                Self::new(
                    masses_amu,
                    (
                        minimum.elements.clone(),
                        minimum.coordinates_bohr.clone(),
                        State::of_point(minimum),
                    ),
                    (
                        reactant.elements.clone(),
                        reactant.coordinates_bohr.clone(),
                        [reactant, product].map(State::of_point),
                    ),
                    None,
                )
            }
        }
    }

    fn new(
        masses_amu: &[f64],
        (elements, minimum, mut reactant): (Vec<String>, Vec<f64>, State),
        (at_crossing, crossing, mut crossed): (Vec<String>, Vec<f64>, [State; 2]),
        engines: Option<Engines>,
    ) -> Result<Self, SiError> {
        if elements != at_crossing {
            return Err(SiError::value(
                "the minimum and the crossing point need the same atoms in the same order",
            ));
        }
        if masses_amu.len() != elements.len() {
            return Err(mass_count());
        }
        for state in &mut crossed {
            state.energy -= reactant.energy;
        }
        reactant.energy = 0.0;
        let well = (&minimum[..], &reactant.hessian[..]);
        let crossings = equivalent_crossings(&elements, masses_amu, well, &crossing)?;
        let mut molecule = Self {
            elements,
            masses_amu: masses_amu.to_vec(),
            minimum,
            reactant,
            frequencies: Vec::new(),
            crossing,
            crossed,
            engines,
            crossings,
            rotates: false,
        };
        // The frequencies do not depend on the temperature.
        let masses = coordinate_masses(masses_amu);
        let (partition, _) = reactant_partition(&molecule.well(), &masses, 1.0, 1.0, true)?;
        molecule.frequencies = partition.frequencies;
        Ok(molecule)
    }

    fn well(&self) -> ReactantWell<'_> {
        ReactantWell {
            coordinates: &self.minimum,
            energy: 0.0,
            hessian: &self.reactant.hessian,
            spin_degeneracy: 1.0,
        }
    }

    pub fn modes(&self) -> usize {
        self.frequencies.len()
    }

    pub fn summary(&self) -> MoleculeSummary {
        let [reactant, product] = [0, 1].map(|state| self.crossed[state].energy);
        MoleculeSummary {
            elements: self.elements.clone(),
            masses_amu: self.masses_amu.clone(),
            minimum: (self.engines.as_ref()).and_then(|engines| engines.minimum.clone()),
            reactant_frequencies_cm1: self.frequencies.iter().map(|w| w / INVERSE_CM).collect(),
            crossing_height_kcal_mol: reactant / KCAL_MOL,
            crossing_gap_kcal_mol: (product - reactant) / KCAL_MOL,
        }
    }

    /// Error of the logarithm of the rate from the minimum of an engine, or the refusal of a
    /// geometry that is not the minimum at this temperature. The energy of a quadratic surface
    /// is already the one of its minimum.
    fn minimum_error(&self, beta: f64) -> Result<f64, SiError> {
        let Some(engines) = &self.engines else {
            return Ok(0.0);
        };
        let State {
            gradient, hessian, ..
        } = &self.reactant;
        let masses = coordinate_masses(&self.masses_amu);
        minimum_offset(&self.minimum, gradient, hessian, &masses, beta, true)?;
        engines.left.error(beta)
    }

    /// Hessians of both states at every kind of crossing, with the masses of the coordinates.
    /// Isotopes can sit on other places there than in the file.
    pub fn crossing_hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let kinds = self.crossings.kinds.iter();
        let of_kind = |kind: &EquivalentCrossings| {
            let masses = coordinate_masses(&kind.masses);
            self.crossed
                .each_ref()
                .map(|state| (state.hessian.clone(), masses.clone()))
        };
        kinds.flat_map(of_kind).collect()
    }

    fn channels(&self, rotation: Rotation) -> Result<Vec<Channel<'_>>, SiError> {
        self.crossings
            .kinds
            .iter()
            .map(|kind| Channel::new(self, kind, rotation))
            .collect()
    }

    /// Nonadiabatic transition-state theory for one crossing point of a kind.
    fn classical(
        &self,
        channel: &Channel<'_>,
        beta: f64,
        coupling: f64,
    ) -> Result<NaTstWcRate, SiError> {
        let [reactant, product] = &self.crossed;
        let gap = beta * (product.energy - reactant.energy).abs();
        if gap > CROSSING_GAP {
            return Err(SiError::value(format!(
                "the two surfaces differ by {gap:.2e} k_B T at the crossing point, and at most \
                 {CROSSING_GAP} is accepted"
            )));
        }
        let crossing = CrossingPoint {
            coordinates: &self.crossing,
            energy: reactant.energy,
            gradients: [&reactant.gradient, &product.gradient],
            hessians: [&reactant.hessian, &product.hessian],
            coupling,
        };
        na_tst_and_wc_rate(&crossing, &self.well(), &channel.masses, beta, 1.0, true)
    }

    pub fn thermal_row(&self, temperature: f64, coupling: f64) -> GoldenRecord {
        let started = Instant::now();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let per_second = ln_certified(AU_TIME_S);
        let mut cost = Cost::default();
        let mut newton_steps = 0;
        let masses = coordinate_masses(&self.masses_amu);
        let prepared = self.minimum_error(beta).and_then(|left| {
            let (partition, _) = reactant_partition(&self.well(), &masses, beta, 1.0, true)?;
            Ok((self.channels(Rotation::Without)?, partition, left))
        });
        let (solved, classical) = match &prepared {
            Err(error) => (Err(NoResult::from(error.clone())), Err(error.clone())),
            Ok((channels, partition, left)) => {
                let solve = |channel: &Channel<'_>| -> Result<Solved, NoResult> {
                    let path = instanton(channel, beta, coupling)?;
                    let excess = channel.excess(&path, beta, coupling);
                    excess.require_states()?;
                    cost.gradients += path.calls.gradients;
                    cost.hessians += path.calls.hessians;
                    newton_steps += path.orbit.iterations();
                    Ok(Solved {
                        log: path.log_rate_times_zr - partition.log - per_second,
                        error: (path.error.total()).map(|error| error + partition.rounding + left),
                        beta,
                        next_order: None,
                        remainder: 0.0,
                        log_time_factor: None,
                        check: channel.check(&path, beta),
                        excess,
                        path,
                    })
                };
                let solved: Vec<_> = channels.iter().map(solve).collect();
                let classical: Result<Vec<f64>, SiError> = channels
                    .iter()
                    .map(|channel| {
                        let rate = self.classical(channel, beta, coupling)?;
                        Ok(rate.na_tst_rate * channel.kind.count as f64)
                    })
                    .collect();
                (Ok(solved), classical)
            }
        };
        let total = self.total(&solved);
        let classical = classical.map(|rates| exact_sum_f64(&rates) * exp_certified(-per_second));
        let found = total.as_ref().ok();
        let single = self.single(&solved);
        let rate = found.map(|total| exp_certified(total.log));
        let classical_rate = classical.as_ref().ok().copied();
        GoldenRecord {
            temperature_k: temperature,
            status: if found.is_some() { "ok" } else { "refused" },
            correlation_return: found.and_then(|_| largest_return(&solved)),
            ratio_to_classical: rate.zip(classical_rate).map(|(rate, other)| rate / other),
            exact_ratio_to_classical: None,
            rate_per_s: rate,
            exact_rate_per_s: None,
            classical_rate_per_s: classical_rate,
            ln_rate: found.map(|total| total.log),
            ln_rate_error: found.and_then(|total| total.error),
            action: single.map(|solved| solved.path.orbit.action()),
            product_time_fraction: single.map(Solved::product_share),
            newton_steps: found.map(|_| newton_steps),
            gradients: found.map(|_| cost.gradients),
            hessians: found.map(|_| cost.hessians),
            warning: found.and_then(|_| self.warning(&solved)),
            refusal: total.as_ref().err().cloned(),
            exact_refusal: Some(no_exact_result().refusal()),
            classical_refusal: classical.as_ref().err().map(|error| Refusal {
                kind: refusal_kind(error).to_string(),
                reason: error.to_string(),
            }),
            channels: Some(self.records(&solved, |solved| solved.log)),
            paths: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        }
        .with_a_number()
    }

    pub fn energy_row(
        &self,
        energy_kcal_mol: f64,
        angular_momentum: Option<u32>,
        coupling: f64,
    ) -> EnergyRecord {
        let started = Instant::now();
        let rotation = match angular_momentum {
            Some(momentum) => Rotation::Momentum(momentum),
            None if self.rotates => Rotation::Whole,
            None => Rotation::Without,
        };
        let energy = energy_kcal_mol * KCAL_MOL;
        let mut cost = Cost::default();
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        let mut prepare = || -> Result<_, NoResult> {
            require_bound_energy(energy)?;
            let rotor = Rotor::of_atoms(&self.minimum, &coordinate_masses(&self.masses_amu))?;
            require_rotation("reactant", &rotor, rotation, 0.0, energy)?;
            let turning = rotor.log_partition(rotation)?;
            let density = thermal_density(self.modes(), energy, &|beta| {
                log_vibrational_partition(&self.frequencies, beta) + turning(beta)
            })?;
            let channels = self.channels(rotation)?;
            let mut open = Vec::with_capacity(channels.len());
            for channel in channels {
                let (reactant, product) = channel.lowest_levels(&mut cost);
                // The reactant does have states at this energy, so its surface is wrong here.
                if let Some(level) = reactant {
                    require_rotation("reactant", &rotor, rotation, level - zero_point, energy)?;
                }
                let product = match product {
                    Some((geometry, level)) => {
                        let rotor = Rotor::of_atoms(&geometry, &channel.masses)?;
                        require_rotation("product", &rotor, rotation, level - zero_point, energy)
                    }
                    None => Ok(()),
                };
                open.push(product.map(|()| channel).map_err(NoResult::closed));
            }
            Ok((open, density))
        };
        let prepared = prepare();
        let mut density = None;
        let solved = prepared.map(|(channels, states)| {
            density = Some(Density {
                log: states.log,
                error: states.total_error(),
                next_order: Some(states.next_order),
                remainder: states.remainder,
            });
            let mut solve = |channel: Result<Channel<'_>, NoResult>| -> Result<Solved, NoResult> {
                let channel = &channel?;
                let energy = energy + zero_point;
                let start = channel.start_beta(energy)?;
                let flux = flux(channel, energy, start, coupling, &mut cost)?;
                let excess = channel.excess_at_energy(&flux.path, flux.at.beta);
                excess.require_states()?;
                // The vibrations of the minimum are in the density of states too, with at most the
                // weight that they have here.
                let left = 2.0 * self.minimum_error(flux.at.beta)?;
                Ok(Solved {
                    log: flux.at.log + ln_certified(2.0 * PI),
                    error: flux.error().map(|error| error + left),
                    beta: flux.at.beta,
                    next_order: Some(flux.at.next_order),
                    remainder: flux.at.remainder,
                    log_time_factor: flux.log_time_factor,
                    check: channel.check(&flux.path, flux.at.beta),
                    excess,
                    path: flux.path,
                })
            };
            channels.into_iter().map(&mut solve).collect::<Vec<_>>()
        });
        let total = self.total(&solved);
        let found = total.as_ref().ok();
        let single = self.single(&solved);
        let orders = || {
            let channels = solved.iter().flatten().flatten();
            channels.filter_map(|solved| solved.next_order)
        };
        let furthest = |a: &f64, b: &f64| a.abs().total_cmp(&b.abs());
        let next_order = found.and_then(|_| orders().max_by(furthest));
        let reactant_next_order =
            found.and_then(|_| density.as_ref().and_then(|density| density.next_order));
        let settled = density.as_ref().is_none_or(|one| settles(one.remainder))
            && (solved.iter().flatten().flatten()).all(|one| settles(one.remainder));
        let log = found.map(|total| total.log);
        let rate = |log: f64| {
            density
                .as_ref()
                .map_or(f64::NAN, |density| log_rate(log, density))
        };
        EnergyRecord {
            energy_kcal_mol,
            angular_momentum,
            status: match found {
                None => "refused",
                Some(_)
                    if settled
                        && descends(reactant_next_order)
                        && orders().all(|next| descends(Some(next))) =>
                {
                    "ok"
                }
                Some(_) => "approximate",
            },
            cumulative_probability: log.map(exp_certified),
            exact_cumulative_probability: None,
            rate_per_s: log.map(|log| exp_certified(rate(log))),
            exact_rate_per_s: None,
            reactant_states_per_kcal_mol: density
                .as_ref()
                .filter(|_| found.is_some())
                .map(|density| exp_certified(density.log) * KCAL_MOL),
            ln_cumulative_probability: log,
            ln_error: found
                .and_then(|total| total.error)
                .zip(density.as_ref())
                .map(|(error, density)| error + density.error + density.remainder),
            time_integral_factor: found.and_then(|total| total.time_factor),
            next_order,
            reactant_next_order,
            stationary_temperature_k: single.map(Solved::temperature),
            correlation_return: found.and_then(|_| largest_return(&solved)),
            action: single.map(|solved| solved.path.orbit.action()),
            product_time_fraction: single.map(Solved::product_share),
            thermal_paths: cost.paths,
            gradients: cost.gradients,
            hessians: cost.hessians,
            warning: found.and_then(|_| self.warning(&solved)),
            refusal: total.as_ref().err().cloned(),
            exact_refusal: Some(no_exact_result().refusal()),
            channels: Some(self.records(&solved, |solved| rate(solved.log))),
            wall_seconds: started.elapsed().as_secs_f64(),
        }
        .with_a_number()
    }

    /// The only channel of a row, whose path is that of the row.
    fn single<'a>(
        &self,
        solved: &'a Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Option<&'a Solved> {
        match solved.as_deref() {
            Ok([Ok(only)]) => Some(only),
            _ => None,
        }
    }

    /// Sum over all crossing points, or the first refusal. Those with a closed product add
    /// nothing, and are a refusal only when no other is left.
    fn total(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Result<Total, Refusal> {
        let channels = solved.as_ref().map_err(NoResult::refusal)?;
        let mut parts = Vec::with_capacity(channels.len());
        let any_open = channels
            .iter()
            .any(|solved| !matches!(solved, Err(refusal) if refusal.closed));
        for (solved, kind) in channels.iter().zip(&self.crossings.kinds) {
            if any_open && matches!(solved, Err(refusal) if refusal.closed) {
                continue;
            }
            let solved = solved.as_ref().map_err(NoResult::refusal)?;
            parts.push((solved.log + ln_certified(kind.count as f64), solved));
        }
        let largest = parts.iter().fold(f64::MIN, |most, (log, _)| most.max(*log));
        let shares: Vec<f64> = parts
            .iter()
            .map(|(log, _)| exp_certified(log - largest))
            .collect();
        let sum = exact_sum_f64(&shares);
        let mean = |of: &dyn Fn(&Solved) -> Option<f64>| {
            let values: Option<Vec<f64>> = parts.iter().map(|(_, solved)| of(solved)).collect();
            values.map(|values| exact_dot_f64(&shares, &values) / sum)
        };
        Ok(Total {
            log: largest + ln_certified(sum),
            error: mean(&|solved| solved.error),
            time_factor: mean(&|solved| solved.log_time_factor.map(exp_certified)),
        })
    }

    /// What makes the rate of a row less certain than its status says.
    fn warning(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<String> {
        let checks = || {
            solved
                .iter()
                .flatten()
                .flatten()
                .map(|solved| &solved.check)
        };
        let factors = || solved.iter().flatten().flatten();
        let mut warnings = Vec::new();
        let returned = largest_return(solved).filter(|share| *share > DOUBTFUL_RETURN);
        if let Some(share) = returned {
            warnings.push(format!(
                "{:.0} % of the correlation function of the harmonic surfaces comes back, so the \
                 rate depends on where the integral over the time ends",
                100.0 * share.min(1.0)
            ));
        }
        // An error of the instanton that is too small for a warning of its own adds up with it.
        let small = 0.0..=ln_certified(DOUBTFUL_FACTOR);
        let excess = factors().filter_map(|solved| match solved.excess {
            Excess::Small(log) => {
                let instanton = solved.log_factor().map(|factor| -factor);
                Some(log + instanton.filter(|log| small.contains(log)).unwrap_or(0.0))
            }
            _ => None,
        });
        let excess = excess.fold(0.0, f64::max);
        if excess > ln_certified(DOUBTFUL_FACTOR) {
            warnings.push(format!(
                "a part of the rate comes from energies below the lowest level of the reactant, \
                 where the reactant has no states, and the rate can be {:.1} times too large",
                exp_certified(excess)
            ));
        }
        if factors().any(|solved| matches!(solved.excess, Excess::Unknown)) {
            warnings.push(
                "it is not known how much of the rate comes from energies below the lowest level \
                 of the reactant, where the reactant has no states"
                    .to_string(),
            );
        }
        let furthest = |a: &f64, b: &f64| a.abs().total_cmp(&b.abs());
        let factor = factors()
            .filter_map(Solved::log_factor)
            .max_by(furthest)
            .filter(|factor| factor.abs() > ln_certified(DOUBTFUL_FACTOR));
        if let Some(factor) = factor {
            warnings.push(format!(
                "on the harmonic surfaces the integral over the time gives {:.2} times the rate of \
                 the instanton",
                exp_certified(factor)
            ));
        }
        if checks().any(|check| matches!(check.quadratic, Some(None))) {
            warnings.push(
                "a singularity of the correlation function of the harmonic surfaces separates the \
                 path from the integral over the time, and the rate can be wrong by more than a \
                 factor of 2"
                    .to_string(),
            );
        }
        warnings.extend(self.rigid_warning());
        if checks().any(|check| check.quadratic.is_none()) {
            warnings.push(
                "the rate is not checked against the integral over the time, because the harmonic \
                 surfaces have no path at this temperature"
                    .to_string(),
            );
        }
        let unknown = |solved: &Solved| {
            let behaviour = solved.check.quadratic.flatten();
            behaviour.is_some_and(|own| own.returned.is_none() || solved.log_factor().is_none())
        };
        if factors().any(unknown) {
            warnings.push(
                "the integral over the time on the harmonic surfaces is not known in full, so the \
                 rate is only partly checked against it"
                    .to_string(),
            );
        }
        let path = checks().map(|check| check.image).fold(0.0, f64::max);
        let images = [
            ("crossing point", self.crossings.undecided_image),
            ("path", Some(path).filter(|image| *image > DOUBTFUL_PATHS)),
        ];
        for (what, image) in images {
            if let Some(image) = image {
                warnings.push(format!(
                    "an image of the {what} is {image:.2} bohr away and counts as the same one: if \
                     it is another one, the rate is up to twice as large"
                ));
            }
        }
        if let Some(minimum) = self.crossings.undecided_minimum {
            warnings.push(format!(
                "an image of the minimum is {:.1} kcal/mol higher on its harmonic surface and \
                 counts as the same one: if the minimum is not symmetric, the rate is up to {:.0} \
                 times too large",
                minimum.energy / KCAL_MOL,
                minimum.excess.ceil()
            ));
        }
        joined(warnings)
    }

    /// The rate takes the rigid motions out of the gradients. Without a word a net force would
    /// then hide that the gradients are wrong or those of a molecule that something holds.
    fn rigid_warning(&self) -> Option<String> {
        let states = [&self.reactant, &self.crossed[0], &self.crossed[1]];
        let largest = largest_component(states.map(|state| &state.gradient[..]));
        let minimum = "the reactant at its minimum";
        let mut points = vec![(minimum, &self.minimum, &self.reactant, &self.masses_amu)];
        let names = [
            "the reactant at the crossing point",
            "the product at the crossing point",
        ];
        // The rigid motions depend on the masses, and an isotope has its own at each crossing.
        for kind in &self.crossings.kinds {
            for (what, state) in names.into_iter().zip(&self.crossed) {
                points.push((what, &self.crossing, state, &kind.masses));
            }
        }
        let parts = points.into_iter().filter_map(|(what, x, state, masses)| {
            let part = rigid_part(x, &state.gradient, &coordinate_masses(masses)).ok()?;
            Some((part, what, net_pull(x, &state.gradient, masses)))
        });
        let (part, what, [force, torque]) = parts.max_by(|a, b| a.0.total_cmp(&b.0))?;
        if part <= RIGID_FORCE * largest {
            return None;
        }
        Some(format!(
            "the gradient of {what} has a net force of {force:.1e} hartree/bohr and a net torque of \
             {torque:.1e} hartree, and a free molecule has none: the rate leaves them out, and it is \
             wrong if the rest of the gradient is"
        ))
    }

    /// `log_rate` is the logarithm of the rate for one crossing point.
    fn records(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
        log_rate: impl Fn(&Solved) -> f64,
    ) -> Vec<ChannelRecord> {
        let record = |(index, kind): (usize, &EquivalentCrossings)| {
            let own = solved.as_ref().ok().map(|channels| &channels[index]);
            let found = own.and_then(|own| own.as_ref().ok());
            ChannelRecord {
                masses_amu: kind.masses.clone(),
                equivalent_crossings: kind.count,
                rate_per_s: found
                    .map(|solved| exp_certified(log_rate(solved)) * kind.count as f64)
                    .filter(|rate| rate.is_finite()),
                ln_error: found.and_then(|solved| solved.error),
                action: found.map(|solved| solved.path.orbit.action()),
                product_time_fraction: found.map(Solved::product_share),
                stationary_temperature_k: found
                    .filter(|solved| solved.next_order.is_some())
                    .map(Solved::temperature),
                refusal: own
                    .and_then(|own| own.as_ref().err())
                    .map(NoResult::refusal),
            }
        };
        self.crossings
            .kinds
            .iter()
            .enumerate()
            .map(record)
            .collect()
    }
}

/// Largest return of the correlation function among the channels of a row.
fn largest_return(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<f64> {
    let checks = solved.iter().flatten().flatten();
    checks
        .filter_map(|solved| solved.check.quadratic??.returned)
        .max_by(f64::total_cmp)
}

fn no_exact_result() -> NoResult {
    NoResult::new(
        "no-exact-result",
        "the exact golden-rule rate is known for the models only, not for a molecule",
    )
}

impl Solved {
    /// Logarithm of the integral over the time divided by its leading order, in `N(E)` for a
    /// row at an energy.
    fn log_factor(&self) -> Option<f64> {
        let at_temperature = || self.check.quadratic??.log_factor();
        self.log_time_factor.or_else(at_temperature)
    }

    fn product_share(&self) -> f64 {
        1.0 - self.path.orbit.tau() / self.beta
    }

    fn temperature(&self) -> f64 {
        1.0 / (KB_HARTREE * self.beta)
    }
}

/// The crossing points of one kind.
struct Channel<'a> {
    molecule: &'a Molecule,
    kind: &'a EquivalentCrossings,
    /// Of the coordinates of the crossing point, in atomic units.
    masses: Vec<f64>,
    split: RigidSplit,
    /// The turn of the states to second order at the crossing point.
    frame: Frame,
    /// These states in the mass-weighted internal coordinates of the crossing point, with the
    /// kinetic energy that these coordinates have there. The path between them has a closed
    /// form and an exact correlation function. It is the start of a path in space and its check,
    /// and no rate comes from it.
    internal: [Quadratic; 2],
    /// The part of the rotation in the flux of a path.
    rotation: Rotation,
    /// The last path, from which the next one starts.
    last: RefCell<Option<(f64, Start)>>,
    /// The paths between the states of `internal` that were needed so far, with their `beta`.
    quadratic: RefCell<Vec<(f64, QuadraticPath)>>,
}

/// The path between the quadratic surfaces in the internal coordinates of the crossing point.
#[derive(Clone)]
struct QuadraticPath {
    /// Start of the path in space: with engines where the search from the free fall ended, and
    /// else the closed path.
    start: Option<Start>,
    /// Time on the product of the path that the check of a rate takes, or `None` without one.
    product_time: Option<f64>,
}

/// Sizes of the net force and of the net torque around the centre of mass.
fn net_pull(x: &[f64], gradient: &[f64], masses_amu: &[f64]) -> [f64; 2] {
    let total = exact_sum_f64(masses_amu);
    let along = |values: &[f64], axis: usize| -> Vec<f64> {
        values.iter().skip(axis).step_by(3).copied().collect()
    };
    let arms = [0, 1, 2].map(|axis| {
        let places = along(x, axis);
        let centre = exact_dot_f64(&places, masses_amu) / total;
        places
            .iter()
            .map(|place| place - centre)
            .collect::<Vec<_>>()
    });
    let pulls = [0, 1, 2].map(|axis| along(gradient, axis));
    let force = [0, 1, 2].map(|axis| exact_sum_f64(&pulls[axis]));
    let torque = [(1, 2), (2, 0), (0, 1)]
        .map(|(a, b)| exact_dot_f64(&arms[a], &pulls[b]) - exact_dot_f64(&arms[b], &pulls[a]));
    [blue_norm2(&force), blue_norm2(&torque)]
}

/// Options of a path between quadratic surfaces in the internal coordinates of a point.
fn quadratic_options() -> LobattoGoldenOptions {
    LobattoGoldenOptions {
        reactant_check: ReactantCheck::NoReactant,
        // The states can curve down together along the normal of the seam. A path is a
        // minimum there only together with its times.
        hop_held: true,
        ..LobattoGoldenOptions::default()
    }
}

/// Points of a path, in the coordinates of its surfaces.
#[derive(Clone)]
struct Start {
    /// Part of the thermal time on the reactant.
    share: f64,
    hop: Vec<f64>,
    turning: [Vec<f64>; 2],
}

impl Start {
    fn of_path(path: &LobattoGoldenRate, beta: f64) -> Self {
        let orbit = &path.orbit;
        Self {
            share: orbit.tau() / beta,
            hop: orbit.hop().to_vec(),
            turning: [orbit.turning_reactant(), orbit.turning_product()].map(<[f64]>::to_vec),
        }
    }

    /// This path with the change from `old` to `new`.
    fn moved(self, old: &Self, new: &Self) -> Self {
        let shift = |x: &[f64], old: &[f64], new: &[f64]| -> Vec<f64> {
            let change = new.iter().zip(old).map(|(new, old)| new - old);
            x.iter().zip(change).map(|(x, change)| x + change).collect()
        };
        let share = self.share + (new.share - old.share);
        Self {
            share: share.clamp(
                START_SHARE.min(self.share),
                (1.0 - START_SHARE).max(self.share),
            ),
            hop: shift(&self.hop, &old.hop, &new.hop),
            turning: [0, 1].map(|k| shift(&self.turning[k], &old.turning[k], &new.turning[k])),
        }
    }

    fn seed(self, beta: f64) -> LobattoGoldenSeed {
        let [reactant, product] = self.turning;
        LobattoGoldenSeed {
            // Not used, see `ReactantCheck::NoReactant`.
            reactant: self.hop.clone(),
            hop: self.hop,
            tau: beta * self.share,
            reactant_energy_override: Some(0.0),
            turning_reactant: Some(reactant),
            turning_product: Some(product),
        }
    }
}

impl<'a> Channel<'a> {
    fn new(
        molecule: &'a Molecule,
        kind: &'a EquivalentCrossings,
        rotation: Rotation,
    ) -> Result<Self, SiError> {
        let masses = coordinate_masses(&kind.masses);
        let split = RigidSplit::new(&molecule.crossing, &masses, true)?;
        let vibrations = masses.len() - split.modes;
        if vibrations != molecule.modes() {
            return Err(SiError::value(
                "the crossing point and the reactant minimum have different rigid motions",
            ));
        }
        let reduce = |state: &State| -> Result<Quadratic, SiError> {
            let slope = per_root_mass(&state.gradient, &masses);
            let columns = split.internal.columns().into_iter();
            Ok(Quadratic {
                energy: state.energy,
                gradient: columns
                    .map(|column| exact_dot_f64(&column.to_vec(), &slope))
                    .collect(),
                hessian: row_major(&split.reduce(&mass_weighted(&state.hessian, &masses)?)),
            })
        };
        let internal = [reduce(&molecule.crossed[0])?, reduce(&molecule.crossed[1])?];
        Ok(Self {
            molecule,
            kind,
            frame: Frame::new(&molecule.crossing, &masses, split.modes)?,
            masses,
            split,
            internal,
            rotation,
            last: RefCell::new(None),
            quadratic: RefCell::new(Vec::new()),
        })
    }

    /// Lowest vibrational levels of the reactant and the product, where they are known and
    /// can be above that of the reactant minimum, and the geometry of the product there. The
    /// minimum of an engine is the reactant.
    fn lowest_levels(&self, cost: &mut Cost) -> (Option<f64>, Option<(Vec<f64>, f64)>) {
        let level = |coordinates: Vec<f64>, energy: f64, hessian: &[f64]| {
            let shape = ReactantWell {
                coordinates: &coordinates,
                energy: 0.0,
                hessian,
                spin_degeneracy: 1.0,
            };
            let (partition, _) = reactant_partition(&shape, &self.masses, 1.0, 1.0, true).ok()?;
            let zero_point = 0.5 * exact_sum_f64(&partition.frequencies);
            Some((coordinates, energy + zero_point))
        };
        let Some(engines) = &self.molecule.engines else {
            let [reactant, product] = [0, 1].map(|state| {
                let (internal, energy) = self.internal[state].bottom()?;
                let place = self.geometry(&internal);
                let hessian = self
                    .turning(state)
                    .evaluate(&place, 1, place.len(), 2)
                    .hessian?;
                level(place, energy, &hessian)
            });
            return (reactant.map(|(_, level)| level), product);
        };
        let linear = self.split.modes == 5;
        let product = engines.product_well(&self.molecule.crossing, linear, cost);
        let product =
            product.and_then(|well| level(well.coordinates.clone(), well.energy, &well.hessian));
        (None, product)
    }

    /// A state to second order at the crossing point, on the molecule in space.
    fn turning(&self, state: usize) -> Turning<'_> {
        let State {
            energy,
            gradient,
            hessian,
        } = &self.molecule.crossed[state];
        Turning {
            frame: &self.frame,
            energy: *energy,
            gradient,
            hessian,
        }
    }

    /// Displacement of the atoms from the crossing point in Cartesian coordinates.
    fn displacement(&self, internal: &[f64]) -> Vec<f64> {
        let rows = self.split.internal.rows().into_iter();
        rows.zip(&self.masses)
            .map(|(row, mass)| exact_dot_f64(&row.to_vec(), internal) / mass.sqrt())
            .collect()
    }

    fn geometry(&self, internal: &[f64]) -> Vec<f64> {
        let moved = self.displacement(internal);
        let atoms = self.molecule.crossing.iter().zip(&moved);
        atoms.map(|(x, step)| x + step).collect()
    }

    /// Normal of the seam and the slopes of both states along it.
    fn normal(&self) -> (Vec<f64>, [f64; 2]) {
        let gradients = [0, 1].map(|state| &self.internal[state].gradient);
        let pairs = gradients[0].iter().zip(gradients[1]);
        let difference: Vec<f64> = pairs.map(|(r, p)| r - p).collect();
        let size = blue_norm2(&difference);
        let normal: Vec<f64> = difference.iter().map(|value| value / size).collect();
        let slopes = gradients.map(|gradient| exact_dot_f64(&normal, gradient));
        (normal, slopes)
    }

    /// `beta` of the path of two lines along the normal. The vibrations in the seam keep
    /// their zero-point energy.
    fn start_beta(&self, surface_energy: f64) -> Result<f64, SiError> {
        let (normal, slopes) = self.normal();
        let n = normal.len();
        let share = slopes[1] / (slopes[1] - slopes[0]);
        let mut seam: Vec<f64> = self.internal[0]
            .hessian
            .iter()
            .zip(&self.internal[1].hessian)
            .map(|(r, p)| share * r + (1.0 - share) * p)
            .collect();
        let along: Vec<f64> = seam
            .chunks_exact(n)
            .map(|row| exact_dot_f64(row, &normal))
            .collect();
        let both = exact_dot_f64(&along, &normal);
        for (i, row) in seam.chunks_exact_mut(n).enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value +=
                    both * normal[i] * normal[j] - along[i] * normal[j] - normal[i] * along[j];
            }
        }
        let curvatures = linalg::eigvalsh_values(&seam, n)?;
        let zero_point: f64 = curvatures.iter().map(|w| 0.5 * w.max(0.0).sqrt()).sum();
        let top = self.internal[0].energy + zero_point;
        Ok(CrossedLines::new(1.0, slopes)?.leading_beta(surface_energy - top))
    }

    /// Share of the thermal time on the reactant for these lines.
    fn reactant_share(&self) -> f64 {
        let (_, [reactant, product]) = self.normal();
        let share = product / (product - reactant);
        if share.is_finite() {
            share.clamp(START_SHARE, 1.0 - START_SHARE)
        } else {
            0.5
        }
    }

    /// The path on the quadratic surfaces in closed form, where they have one, as one in space.
    fn closed_start(&self, beta: f64) -> Option<Start> {
        Some(self.placed(closed_path(&self.internal, beta)?))
    }

    /// A hop at the crossing point and the turning points of the free fall from there.
    fn free_fall(&self, beta: f64) -> Start {
        let share = self.reactant_share();
        let turning = |state: &Quadratic, time: f64| -> Vec<f64> {
            let fall = -0.5 * (0.5 * time).powi(2);
            let step: Vec<f64> = state.gradient.iter().map(|g| fall * g).collect();
            let moved = self.displacement(&step);
            let farthest = distance(&moved, &vec![0.0; moved.len()]);
            let scale = (START_REACH / farthest).min(1.0);
            step.iter().map(|value| scale * value).collect()
        };
        let [reactant, product] = &self.internal;
        let points = [
            vec![0.0; self.internal[0].gradient.len()],
            turning(reactant, share * beta),
            turning(product, (1.0 - share) * beta),
        ];
        let [hop, reactant, product] = points;
        Start {
            share,
            hop,
            turning: [reactant, product],
        }
    }

    /// What the quadratic surfaces have at `beta`. It costs no gradients, and the path is the
    /// same at every coupling.
    ///
    /// Where a surface curves down, the search from the free fall can end on no path or on a
    /// wrong one. The check of the rate and the path on quadratic surfaces in space take the
    /// closed path, but an engine must not start from it, see [`Self::first_start`].
    fn quadratic_path(&self, beta: f64) -> QuadraticPath {
        let known = |paths: &Vec<(f64, QuadraticPath)>| {
            let mut paths = paths.iter();
            paths.find(|(own, _)| *own == beta).map(|own| own.1.clone())
        };
        if let Some(path) = known(&self.quadratic.borrow()) {
            return path;
        }
        let closed = closed_path(&self.internal, beta);
        let fallen = if closed.is_none() || self.molecule.engines.is_some() {
            let found = self.solve_quadratic(self.free_fall(beta), beta);
            found.ok().map(|path| Start::of_path(&path, beta))
        } else {
            None
        };
        let checked = closed.as_ref().or(fallen.as_ref());
        let path = QuadraticPath {
            product_time: checked.map(|path| beta * (1.0 - path.share)),
            start: if self.molecule.engines.is_some() {
                fallen
            } else {
                closed.or(fallen)
            },
        };
        self.quadratic.borrow_mut().push((beta, path.clone()));
        path
    }

    /// The path between the quadratic surfaces from which one in space starts.
    fn quadratic_start(&self, beta: f64) -> Option<Start> {
        Some(self.placed(self.quadratic_path(beta).start?))
    }

    /// A path in the internal coordinates of the crossing point as one in space.
    fn placed(&self, start: Start) -> Start {
        Start {
            share: start.share,
            hop: self.geometry(&start.hop),
            turning: start.turning.map(|point| self.geometry(&point)),
        }
    }

    /// First start of a path at `beta`.
    ///
    /// Two quadratic surfaces have their path in closed form. An engine's surface that curves
    /// down at the crossing point mostly flattens soon after, and its path has far more time
    /// there than the closed one. From that start the search can take thousands of Hessians or
    /// end on another path, so an engine starts from the free fall.
    fn first_start(&self, beta: f64) -> Start {
        self.quadratic_start(beta)
            .unwrap_or_else(|| self.placed(self.free_fall(beta)))
    }

    /// The last path, moved to `beta` as the one on the quadratic surfaces moves.
    fn next_start(&self, beta: f64) -> Option<Start> {
        let (before, last) = self.last.borrow().clone()?;
        if before == beta {
            return Some(last);
        }
        let paths = [before, beta].map(|beta| self.quadratic_start(beta));
        Some(match paths {
            [Some(old), Some(new)] => last.moved(&old, &new),
            _ => last,
        })
    }

    fn solve_quadratic(&self, start: Start, beta: f64) -> Result<LobattoGoldenRate, SiError> {
        let [reactant, product] = self.internal.clone();
        let masses = vec![1.0; reactant.gradient.len()];
        let mut pair = DiabaticPair::new(reactant, product, 1.0, 1.0, masses, beta)?;
        lobatto_golden_rule_rate(&mut pair, &start.seed(beta), &quadratic_options())
    }

    /// The path of a rate, on the surfaces of the molecule.
    fn search(
        &self,
        start: Start,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let masses = self.masses.clone();
        match &self.molecule.engines {
            Some(Engines { states, zero, .. }) => {
                let [reactant, product] = [0, 1].map(|state| EngineSide {
                    engine: &states[state],
                    zero: *zero,
                });
                let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
                lobatto_golden_rule_rate(&mut pair, &start.seed(beta), options)
            }
            None => {
                let [reactant, product] = [0, 1].map(|state| self.turning(state));
                let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
                self.frame.was_lost();
                let found = lobatto_golden_rule_rate(&mut pair, &start.seed(beta), options);
                found.map_err(|error| {
                    if self.frame.was_lost() {
                        SiError::runtime(format!(
                            "{error}. The search for the path came to atoms close to a line, where the \
                             quadratic surfaces of a bent molecule cannot be turned onto the \
                             crossing point"
                        ))
                    } else {
                        error
                    }
                })
            }
        }
    }

    /// [`Self::search`], whose path is a start for the next one.
    fn solve(
        &self,
        start: Start,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let found = self.search(start, beta, coupling, options)?;
        *self.last.borrow_mut() = Some((beta, Start::of_path(&found, beta)));
        Ok(found)
    }

    /// `ln` of the factor of the rigid motions that the flux of a path has. The molecule turns
    /// as the whole path, whose two ends can differ by a rotation.
    fn log_rigid(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        log_rigid_factor(path.dtn.rigid_modes, path.dtn.log_det_g_rigid_path, beta)
    }

    /// `ln` of the part of the rotation that the energy contains, for a molecule that turns as
    /// the whole path. Not a number where the path is no molecule.
    fn log_rotation(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        if self.rotation == Rotation::Without {
            return 0.0;
        }
        Rotor::of_inertia(&path.dtn.inertia_path)
            .and_then(|rotor| rotor.log_partition(self.rotation))
            .map_or(f64::NAN, |turning| turning(beta))
    }

    /// Largest distance of an atom of the path from its place in an image of the path. The
    /// images are those that leave the crossing point as it is.
    fn farthest_image(&self, path: &LobattoGoldenRate) -> f64 {
        let orbit = &path.orbit;
        let points = [
            orbit.hop(),
            orbit.turning_reactant(),
            orbit.turning_product(),
        ]
        .concat();
        let Molecule {
            elements, crossing, ..
        } = self.molecule;
        let masses = &self.kind.masses;
        rearrangements(elements, Some(masses), crossing)
            .iter()
            .filter(|operation| {
                let mut places = operation.places.iter().zip(masses);
                places.all(|(place, mass)| masses[*place] == *mass)
            })
            .map(|operation| distance(&operation.apply(&points, Some(masses)), &points))
            .fold(0.0, f64::max)
    }

    /// Refuses a path that is not as symmetric as its crossing point. It has an image with
    /// the same rate, which is not counted.
    fn require_symmetry(&self, path: &LobattoGoldenRate) -> Result<(), SiError> {
        let image = self.farthest_image(path);
        if image > TWO_PATHS {
            return Err(SiError::value(format!(
                "the path has left the symmetry of the crossing point: an atom is {image:.2} bohr \
                 from its image. The image is a second path, and the crossing point is not the start of either"
            )));
        }
        Ok(())
    }

    /// The correlation function of the quadratic surfaces in the internal coordinates of the
    /// crossing point, and the time on the product of the path between them.
    ///
    /// The path of the rate turns with the molecule, and the correlation function does not. So
    /// both the integral and its leading order come from this function and never from the path
    /// of the rate.
    fn correlation(&self, beta: f64) -> Option<(Correlation, f64)> {
        let product_time = self.quadratic_path(beta).product_time?;
        let [reactant, product] = &self.internal;
        let surfaces = [reactant, product].map(|surface| {
            let Quadratic {
                energy,
                gradient,
                hessian,
            } = surface;
            (*energy, &gradient[..], &hessian[..])
        });
        Some((Correlation::new(surfaces, beta).ok()?, product_time))
    }

    /// The part of a thermal rate from energies where the reactant has no states.
    ///
    /// On quadratic surfaces the mean energy of the rate is `-d ln(kZ) / d beta` and its variance
    /// the second derivative, which cost no gradients. With both, a normal distribution gives
    /// the part below the lowest level. A surface that has a lowest level itself makes the rate
    /// too large by no more than its distance from the one of the minimum. Where a path next to
    /// this one is missing, the energy of this one decides.
    fn excess(&self, path: &LobattoGoldenRate, beta: f64, coupling: f64) -> Excess {
        if self.molecule.engines.is_some() {
            return Self::excess_of_path(path, beta);
        }
        let below = -path.orbit.energy();
        let lowest = 0.5 * exact_sum_f64(&self.molecule.frequencies);
        let (own, _) = self.lowest_levels(&mut Cost::default());
        let depth = own.map_or(f64::INFINITY, |level| (beta * (lowest - level)).max(0.0));
        if depth == 0.0 {
            return Excess::Small(0.0);
        }
        // The differences need the elements of `path`, which can be finer than the first ones.
        let options = LobattoGoldenOptions {
            element_shares: Some(ElementLengths::of_path(&path.orbit).shares()),
            keep_coarse: true,
            ..self.options(beta)
        };
        // The inertia of the whole path is not a number on some paths, that at the hop always is.
        let internal = |path: &LobattoGoldenRate, beta: f64| {
            let gram = path.dtn.log_det_g_rigid_hop;
            path.log_rate_times_zr - log_rigid_factor(path.dtn.rigid_modes, gram, beta)
        };
        let start = Start::of_path(path, beta);
        let log = |step: f64| {
            let beta = beta * (1.0 + step);
            // The path at `beta` is a start too, but not a good one where it changes fast.
            let mut starts = self.closed_start(beta).into_iter().chain([start.clone()]);
            let path =
                starts.find_map(|start| self.search(start, beta, coupling, &options).ok())?;
            Some(internal(&path, beta))
        };
        let (Some(colder), Some(hotter)) = (log(MEAN_ENERGY_STEP), log(-MEAN_ENERGY_STEP)) else {
            return if depth.min(beta * below) > ln_certified(LARGEST_EXCESS) {
                Excess::PathBelowMinimum(below)
            } else if depth.is_finite() {
                Excess::Small(depth)
            } else {
                Excess::Unknown
            };
        };
        let slope = (colder - hotter) / (2.0 * MEAN_ENERGY_STEP);
        let middle = internal(path, beta);
        let curvature = exact_sum_f64(&[colder, hotter, -2.0 * middle]) / MEAN_ENERGY_STEP.powi(2);
        // In units of `k_B T`.
        let above = -slope - beta * lowest;
        if above < 0.0 && depth > ln_certified(LARGEST_EXCESS) {
            return Excess::BelowLevel(-above / beta);
        }
        let part_above = 0.5 * libm::erfc(-above / (2.0 * curvature.max(0.0)).sqrt());
        Excess::Small(depth.min(-ln_certified(part_above.max(f64::MIN_POSITIVE))))
    }

    /// [`Self::excess`] at a fixed energy. This one is above the lowest level, so quadratic
    /// surfaces have no other part.
    fn excess_at_energy(&self, path: &LobattoGoldenRate, beta: f64) -> Excess {
        if self.molecule.engines.is_some() {
            Self::excess_of_path(path, beta)
        } else {
            Excess::Small(0.0)
        }
    }

    /// The largest excess of a path on the surfaces of engines, whose mean energy would cost
    /// two more paths. From the energy `E < 0` of the path to the minimum, the logarithm of
    /// `N(E) exp(-beta E)` falls by at most `-beta E`.
    fn excess_of_path(path: &LobattoGoldenRate, beta: f64) -> Excess {
        let below = -path.orbit.energy();
        if beta * below > ln_certified(LARGEST_EXCESS) {
            Excess::LowerPoint(below)
        } else {
            Excess::Small((beta * below).max(0.0))
        }
    }

    /// Compares the instanton with the integral over the real time on the quadratic surfaces.
    fn check(&self, path: &LobattoGoldenRate, beta: f64) -> Check {
        let quadratic = self.correlation(beta);
        Check {
            quadratic: quadratic.map(|(correlation, time)| correlation.behaviour(time)),
            image: self.farthest_image(path),
        }
    }
}

impl ThermalPaths for Channel<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        let exact = LobattoGoldenOptions {
            free_cartesian: true,
            ..quadratic_options()
        };
        if self.molecule.engines.is_none() {
            return exact;
        }
        // A finer mesh only gets shorter elements, and the error of the gradient at a node is
        // proportional to the length of its element, so this holds on every mesh.
        let nodes = (exact.elements_reactant + exact.elements_product) as f64;
        LobattoGoldenOptions {
            extra_quad_nodes: 0,
            newton_tolerance: (GRADIENT_ERROR * beta / nodes).max(ENGINE_TOLERANCE),
            min_split: 1e-4,
            ..exact
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let last = self.next_start(beta);
        let first = || self.solve(self.first_start(beta), beta, coupling, options);
        let alone = last.is_none();
        let mut found = match last {
            Some(last) => self
                .solve(last, beta, coupling, options)
                .or_else(|_| first()),
            None => first(),
        };
        // A first path that is hard to find from the crossing point is close to one at a
        // higher temperature.
        if alone && found.is_err() {
            let hotter = |step: i32| beta / COOLING.powi(step);
            let warm = (1..=COOLING_STEPS).find(|step| {
                let start = self.first_start(hotter(*step));
                self.solve(start, hotter(*step), coupling, options).is_ok()
            });
            for step in (0..warm.unwrap_or(0)).rev() {
                let Some(last) = self.next_start(hotter(step)) else {
                    break;
                };
                found = self.solve(last, hotter(step), coupling, options);
                if found.is_err() {
                    break;
                }
            }
        }
        let found = found?;
        self.require_symmetry(&found)?;
        Ok(found)
    }

    fn log_internal_flux(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        path.log_rate_times_zr - self.log_rigid(path, beta) + self.log_rotation(path, beta)
    }

    fn log_time_factor(&self, _: &LobattoGoldenRate, beta: f64, _: f64) -> Option<f64> {
        let (correlation, time) = self.correlation(beta)?;
        Some(correlation.log_integral(time)? - correlation.log_leading(time)?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{input_range::require_warm, Model};
    use super::*;
    use crate::workflow::EngineEval;

    const LIGHT: f64 = 1.007_825_03;
    const HEAVY: f64 = 2.014_101_78;
    const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

    fn shipped(state: &str) -> SurfacePoint {
        let file = format!("testdata/model_pyramid_{state}.json");
        SurfacePoint::read(&Path::new(env!("CARGO_MANIFEST_DIR")).join(file)).unwrap()
    }

    /// Energy and gradient of the springs that the shipped files of the pyramid expand to
    /// second order.
    fn springs(x: &[f64], product: bool) -> (f64, Vec<f64>) {
        let stretch = if product { 0.36 } else { 0.0 };
        let mut energy = if product { 0.019_44 } else { 0.0 };
        let mut gradient = vec![0.0; x.len()];
        for (pair, (i, j)) in PAIRS.into_iter().enumerate() {
            let apart = [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]);
            let length = blue_norm2(&apart);
            let (constant, rest) = if pair < 3 { (0.3, 1.9) } else { (0.05, 3.1) };
            let mut slope = constant * (length - rest);
            energy += 0.5 * constant * (length - rest).powi(2);
            if pair == 0 {
                let step = length - rest - stretch;
                let pull = if product { -0.12 } else { 0.0 };
                energy += 0.5 * constant * (step * step - (length - rest).powi(2)) + pull * step;
                slope = constant * step + pull;
            }
            for (k, value) in apart.into_iter().enumerate() {
                gradient[3 * i + k] += slope * value / length;
                gradient[3 * j + k] -= slope * value / length;
            }
        }
        (energy, gradient)
    }

    fn pyramid(hydrogen: [f64; 3], engines: bool) -> Molecule {
        let [minimum, reactant, product] = ["minimum", "reactant", "product"].map(shipped);
        let engine = |product: bool| {
            let surface: EngineEval = Box::new(move |x: &[f64]| Ok(springs(x, product)));
            RefCell::new(RgpotGate::new(surface))
        };
        let engines = engines.then(|| Engines::new([engine(false), engine(true)], 0.0));
        let masses = [&[14.003_074], &hydrogen[..]].concat();
        let at_minimum = (
            minimum.elements.clone(),
            minimum.coordinates_bohr.clone(),
            State::of_point(minimum),
        );
        let at_crossing = (
            reactant.elements.clone(),
            reactant.coordinates_bohr.clone(),
            [reactant, product].map(State::of_point),
        );
        Molecule::new(&masses, at_minimum, at_crossing, engines).unwrap()
    }

    #[test]
    fn the_shipped_files_are_those_of_the_springs() {
        for (state, product) in [("minimum", false), ("reactant", false), ("product", true)] {
            let point = shipped(state);
            let (energy, gradient) = springs(&point.coordinates_bohr, product);
            assert!((energy - point.energy_hartree).abs() < 1e-11, "{state}");
            assert!(distance(&gradient, &point.gradient_hartree_bohr) < 1e-10);
            for (i, row) in point.hessian_hartree_bohr2.chunks(12).enumerate() {
                let slope = |sign: f64| {
                    let mut moved = point.coordinates_bohr.clone();
                    moved[i] += sign * 1e-4;
                    springs(&moved, product).1
                };
                let differences = slope(1.0).into_iter().zip(slope(-1.0));
                let expected: Vec<f64> = differences.map(|(a, b)| (a - b) / 2e-4).collect();
                assert!(distance(&expected, row) < 1e-7, "{state} {i}");
            }
        }
    }

    /// The path of the engines is free in space and has the rigid motions in its determinant.
    /// On the quadratic surfaces they are taken out before. Both agree while the path is short.
    #[test]
    fn a_path_in_space_has_the_rate_of_the_internal_one() {
        let hydrogen = [LIGHT, HEAVY, HEAVY];
        let [quadratic, engine] = [false, true].map(|engines| pyramid(hydrogen, engines));
        let mut last = f64::INFINITY;
        for (temperature, largest) in [(2_000.0, 0.03), (8_000.0, 0.01)] {
            let [a, b] = [&quadratic, &engine].map(|molecule| {
                let row = molecule.thermal_row(temperature, 1e-4);
                assert_eq!(row.status, "ok", "{:?}", row.refusal);
                (row.ln_rate.unwrap(), row.classical_rate_per_s.unwrap())
            });
            assert!((a.1 / b.1 - 1.0).abs() < 1e-12);
            let gap = (a.0 - b.0).abs();
            assert!(gap < largest && gap < last, "{temperature}: {gap:e}");
            last = gap;
        }
    }

    /// The pyramid with a state that curves down along its own force.
    fn steep_pyramid(state: usize, curvature: f64) -> Molecule {
        let mut molecule = pyramid([LIGHT; 3], false);
        let along = molecule.crossed[state].gradient.clone();
        curve_down(&mut molecule.crossed[state], &along, curvature);
        molecule
    }

    fn curve_down(state: &mut State, along: &[f64], curvature: f64) {
        let length = blue_norm2(along);
        for (row, a) in state.hessian.chunks_exact_mut(12).zip(along) {
            for (value, b) in row.iter_mut().zip(along) {
                *value -= curvature * a * b / (length * length);
            }
        }
    }

    /// The free fall leads the search to a wrong path here, or to none.
    #[test]
    fn a_product_that_curves_down_has_a_rate_far_below_the_crossing() {
        let molecule = steep_pyramid(1, 1.0);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let product = Principal::new(&channel.internal[1]).unwrap();
        assert!(product.curvatures[0] < 0.0);
        for temperature in [300.0, 200.0, 100.0, 60.0] {
            let beta = 1.0 / (KB_HARTREE * temperature);
            let start = closed_path(&channel.internal, beta).unwrap();
            let path = channel.solve_quadratic(start.clone(), beta);
            let path = Start::of_path(&path.unwrap(), beta);
            assert!((path.share - start.share).abs() < 1e-4, "{temperature}");
            assert!(distance(&path.hop, &start.hop) < 5e-3, "{temperature}");
            for (found, expected) in path.turning.iter().zip(&start.turning) {
                assert!(distance(found, expected) < 5e-3, "{temperature}");
            }
        }
        for energy in [3.0, 6.0, 9.0] {
            let row = molecule.energy_row(energy, None, 1e-4);
            assert_ne!(row.status, "refused", "{energy}: {:?}", row.refusal);
        }
    }

    /// The surface of the reactant goes on below its minimum, and the rate comes from there. At
    /// a high temperature it comes from the crossing point.
    #[test]
    fn a_rate_from_below_the_lowest_level_of_the_reactant_is_refused() {
        let molecule = steep_pyramid(0, 1.0);
        for temperature in [100.0, 150.0, 300.0] {
            let refusal = molecule.thermal_row(temperature, 1e-4).refusal.unwrap();
            assert_eq!(refusal.kind, "below-lowest-level", "{temperature}");
            assert!(refusal.reason.contains("Take a rate at a fixed energy"));
        }
        let row = molecule.thermal_row(3_000.0, 1e-4);
        assert_eq!(row.status, "ok", "{:?}", row.refusal);
    }

    /// The first elements are too long for a path at this temperature, so the two paths of the
    /// mean energy need those of the rate.
    #[test]
    fn a_cold_rate_has_a_mean_energy_on_its_own_elements() {
        let molecule = steep_pyramid(0, 0.1);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 15.0);
        let path = instanton(channel, beta, 1e-4).unwrap();
        let first = ElementLengths::of(&channel.options(beta)).count();
        assert!(ElementLengths::of_path(&path.orbit).count() > first);
        assert!(matches!(
            channel.excess(&path, beta, 1e-4),
            Excess::BelowLevel(_)
        ));
    }

    /// Close to the lowest temperature with a path, its energy falls without end, and there is
    /// no mean energy because the next path is missing.
    #[test]
    fn a_path_below_the_minimum_without_a_mean_energy_is_refused() {
        let mut molecule = steep_pyramid(1, 1.0);
        // The product curves down along the bond that it stretches, the reactant along the others.
        let atoms = &molecule.crossing;
        let mut bonds = vec![0.0; 12];
        for i in 6..12 {
            bonds[i] = atoms[i] - atoms[i % 3];
            bonds[i % 3] -= bonds[i];
        }
        curve_down(&mut molecule.crossed[0], &bonds, 0.6);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let has_path = |temperature: f64| {
            let beta = 1.0 / (KB_HARTREE * temperature);
            channel.closed_start(beta).is_some_and(|start| {
                channel
                    .search(start, beta, 1e-4, &channel.options(beta))
                    .is_ok()
            })
        };
        let (mut without, mut with) = (100.0, 200.0);
        assert!(!has_path(without));
        while !has_path(with) {
            (without, with) = (with, 1.5 * with);
            assert!(with < 1e6);
        }
        while with / without > 1.005 {
            let middle = 0.5 * (without + with);
            if has_path(middle) {
                with = middle;
            } else {
                without = middle;
            }
        }
        let refusal = molecule.thermal_row(with, 1e-4).refusal.unwrap();
        assert_eq!(refusal.kind, "below-minimum", "{with}: {}", refusal.reason);
    }

    /// A reactant whose surface at the crossing point has a lowest level of its own.
    fn shifted_pyramid(depth: f64) -> Molecule {
        let mut molecule = pyramid([LIGHT; 3], false);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let level = channel.lowest_levels(&mut Cost::default()).0.unwrap();
        let shift = level + depth - 0.5 * exact_sum_f64(&molecule.frequencies);
        for state in &mut molecule.crossed {
            state.energy -= shift;
        }
        molecule
    }

    /// In the cold the rate comes from the lowest level alone. Its mean energy is then the
    /// level itself, and errors far below `k_B T` put it on either side.
    #[test]
    fn a_rate_from_the_lowest_level_stays() {
        let temperature = 40.0;
        let thermal = KB_HARTREE * temperature;
        let excess = |depth: f64| {
            let molecule = shifted_pyramid(depth * thermal);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let beta = 1.0 / thermal;
            let path = instanton(channel, beta, 1e-4).unwrap();
            channel.excess(&path, beta, 1e-4)
        };
        for depth in [-1.0, -1e-9, 0.0, 1e-9, 1e-3, 0.5] {
            let Excess::Small(log) = excess(depth) else {
                panic!("{depth} is refused");
            };
            assert!(
                (0.0..=depth.max(0.0) + 1e-9).contains(&log),
                "{depth}: {log}"
            );
        }
        let Excess::BelowLevel(below) = excess(3.0) else {
            panic!("a level far below is not refused");
        };
        assert!((below / thermal - 3.0).abs() < 0.2, "{}", below / thermal);
    }

    #[test]
    fn a_rate_that_is_no_number_is_refused() {
        let molecule = pyramid([LIGHT; 3], false);
        let row = molecule.thermal_row(600.0, 1e200);
        assert_eq!(
            (row.status, row.rate_per_s, row.ln_rate),
            ("refused", None, None)
        );
        assert_eq!(row.refusal.unwrap().kind, "no-number");
        let row = molecule.energy_row(9.0, None, 1e200);
        assert_eq!(
            (row.status, row.rate_per_s, row.ln_error),
            ("refused", None, None)
        );
        assert_eq!(row.refusal.unwrap().kind, "no-number");
    }

    impl Molecule {
        fn engine_calls(&self) -> u64 {
            let states = &self.engines.as_ref().unwrap().states;
            states.iter().map(|state| state.borrow().calls()).sum()
        }
    }

    /// The pyramid of the springs with a product that curves down along the first bond, but
    /// only near the crossing point, as the surface of a real molecule does.
    fn flattening_pyramid(curvature: f64, width: f64) -> Molecule {
        let mut molecule = pyramid([LIGHT; 3], true);
        let crossing = molecule.crossing.clone();
        let bond = |x: &[f64]| {
            let apart = [0, 1, 2].map(|k| x[k] - x[3 + k]);
            let length = blue_norm2(&apart);
            (length, apart.map(|value| value / length))
        };
        let (length, along) = bond(&crossing);
        let along = [along, along.map(|value| -value)].concat();
        for (row, a) in molecule.crossed[1].hessian.chunks_exact_mut(12).zip(&along) {
            for (value, b) in row.iter_mut().zip(&along) {
                *value -= curvature * a * b;
            }
        }
        let surface: EngineEval = Box::new(move |x: &[f64]| {
            let (mut energy, mut gradient) = springs(x, true);
            let (now, along) = bond(x);
            let step = now - length;
            let flat = 1.0 / (1.0 + (step / width).powi(2));
            energy -= 0.5 * curvature * step * step * flat;
            for (k, a) in along.into_iter().enumerate() {
                let slope = -curvature * step * flat * flat * a;
                gradient[k] += slope;
                gradient[3 + k] -= slope;
            }
            Ok((energy, gradient))
        });
        let engines = molecule.engines.as_mut().unwrap();
        engines.states[1] = RefCell::new(RgpotGate::new(surface));
        molecule
    }

    #[test]
    fn a_product_that_flattens_soon_costs_few_calls_of_its_engine() {
        let molecule = flattening_pyramid(1.3, 0.1);
        let row = molecule.thermal_row(800.0, 1e-4);
        assert_eq!(row.status, "ok", "{:?}", row.refusal);
        // A search from the closed path of the quadratic surfaces takes 263 000 calls.
        assert!(
            molecule.engine_calls() < 40_000,
            "{}",
            molecule.engine_calls()
        );
    }

    #[test]
    fn the_closed_path_has_the_rate_of_the_free_fall_where_both_have_one() {
        let molecule = pyramid([LIGHT; 3], false);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let starts = [
            closed_path(&channel.internal, beta).unwrap(),
            channel.free_fall(beta),
        ];
        let [closed, fallen] =
            starts.map(|start| channel.solve_quadratic(start, beta).unwrap().log_rate);
        assert!((closed - fallen).abs() < 1e-10, "{closed} and {fallen}");
    }

    /// The search from the free fall ends on no path at a curvature of 1.3 and on a wrong one
    /// at 1.6. With engines the check still has to know the path.
    #[test]
    fn the_check_of_an_engine_takes_the_closed_path_where_the_free_fall_misses_it() {
        let beta = 1.0 / (KB_HARTREE * 300.0);
        for (curvature, falls_on_a_path) in [(0.3, true), (1.3, false), (1.6, true)] {
            let molecule = steep_pyramid(1, curvature);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let closed = closed_path(&channel.internal, beta).unwrap();
            let fine = LobattoGoldenOptions {
                elements_reactant: 5,
                elements_product: 5,
                ..quadratic_options()
            };
            let [reactant, product] = channel.internal.clone();
            let masses = vec![1.0; reactant.gradient.len()];
            let mut pair = DiabaticPair::new(reactant, product, 1.0, 1.0, masses, beta).unwrap();
            let expected = lobatto_golden_rule_rate(&mut pair, &closed.seed(beta), &fine).unwrap();
            let fallen = channel.solve_quadratic(channel.free_fall(beta), beta);
            assert_eq!(fallen.is_ok(), falls_on_a_path, "{curvature}");
            let (correlation, time) = channel.correlation(beta).unwrap();
            let off = correlation.log_leading(time).unwrap() - expected.log_rate_times_zr;
            assert!(off.abs() < 1e-8, "{curvature}: {off}");
            let off = (time - beta + expected.orbit.tau()) / beta;
            assert!(off.abs() < 1e-6, "{curvature}: {off}");
        }
    }

    /// The moments are the second derivatives of the action of a separate closed path by the
    /// turn between its two ends, in the units of the masses and in bohr. Those of the hop are
    /// up to 8 % larger.
    #[test]
    fn a_path_turns_with_the_moment_of_inertia_of_all_of_it() {
        let molecule = pyramid([LIGHT; 3], false);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 295.0);
        let path = instanton(channel, beta, 1e-4).unwrap();
        let moments = linalg::eigvalsh_values(&path.dtn.inertia_path, 3).unwrap();
        for (moment, expected) in moments.iter().zip([6.4781, 6.5282, 9.5911]) {
            let moment = moment / AMU_TO_AU;
            assert!((moment - expected).abs() < 2e-3, "{moment} {expected}");
        }
        let off = path.dtn.log_det_g_rigid_path - path.dtn.log_det_g_rigid_hop;
        assert!((0.5 * off + 0.085).abs() < 1e-3, "{off}");
        // The mass of the path is that of the hop, so only the turns differ.
        let turning = |rotor: Rotor| rotor.log_partition(Rotation::Whole).unwrap()(beta);
        let whole = turning(Rotor::of_inertia(&path.dtn.inertia_path).unwrap());
        let hop = turning(Rotor::of_atoms(path.orbit.hop(), &channel.masses).unwrap());
        assert!(
            (0.5 * off - (whole - hop)).abs() < 1e-9,
            "{off} {whole} {hop}"
        );
    }

    /// Two elements on each surface do not resolve the path of the quadratic surfaces in the
    /// cold, where the factor no longer changes.
    #[test]
    fn a_cold_engine_has_the_check_of_a_fine_mesh() {
        let molecule = pyramid([LIGHT; 3], true);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let factor = |kelvin: f64| {
            let (correlation, time) = channel.correlation(1.0 / (KB_HARTREE * kelvin)).unwrap();
            correlation
                .behaviour(time)
                .unwrap()
                .log_factor()
                .unwrap()
                .exp()
        };
        let warm = factor(40.0);
        for kelvin in [20.0, 15.0, 10.0] {
            let cold = factor(kelvin);
            assert!((cold - warm).abs() < 0.02, "{kelvin}: {cold} and {warm}");
        }
    }

    /// The pyramid with engines that have the energy of the quadratic files, as a function of
    /// the atoms in space.
    fn turning_engines(hydrogen: [f64; 3]) -> Molecule {
        let mut molecule = pyramid(hydrogen, true);
        let masses = coordinate_masses(&molecule.masses_amu);
        let states = [0, 1].map(|state| {
            let frame = Frame::new(&molecule.crossing, &masses, 6).unwrap();
            let state = &molecule.crossed[state];
            let (energy, gradient, hessian) =
                (state.energy, state.gradient.clone(), state.hessian.clone());
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let mut surface = Turning {
                    frame: &frame,
                    energy,
                    gradient: &gradient,
                    hessian: &hessian,
                };
                let found = surface.evaluate(x, 1, x.len(), 1);
                Ok((found.energy[0], found.gradient.unwrap()))
            });
            RefCell::new(RgpotGate::new(surface))
        });
        molecule.engines = Some(Engines::new(states, 0.0));
        molecule
    }

    /// The rate turns with the molecule in both. The factor compares two numbers in fixed
    /// directions, and would be wrong with one of each kind.
    #[test]
    fn quadratic_files_have_the_rate_and_the_factor_of_an_engine_with_their_energy() {
        let files = pyramid([LIGHT; 3], false);
        let engines = turning_engines([LIGHT; 3]);
        for kelvin in [295.0, 100.0] {
            let beta = 1.0 / (KB_HARTREE * kelvin);
            let [a, b] = [&files, &engines].map(|molecule| {
                let channel = &molecule.channels(Rotation::Without).unwrap()[0];
                let path = instanton(channel, beta, 1e-4).unwrap();
                let factor = channel.log_time_factor(&path, beta, 1e-4).unwrap();
                (path.log_rate_times_zr, factor)
            });
            assert!((a.0 - b.0).abs() < 1e-4, "{kelvin}: {} {}", a.0, b.0);
            assert_eq!(a.1, b.1, "{kelvin}");

            let channel = &files.channels(Rotation::Without).unwrap()[0];
            let closed = closed_path(&channel.internal, beta).unwrap();
            let fixed = channel.solve_quadratic(closed, beta).unwrap();
            let (correlation, time) = channel.correlation(beta).unwrap();
            let expected = correlation.log_integral(time).unwrap() - fixed.log_rate_times_zr;
            assert!(
                (a.1 - expected).abs() < 1e-4,
                "{kelvin}: {} {expected}",
                a.1
            );
        }
    }

    /// Both quadratic surfaces curve down here, too much for a path as long as the thermal
    /// time. Those of the engines do not.
    #[test]
    fn a_rate_of_an_engine_without_a_check_says_so() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let steep = steep_pyramid(1, 1.6).crossed[1].hessian.clone();
        for state in &mut molecule.crossed {
            state.hessian.clone_from(&steep);
        }
        let row = molecule.thermal_row(300.0, 1e-4);
        assert!(row.rate_per_s.is_some(), "{:?}", row.refusal);
        assert!(row.correlation_return.is_none());
        let warning = row.warning.unwrap();
        assert!(warning.contains("is not checked"), "{warning}");
    }

    /// Both ways round last at most half a period of the direction that curves down.
    #[test]
    fn two_surfaces_that_curve_down_have_no_closed_path_for_a_long_time() {
        let surface = |slope: f64| Quadratic {
            energy: 0.0,
            gradient: vec![slope, 0.0],
            hessian: vec![-1e-4, 0.0, 0.0, 1e-4],
        };
        let surfaces = [surface(1e-3), surface(-1e-3)];
        assert!(closed_path(&surfaces, 2.1 * PI / 1e-2).is_none());
    }

    #[test]
    fn a_path_in_space_has_a_rate_at_a_fixed_energy() {
        let [quadratic, engine] =
            [false, true].map(|engines| pyramid([LIGHT; 3], engines).energy_row(9.0, None, 1e-4));
        let [a, b] = [&quadratic, &engine].map(|row| {
            assert_ne!(row.status, "refused", "{:?}", row.refusal);
            row.ln_cumulative_probability.unwrap()
        });
        assert!((a - b).abs() < 0.1, "{a} and {b}");
        assert_eq!(
            quadratic.reactant_states_per_kcal_mol,
            engine.reactant_states_per_kcal_mol
        );
    }

    #[test]
    fn an_energy_below_the_lowest_level_of_a_quadratic_surface_needs_no_path() {
        let molecule = pyramid([LIGHT; 3], false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let (reactant, product) = channels[0].lowest_levels(&mut Cost::default());
        let level = (reactant.unwrap() - zero_point) / KCAL_MOL;
        assert!(product.unwrap().1 < reactant.unwrap());
        let row = molecule.energy_row(level - 0.01, None, 1e-4);
        let refusal = row.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("reactant"), "{}", refusal.reason);
        assert_eq!((row.thermal_paths, row.gradients), (0, 0));
        assert_ne!(
            molecule.energy_row(level + 1.0, None, 1e-4).status,
            "refused"
        );
    }

    /// The lengths of the six springs are free of each other, so the product relaxes to the
    /// energy of the one that is pulled.
    #[test]
    fn an_energy_below_the_lowest_level_of_a_product_engine_needs_no_path() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let raised: EngineEval = Box::new(|x: &[f64]| {
            let (energy, gradient) = springs(x, true);
            Ok((energy + 0.01, gradient))
        });
        let engines = molecule.engines.as_mut().unwrap();
        engines.states[1] = RefCell::new(RgpotGate::new(raised));
        let row = molecule.energy_row(1.0, None, 1e-4);
        let refusal = row.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("product"), "{}", refusal.reason);
        assert_eq!((row.thermal_paths, row.hessians), (0, 1));
        assert!((1..200).contains(&row.gradients), "{}", row.gradients);
        // The product is relaxed once.
        assert_eq!(molecule.energy_row(1.0, None, 1e-4).gradients, 0);
        let well = molecule.engines.as_ref().unwrap().product.get().unwrap();
        let bottom = 0.019_44 - 0.12 * 0.12 / (2.0 * 0.3) + 0.01;
        let found = well.as_ref().unwrap().energy;
        assert!((found - bottom).abs() < 1e-8, "{found} {bottom}");
    }

    /// Two atoms with a harmonic bond, and a product with a slope of the bond and a curvature
    /// that lets it fall apart. Lengths, slopes and curvatures count in the units of the
    /// oscillator with the quantum `omega`.
    fn two_atoms(omega: f64, crossing: f64, slope: f64, curvature: f64) -> Molecule {
        let masses = [LIGHT, 78.918_337_6];
        let reduced = masses[0] * masses[1] / (masses[0] + masses[1]) * AMU_TO_AU;
        let length = 1.0 / (reduced * omega).sqrt();
        let along = |bond: f64| vec![0.0, 0.0, 0.0, 0.0, 0.0, bond];
        let state = |bond: f64, energy: f64, slope: f64, curvature: f64| {
            let (slope, curvature) = (slope * omega / length, curvature * omega / length.powi(2));
            let mut hessian = vec![0.0; 36];
            for (axis, value) in [slope / bond, slope / bond, curvature]
                .into_iter()
                .enumerate()
            {
                for (i, j, sign) in [(0, 0, 1.0), (3, 3, 1.0), (0, 3, -1.0), (3, 0, -1.0)] {
                    hessian[(i + axis) * 6 + j + axis] = sign * value;
                }
            }
            State {
                energy: energy * omega,
                gradient: vec![0.0, 0.0, -slope, 0.0, 0.0, slope],
                hessian,
            }
        };
        let (rest, height) = (2.7, 0.5 * crossing * crossing);
        let bond = rest + crossing * length;
        let elements = || vec!["H".to_string(), "Br".to_string()];
        let crossed = [
            state(bond, height, crossing, 1.0),
            state(bond, height, -slope, curvature),
        ];
        let minimum = (elements(), along(rest), state(rest, 0.0, 0.0, 1.0));
        Molecule::new(&masses, minimum, (elements(), along(bond), crossed), None).unwrap()
    }

    /// Each level of the bond has an exact rate, from the overlap of its wave function with
    /// that of the product at its energy. The values are for one quantum as the unit of
    /// energy and of the coupling, and come from an independent program.
    #[test]
    fn the_exact_rate_of_a_level_is_inside_the_error() {
        let exact = [
            1.834_94e-8,
            2.370_91e-6,
            1.467_20e-4,
            4.510_52e-3,
            6.447_66e-2,
        ];
        let omega = 2000.0 * INVERSE_CM;
        let molecule = two_atoms(omega, 3.5, 2.0, -0.3);
        for (level, exact) in (1..).zip(exact) {
            let row = molecule.energy_row(level as f64 * omega / KCAL_MOL, None, 1e-3 * omega);
            assert_eq!(row.status, "ok", "{row:?}");
            let exact = exact * 1e-6 * omega / AU_TIME_S;
            let distance = (exact / row.rate_per_s.unwrap()).ln();
            let error = row.ln_error.unwrap();
            assert!(distance.abs() < error, "{level}: {distance} {error}");
            assert!(level == 1 || error < 0.08, "{level}: {error}");
            // The moment of inertia is that of the whole path. With that of the hop, where the
            // bond is longest, 0.006 to 0.033 are left.
            if (2..5).contains(&level) {
                let left = distance - row.time_integral_factor.unwrap().ln();
                assert!(left.abs() < 4e-3, "{level}: {left}");
            }
        }
    }

    /// Without a minimum of the product no energy is too low for it.
    #[test]
    fn a_product_that_falls_apart_has_no_lowest_level() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let apart: EngineEval = Box::new(|x: &[f64]| {
            let mut gradient = vec![0.0; x.len()];
            gradient[3] = -0.05;
            gradient[0] = 0.05;
            Ok((0.05 * (x[0] - x[3]), gradient))
        });
        let engines = molecule.engines.as_mut().unwrap();
        engines.states[1] = RefCell::new(RgpotGate::new(apart));
        let channels = molecule.channels(Rotation::Without).unwrap();
        let levels = channels[0].lowest_levels(&mut Cost::default());
        assert_eq!(levels, (None, None));
    }

    /// One displaced gradient in about a hundred is that of another electronic state.
    #[test]
    fn a_path_survives_an_engine_that_changes_its_state_now_and_then() {
        let smooth = pyramid([LIGHT; 3], true).thermal_row(400.0, 1e-4);
        let mut molecule = pyramid([LIGHT; 3], true);
        let changed = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = std::sync::Arc::clone(&changed);
        let (mut calls, mut last) = (0_usize, vec![0.0_f64; 12]);
        let jumping: EngineEval = Box::new(move |x: &[f64]| {
            let (energy, mut gradient) = springs(x, true);
            let displaced = x.iter().zip(&last).all(|(a, b)| (a - b).abs() < 0.011);
            last.copy_from_slice(x);
            calls += 1;
            if displaced && calls % 97 == 0 {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                gradient[3] += 0.2;
                gradient[0] -= 0.2;
            }
            Ok((energy, gradient))
        });
        let engines = molecule.engines.as_mut().unwrap();
        engines.states[1] = RefCell::new(RgpotGate::new(jumping));
        let row = molecule.thermal_row(400.0, 1e-4);
        assert!(changed.load(std::sync::atomic::Ordering::Relaxed) > 5);
        let (jumped, smooth) = (row.ln_rate.unwrap(), smooth.ln_rate.unwrap());
        assert!((jumped - smooth).abs() < 1e-5, "{jumped} {smooth}");
    }

    /// With one deuterium the two kinds of crossing have different quadratic products. Only
    /// that of the deuterium that leaves has a lowest level.
    #[test]
    fn a_crossing_with_a_closed_product_adds_nothing() {
        let mut molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let level = {
            let channels = molecule.channels(Rotation::Without).unwrap();
            let levels = |i: usize| channels[i].lowest_levels(&mut Cost::default());
            assert_eq!(levels(1).1, None);
            levels(0).1.unwrap().1 - zero_point
        };
        molecule.crossed[1].energy += 5.3 * KCAL_MOL - level;
        let row = molecule.energy_row(5.0, None, 1e-4);
        let [closed, open] = <[_; 2]>::try_from(row.channels.unwrap()).unwrap();
        let refusal = closed.refusal.unwrap();
        assert!(refusal.reason.contains("product"), "{}", refusal.reason);
        assert_eq!((row.status, closed.rate_per_s), ("ok", None));
        let (rate, only) = (row.rate_per_s.unwrap(), open.rate_per_s.unwrap());
        assert!((rate / only - 1.0).abs() < 1e-12, "{rate} {only}");
    }

    /// The quadratic surfaces of an engine are those of the files, so both have one return.
    #[test]
    fn a_rate_whose_correlation_function_comes_back_has_a_warning() {
        let [cold, engine] =
            [false, true].map(|engines| pyramid([LIGHT; 3], engines).thermal_row(600.0, 1e-4));
        for row in [&cold, &engine] {
            assert_eq!(row.status, "ok");
            assert!(row.correlation_return.unwrap() > 0.9);
            let warning = row.warning.as_ref().unwrap();
            assert!(warning.contains("99 % of the correlation"), "{warning}");
        }
        let energy = pyramid([LIGHT; 3], false).energy_row(4.0, None, 1e-4);
        assert!(energy.warning.unwrap().contains("comes back"));
        let hot = pyramid([LIGHT; 3], false).thermal_row(8_000.0, 1e-4);
        assert!(hot.correlation_return.unwrap() < DOUBTFUL_RETURN);
        assert_eq!(hot.warning, None);
    }

    /// Far below the crossover the integral over the time is a quarter smaller than its leading
    /// order.
    #[test]
    fn a_rate_far_from_its_integral_over_the_time_has_a_warning() {
        let row = pyramid([LIGHT; 3], false).thermal_row(100.0, 1e-4);
        let warning = row.warning.unwrap();
        assert!(warning.contains("0.75 times the rate"), "{warning}");
    }

    #[test]
    fn an_image_that_can_be_a_second_crossing_has_a_warning() {
        let mut molecule = pyramid([LIGHT; 3], false);
        assert_eq!(molecule.crossings.undecided_image, None);
        molecule.crossings.undecided_image = Some(0.15);
        let warning = molecule.thermal_row(8_000.0, 1e-4).warning.unwrap();
        assert!(warning.contains("crossing point is 0.15 bohr"), "{warning}");
        assert!(warning.contains("twice"), "{warning}");
        let both = molecule.thermal_row(600.0, 1e-4).warning.unwrap();
        assert!(both.contains("comes back"), "{both}");
        assert!(both.contains("; an image of the crossing point"), "{both}");
    }

    #[test]
    fn a_minimum_that_may_not_be_symmetric_has_a_warning() {
        let row = |stretch: f64| {
            let mut minimum = shipped("minimum");
            minimum.coordinates_bohr[3] += stretch;
            let [reactant, product] = ["reactant", "product"].map(shipped);
            let at_minimum = (
                minimum.elements.clone(),
                minimum.coordinates_bohr.clone(),
                State::of_point(minimum),
            );
            let at_crossing = (
                reactant.elements.clone(),
                reactant.coordinates_bohr.clone(),
                [reactant, product].map(State::of_point),
            );
            let masses = [14.003_074, LIGHT, LIGHT, LIGHT];
            let molecule = Molecule::new(&masses, at_minimum, at_crossing, None).unwrap();
            let count = molecule.crossings.kinds[0].count;
            (count, molecule.thermal_row(8_000.0, 1e-4).warning)
        };
        assert_eq!(row(0.0), (3, None));
        let (count, warning) = row(0.05);
        let warning = warning.unwrap();
        assert_eq!(count, 3);
        assert!(warning.contains("an image of the minimum is"), "{warning}");
        assert!(warning.contains("up to 3 times too large"), "{warning}");
        assert_eq!(row(0.1), (1, None));
    }

    /// The return is that of one kind of crossing, and the missing integral that of the other.
    #[test]
    fn a_missing_integral_has_a_warning_beside_another_channel_that_returns() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let solve = |channel: &Channel<'_>| {
            let path = instanton(channel, beta, 1e-4).unwrap();
            Ok(Solved {
                log: 0.0,
                error: None,
                beta,
                next_order: None,
                remainder: 0.0,
                log_time_factor: None,
                check: channel.check(&path, beta),
                excess: Excess::Small(0.0),
                path,
            })
        };
        let mut solved: Vec<Result<Solved, NoResult>> = channels.iter().map(solve).collect();
        let quadratic = solved[1].as_mut().ok().unwrap().check.quadratic.as_mut();
        let behaviour = quadratic.unwrap().as_mut().unwrap();
        (behaviour.returned, behaviour.log_integral) = (None, None);
        let warning = molecule.warning(&Ok(solved)).unwrap();
        assert!(warning.contains("comes back"), "{warning}");
        assert!(warning.contains("not known in full"), "{warning}");
    }

    /// The product holds the first hydrogen with a stiff spring. The file has the deuterium
    /// there, and the other kind of crossing a light one, whose vibration is faster by the
    /// square root of two.
    #[test]
    fn a_temperature_has_to_suit_every_kind_of_crossing() {
        let mut molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let hessian = &mut molecule.crossed[1].hessian;
        for i in 3..6 {
            hessian[i * 12 + i] += 1e3;
        }
        let model = Model::Molecule(Box::new(molecule));
        let error = require_warm(&[6.5], &model).unwrap_err().to_string();
        assert!(error.contains("at least 7.7"), "{error}");
        require_warm(&[8.0], &model).unwrap();
    }

    #[test]
    fn a_failure_of_an_engine_reaches_the_row() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let broken: EngineEval =
            Box::new(|_: &[f64]| Err(SiError::runtime("the engine did not converge")));
        if let Some(engines) = &mut molecule.engines {
            engines.states[1] = RefCell::new(RgpotGate::new(broken));
        }
        let row = molecule.thermal_row(2_000.0, 1e-4);
        assert_eq!(row.status, "refused");
        let refusal = row.refusal.unwrap();
        assert!(
            refusal.reason.contains("did not converge"),
            "{}",
            refusal.reason
        );
    }

    /// The rows with the whole rotation give the rate at a temperature again:
    /// `k Z = int N(E) exp(-beta E) dE / 2 pi`.
    #[test]
    fn the_rows_with_the_rotation_average_to_the_thermal_rate() {
        let temperature = 1500.0;
        let beta = 1.0 / (KB_HARTREE * temperature);
        let molecule = pyramid([LIGHT, HEAVY, HEAVY], false).rotating(true);
        let step = 4.0;
        let (mut flux, mut states) = (0.0, 0.0);
        for j in 0..30 {
            // The instanton starts at the lowest level of the quadratic reactant.
            let energy = 1.0 + step * j as f64;
            let row = molecule.energy_row(energy, None, 1e-4);
            let weight = (-beta * energy * KCAL_MOL).exp();
            let turning =
                Rotor::of_atoms(&molecule.minimum, &coordinate_masses(&molecule.masses_amu))
                    .unwrap()
                    .log_partition(Rotation::Whole)
                    .unwrap();
            let density = thermal_density(molecule.modes(), energy * KCAL_MOL, &|beta| {
                log_vibrational_partition(&molecule.frequencies, beta) + turning(beta)
            });
            flux += weight * row.cumulative_probability.unwrap_or(0.0);
            states += weight * density.unwrap().log.exp();
        }
        let average = flux / states / (2.0 * PI * AU_TIME_S);
        let thermal = molecule.thermal_row(temperature, 1e-4).rate_per_s.unwrap();
        assert!(
            (average / thermal - 1.0).abs() < 0.03,
            "{average:e} {thermal:e}"
        );
    }

    /// One angular momentum takes its energy out on both sides.
    #[test]
    fn an_angular_momentum_changes_the_rate_at_one_energy() {
        let molecule = pyramid([LIGHT; 3], false);
        let still = molecule.energy_row(9.0, None, 1e-4);
        let rate = |momentum| {
            let row = molecule.energy_row(9.0, Some(momentum), 1e-4);
            assert_ne!(row.status, "refused", "{:?}", row.refusal);
            row.rate_per_s.unwrap()
        };
        assert!((rate(0) / still.rate_per_s.unwrap() - 1.0).abs() < 1e-9);
        assert!(rate(12) < rate(6) && rate(6) < rate(0));
        let refused = molecule.energy_row(1.0, Some(40), 1e-4).refusal.unwrap();
        assert!(refused.reason.contains("angular momentum"), "{refused:?}");
    }

    /// The lowest level of the quadratic reactant has its vibrations and its rotation.
    #[test]
    fn an_angular_momentum_raises_the_lowest_level_of_a_quadratic_surface() {
        let molecule = pyramid([LIGHT; 3], false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let (reactant, _) = channels[0].lowest_levels(&mut Cost::default());
        let vibrational = reactant.unwrap() - zero_point;
        let rotor =
            Rotor::of_atoms(&molecule.minimum, &coordinate_masses(&molecule.masses_amu)).unwrap();
        let rotational = rotor.lowest_level(Rotation::Momentum(12)).unwrap();
        assert!(vibrational > 0.0 && rotational > 0.0);
        let row = |energy: f64| molecule.energy_row(energy / KCAL_MOL, Some(12), 1e-4);
        let between = row(vibrational.max(rotational) + 0.5 * vibrational.min(rotational));
        assert_eq!((between.thermal_paths, between.gradients), (0, 0));
        let refusal = between.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("angular momentum"), "{refusal:?}");
        assert_ne!(
            row(vibrational + rotational + 2.0 * KCAL_MOL).status,
            "refused"
        );
    }

    /// The product keeps the angular momentum, so its lowest level has its own rotation too.
    #[test]
    fn an_angular_momentum_raises_the_lowest_level_of_the_product() {
        for engines in [false, true] {
            let mut molecule = pyramid([LIGHT; 3], engines);
            let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
            let lift = 0.016;
            if let Some(engines) = &mut molecule.engines {
                let raised: EngineEval = Box::new(move |x: &[f64]| {
                    let (energy, gradient) = springs(x, true);
                    Ok((energy + lift, gradient))
                });
                engines.states[1] = RefCell::new(RgpotGate::new(raised));
            } else {
                molecule.crossed[1].energy += lift;
            }
            let (vibrational, rotational) = {
                let channels = molecule.channels(Rotation::Without).unwrap();
                let (_, product) = channels[0].lowest_levels(&mut Cost::default());
                let (geometry, level) = product.unwrap();
                let rotor = Rotor::of_atoms(&geometry, &channels[0].masses).unwrap();
                let rotational = rotor.lowest_level(Rotation::Momentum(12)).unwrap();
                (level - zero_point, rotational)
            };
            let between = (vibrational + 0.9 * rotational) / KCAL_MOL;
            let closed = molecule.energy_row(between, Some(12), 1e-4);
            assert_eq!(closed.thermal_paths, 0);
            let reason = closed.refusal.unwrap().reason;
            let level = (vibrational + rotational) / KCAL_MOL;
            let level = format!("angular momentum is at {level:.2} kcal/mol");
            assert!(reason.contains("the product has no state"), "{reason}");
            assert!(reason.contains(&level), "{reason}, not {level}");
        }
    }
}
