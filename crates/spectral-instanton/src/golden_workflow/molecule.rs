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

use super::correlation::{without_free_bends, Correlation};
use super::fixed_energy::{
    descends, flux, log_rate, require_bound_energy, require_level, vibrational_density, Cost,
    Density, EnergyRecord, NoResult,
};
use super::{
    instanton, is_normal, joined, start_share, GoldenRecord, ThermalPaths, INVERSE_CM,
    FAR_FROM_EXACT, INVERTED_SHARE, KCAL_MOL, START_SHARE,
};
use crate::climb::relax_minimum;
use crate::crossed_lines::CrossedLines;
use crate::dft::{AMU_TO_AU, AU_TIME_S};
use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::nonadiabatic_lobatto::{
    height_of_minimum, lobatto_golden_rule_rate, log_rigid_factor, mass_weighted, minimum_offset,
    na_tst_and_wc_rate, per_root_mass, reactant_partition, row_major, CrossingPoint,
    LobattoGoldenOptions, LobattoGoldenRate, LobattoGoldenSeed, NaTstWcRate, ReactantCheck,
    ReactantWell, RigidSplit,
};
use crate::pes::{Pes, PesDeriv};
use crate::rearrangements::{
    distance, equivalent_crossings, rearrangements, undecided_image, EquivalentCrossings,
};
use crate::spectral::ExternalMotion;
use crate::units::KB_HARTREE;
use crate::RgpotGate;
use crate::workflow::{
    engine_gate, read_xyz, refusal_kind, resolve_path, EngineGate, Refusal, FOUR_CALL_STEP_BOHR,
};

/// Error of a gradient of an engine that a path has to live with, in hartree/bohr.
const GRADIENT_ERROR: f64 = 3e-6;
/// Smallest tolerance of a path on surfaces of an engine.
const ENGINE_TOLERANCE: f64 = 2e-4;
/// Largest displacement of an atom between the hop and a turning point at the start, in bohr.
const START_REACH: f64 = 0.5;
/// Distance of an atom from its mirror image where a path and the image are two, in bohr.
const TWO_PATHS: f64 = 0.2;
/// The same distance from which the image can already be a path of its own.
const DOUBTFUL_PATHS: f64 = 0.1;
/// Return of the correlation function from which a rate has a warning.
const DOUBTFUL_RETURN: f64 = 0.05;
/// Largest step of an atom that takes a product from a saddle, in bohr.
const PUSH: f64 = 0.2;
/// Saddles that a product can leave on its way to a minimum.
const PUSHES: usize = 3;
/// A product whose softest vibration has a lower wavenumber is in pieces, in cm^-1.
const SOFTEST_WELL: f64 = 20.0;
/// Geometries at which the engines are asked whether they have a second crossing too.
const GAPS: usize = 8;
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
        /// XYZ file of the minimum of the reactant.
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
        let point: Self = serde_json::from_str(&text)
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
    fn value(&self, x: &[f64]) -> f64 {
        let force: Vec<f64> = self
            .hessian
            .chunks_exact(x.len())
            .map(|row| exact_dot_f64(row, x))
            .collect();
        exact_sum_f64(&[
            self.energy,
            exact_dot_f64(&self.gradient, x),
            0.5 * exact_dot_f64(&force, x),
        ])
    }

    /// Lowest vibrational level, or `None` when the surface has no minimum.
    fn lowest_level(&self) -> Option<f64> {
        let n = self.gradient.len();
        let curvatures = linalg::eigvalsh_values(&self.hessian, n).ok()?;
        if !curvatures.iter().all(|curvature| *curvature > 0.0) {
            return None;
        }
        let shift = linalg::solve(&self.hessian, n, &self.gradient).ok()?;
        let frequencies: Vec<f64> = curvatures.iter().map(|value| value.sqrt()).collect();
        Some(exact_sum_f64(&[
            self.energy,
            -0.5 * exact_dot_f64(&self.gradient, &shift),
            0.5 * exact_sum_f64(&frequencies),
        ]))
    }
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
        let (energy, gradient) = engine.one(x)?;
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
    /// Estimated error of the logarithm of the rate as a solution of the equations.
    pub ln_error: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    /// Instanton over exact rate on the harmonic surfaces at this crossing point.
    pub harmonic_ratio_to_exact: Option<f64>,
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
    path: LobattoGoldenRate,
    check: Check,
}

/// What the quadratic surfaces and the images of a path say about its rate.
struct Check {
    /// Return of the correlation function without the bends that a product holds, where it is
    /// above [`DOUBTFUL_RETURN`]. A second crossing or a singularity then comes from such a
    /// bend, and `quadratic` is `None`.
    held_return: Option<f64>,
    /// `None` where the quadratic surfaces have no path.
    quadratic: Option<QuadraticCheck>,
    /// Distance of the path from its farthest image, in bohr.
    image: f64,
}

struct QuadraticCheck {
    returned: Option<f64>,
    integral: Integral,
    /// Logarithm of the integral over the time, as the instanton has it.
    log_instanton: f64,
    reactant_bends_down: bool,
}

/// What the integral over the time on the quadratic surfaces has to do with a path.
enum Integral {
    /// Its logarithm, if it converges.
    OfPath(Option<f64>),
    /// A singularity separates the two, and the integral belongs to the path of another crossing.
    OfOtherCrossing(OtherCrossing),
    /// The same, but the molecule does not have the other crossing.
    OfQuadraticSurfacesOnly,
    /// A singularity separates the two, and nothing more was found.
    Unknown,
}

/// A crossing of the quadratic surfaces that is not the one of the path.
struct OtherCrossing {
    log_integral: f64,
    /// Energy of the reactant there minus that at the crossing point of the path.
    energy: f64,
    /// Largest distance of an atom from its place at the crossing point of the path, in bohr.
    distance: f64,
}

impl QuadraticCheck {
    /// Logarithm of the instanton over the integral over the time. `None` when the function
    /// returns, because the integral then depends on where it ends.
    fn log_ratio(&self) -> Option<f64> {
        let Integral::OfPath(Some(integral)) = self.integral else {
            return None;
        };
        let returns = self.returned.is_some_and(|share| share > DOUBTFUL_RETURN);
        (!returns).then_some(self.log_instanton - integral)
    }

    /// The same as a measure of the error of the rate. The levels of a reactant that bends down
    /// at the crossing point are not those of its harmonic surface, which has none.
    fn log_ratio_to_exact(&self) -> Option<f64> {
        self.log_ratio().filter(|_| !self.reactant_bends_down)
    }
}

/// The channels of a row put together.
struct Total {
    log: f64,
    error: Option<f64>,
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
    kinds: Vec<EquivalentCrossings>,
    /// [`undecided_image`] of the crossing point.
    undecided_image: Option<f64>,
}

struct Engines {
    states: [RefCell<EngineGate>; 2],
    /// Energy of the reactant minimum.
    zero: f64,
    /// Minimum of the product below the crossing point, once it was looked for.
    product: OnceCell<Option<Well>>,
    /// Whether the product has a minimum where the molecule holds together, once it was asked.
    holds: OnceCell<bool>,
}

impl Engines {
    fn new(states: [RefCell<EngineGate>; 2], zero: f64) -> Self {
        Self {
            states,
            zero,
            product: OnceCell::new(),
            holds: OnceCell::new(),
        }
    }

    /// Minimum that the product relaxes to from the crossing point. There is none when the
    /// molecule falls apart, or when the engine fails on the way.
    fn product_well(&self, crossing: &[f64], linear: bool, cost: &mut Cost) -> Option<&Well> {
        let relax = || self.relax_product(crossing, linear, cost);
        self.product.get_or_init(relax).as_ref()
    }

    fn relax_product(&self, from: &[f64], linear: bool, cost: &mut Cost) -> Option<Well> {
        let engine = &mut *self.states[1].borrow_mut();
        let before = engine.calls();
        let shared = RgpotGate::new(|x: &[f64]| engine.one(x));
        let motion = ExternalMotion::Molecule { linear };
        let relaxed = relax_minimum(shared, from, motion)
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
    }

    /// Whether the product relaxes from the crossing point to a minimum. A symmetric geometry can
    /// end on a saddle, which it leaves with a push along its softest vibration.
    fn product_holds(&self, molecule: &Molecule, linear: bool, cost: &mut Cost) -> bool {
        let masses = coordinate_masses(&molecule.masses_amu);
        let mut look = || -> Option<bool> {
            let softest = |well: &Well| well.softest_vibration(&masses).ok();
            let well = self.product_well(&molecule.crossing, linear, cost)?;
            let (mut curvature, mut push) = softest(well)?;
            let mut from = well.coordinates.clone();
            for _ in 0..PUSHES {
                if curvature > 0.0 {
                    break;
                }
                from.iter_mut().zip(&push).for_each(|(x, step)| *x += step);
                let well = self.relax_product(&from, false, cost)?;
                (curvature, push) = softest(&well)?;
                from = well.coordinates;
            }
            Some(curvature > (SOFTEST_WELL * INVERSE_CM).powi(2))
        };
        *self.holds.get_or_init(|| look().unwrap_or(false))
    }
}

/// A minimum of an engine, with its energy from the minimum of the reactant.
struct Well {
    coordinates: Vec<f64>,
    energy: f64,
    hessian: Vec<f64>,
}

impl Well {
    /// Curvature of the softest vibration in mass-weighted coordinates, and a push of the atoms
    /// along it.
    fn softest_vibration(&self, masses: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let split = RigidSplit::new(&self.coordinates, masses, true)?;
        let matrix = split.reduce(&mass_weighted(&self.hessian, masses)?);
        let n = matrix.nrows();
        let (curvatures, modes) = linalg::eigh(&row_major(&matrix), n)?;
        let mode: Vec<f64> = modes.iter().step_by(n).copied().collect();
        let rows = split.internal.rows().into_iter().zip(masses);
        let step = rows.map(|(row, mass)| exact_dot_f64(&row.to_vec(), &mode) / mass.sqrt());
        let step: Vec<f64> = step.collect();
        let largest = step.chunks(3).map(blue_norm2).fold(0.0, f64::max);
        let push = step.iter().map(|part| PUSH / largest * part);
        Ok((curvatures[0], push.collect()))
    }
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
                let well = State::of_engine(&states[0], &minimum.coordinates_bohr)?;
                let at_crossing = |engine| State::of_engine(engine, &crossing.coordinates_bohr);
                let crossed = [at_crossing(&states[0])?, at_crossing(&states[1])?];
                let zero = well.energy;
                Self::new(
                    masses_amu,
                    (minimum.symbols, minimum.coordinates_bohr, well),
                    (crossing.symbols, crossing.coordinates_bohr, crossed),
                    Some(Engines::new(states, zero)),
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
                if let Some(height) = crossing_height_kcal_mol {
                    let energy = minimum.energy_hartree + height * KCAL_MOL;
                    (reactant.energy_hartree, product.energy_hartree) = (energy, energy);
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
        let kinds = equivalent_crossings(&elements, masses_amu, &minimum, &crossing)?;
        let mut molecule = Self {
            undecided_image: undecided_image(&elements, &minimum, &crossing),
            elements,
            masses_amu: masses_amu.to_vec(),
            minimum,
            reactant,
            frequencies: Vec::new(),
            crossing,
            crossed,
            engines,
            kinds,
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
            reactant_frequencies_cm1: self.frequencies.iter().map(|w| w / INVERSE_CM).collect(),
            crossing_height_kcal_mol: reactant / KCAL_MOL,
            crossing_gap_kcal_mol: (product - reactant) / KCAL_MOL,
        }
    }

    /// Refuses a geometry of an engine that is not the minimum at this temperature. The energy
    /// of a quadratic surface is already the one of its minimum.
    fn require_minimum(&self, beta: f64) -> Result<(), SiError> {
        if self.engines.is_none() {
            return Ok(());
        }
        let State {
            gradient, hessian, ..
        } = &self.reactant;
        let masses = coordinate_masses(&self.masses_amu);
        minimum_offset(&self.minimum, gradient, hessian, &masses, beta, true).map(|_| ())
    }

    /// Hessians of both states at every kind of crossing, with the masses of the coordinates.
    /// Isotopes can sit on other places there than in the file.
    pub fn crossing_hessians(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        let kinds = self.kinds.iter();
        let of_kind = |kind: &EquivalentCrossings| {
            let masses = coordinate_masses(&kind.masses);
            self.crossed
                .each_ref()
                .map(|state| (state.hessian.clone(), masses.clone()))
        };
        kinds.flat_map(of_kind).collect()
    }

    fn channels(&self) -> Result<Vec<Channel<'_>>, SiError> {
        self.kinds
            .iter()
            .map(|kind| Channel::new(self, kind))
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
        let prepared = self.require_minimum(beta).and_then(|_| {
            let (partition, _) = reactant_partition(&self.well(), &masses, beta, 1.0, true)?;
            Ok((self.channels()?, partition))
        });
        let (solved, classical) = match &prepared {
            Err(error) => (Err(NoResult::from(error.clone())), Err(error.clone())),
            Ok((channels, partition)) => {
                let solve = |channel: &Channel<'_>| -> Result<Solved, NoResult> {
                    let path = instanton(channel, beta, coupling)?;
                    cost.gradients += path.calls.gradients;
                    cost.hessians += path.calls.hessians;
                    newton_steps += path.orbit.iterations();
                    Ok(Solved {
                        log: channel.log_internal_flux(&path, beta)
                            + channel.log_rigid(&path, beta)
                            - partition.log
                            - per_second,
                        error: path.error.total().map(|error| error + partition.rounding),
                        beta,
                        next_order: None,
                        check: channel.check(&path, beta, coupling, &mut cost),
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
            status: match found {
                None => "refused",
                Some(_) if comes_back(&solved) => "approximate",
                Some(_) => "ok",
            },
            integral_over_leading: None,
            correlation_return: found.and_then(|_| largest_return(&solved)),
            harmonic_ratio_to_exact: found.and_then(|_| self.ratio_to_exact(&solved)),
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
    }

    pub fn energy_row(&self, energy_kcal_mol: f64, coupling: f64) -> EnergyRecord {
        let started = Instant::now();
        let energy = energy_kcal_mol * KCAL_MOL;
        let mut cost = Cost::default();
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        let mut prepare = || -> Result<_, NoResult> {
            require_bound_energy(energy)?;
            let density = vibrational_density(&self.frequencies, energy)?;
            let channels = self.channels()?;
            let mut open = Vec::with_capacity(channels.len());
            for channel in channels {
                let [reactant, product] = channel.lowest_levels(&mut cost);
                let require = |state: &str, level: Option<f64>| {
                    level.map_or(Ok(()), |level| {
                        require_level(state, level - zero_point, energy)
                    })
                };
                // The reactant does have states at this energy, so its surface is wrong here.
                require("reactant", reactant)?;
                open.push(
                    require("product", product)
                        .map(|()| channel)
                        .map_err(NoResult::closed),
                );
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
            });
            let mut solve = |channel: Result<Channel<'_>, NoResult>| -> Result<Solved, NoResult> {
                let channel = &channel?;
                let energy = energy + zero_point;
                let start = channel.start_beta(energy)?;
                let flux = flux(channel, energy, start, coupling, &mut cost)?;
                self.require_minimum(flux.at.beta)?;
                Ok(Solved {
                    log: flux.at.log + ln_certified(2.0 * PI),
                    error: Some(flux.at.total_error()).filter(|error| error.is_finite()),
                    beta: flux.at.beta,
                    next_order: Some(flux.at.next_order),
                    check: channel.check(&flux.path, flux.at.beta, coupling, &mut cost),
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
        let log = found.map(|total| total.log);
        let rate = |log: f64| {
            density
                .as_ref()
                .map_or(f64::NAN, |density| log_rate(log, density))
        };
        EnergyRecord {
            energy_kcal_mol,
            status: match found {
                None => "refused",
                Some(_)
                    if !comes_back(&solved)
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
                .map(|(error, density)| error + density.error),
            next_order,
            reactant_next_order,
            stationary_temperature_k: single.map(Solved::temperature),
            correlation_return: found.and_then(|_| largest_return(&solved)),
            harmonic_ratio_to_exact: found.and_then(|_| self.ratio_to_exact(&solved)),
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
        for (solved, kind) in channels.iter().zip(&self.kinds) {
            if any_open && matches!(solved, Err(refusal) if refusal.closed) {
                continue;
            }
            let solved = solved.as_ref().map_err(NoResult::refusal)?;
            parts.push((solved.log + ln_certified(kind.count as f64), solved.error));
        }
        let largest = parts.iter().fold(f64::MIN, |most, (log, _)| most.max(*log));
        let shares: Vec<f64> = parts
            .iter()
            .map(|(log, _)| exp_certified(log - largest))
            .collect();
        let sum = exact_sum_f64(&shares);
        let errors: Option<Vec<f64>> = parts.iter().map(|(_, error)| *error).collect();
        Ok(Total {
            log: largest + ln_certified(sum),
            error: errors.map(|errors| exact_dot_f64(&shares, &errors) / sum),
        })
    }

    /// Instanton over exact rate on the harmonic surfaces for the sum over the crossing points
    /// that [`Self::total`] has. Each one counts with its rate, because the harmonic surfaces of
    /// two kinds of crossing have their own errors.
    fn ratio_to_exact(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Option<f64> {
        let channels = solved.as_ref().ok()?.iter().zip(&self.kinds);
        let open: Vec<(&Solved, f64)> = channels
            .filter_map(|(solved, kind)| Some((solved.as_ref().ok()?, kind.count as f64)))
            .collect();
        let largest = open
            .iter()
            .fold(f64::MIN, |most, (solved, _)| most.max(solved.log));
        let mut rates = Vec::with_capacity(open.len());
        let mut exact = Vec::with_capacity(open.len());
        for (solved, count) in open {
            let rate = count * exp_certified(solved.log - largest);
            rates.push(rate);
            exact.push(rate * exp_certified(-solved.log_ratio_to_exact()?));
        }
        Some(exact_sum_f64(&rates) / exact_sum_f64(&exact))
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
        let quadratic = || checks().filter_map(|check| check.quadratic.as_ref());
        let mut warnings = Vec::new();
        if let Some(share) = largest_return(solved).filter(|share| *share > DOUBTFUL_RETURN) {
            warnings.push(format!(
                "the molecule vibrates in the product and comes back to the crossing point, with \
                 {:.0} % of the correlation function of the harmonic surfaces. The rate has the \
                 first pass only, so it can be much too high",
                100.0 * share.min(1.0)
            ));
        }
        let furthest = |a: &f64, b: &f64| a.abs().total_cmp(&b.abs());
        let ratio = quadratic()
            .filter_map(QuadraticCheck::log_ratio)
            .max_by(furthest)
            .filter(|ratio| ratio.abs() > ln_certified(FAR_FROM_EXACT));
        if let Some(ratio) = ratio {
            warnings.push(format!(
                "on the harmonic surfaces the instanton is {:.2} times the integral over the time",
                exp_certified(ratio)
            ));
        }
        let mut unknown = false;
        let mut other: Option<(f64, &OtherCrossing)> = None;
        for check in quadratic() {
            match &check.integral {
                Integral::OfOtherCrossing(crossing) => {
                    let ratio = crossing.log_integral - check.log_instanton;
                    let most = other.map_or(ln_certified(FAR_FROM_EXACT), |(most, _)| most.abs());
                    if ratio.abs() > most {
                        other = Some((ratio, crossing));
                    }
                }
                Integral::Unknown => unknown = true,
                Integral::OfPath(_) | Integral::OfQuadraticSurfacesOnly => {}
            }
        }
        if let Some((ratio, crossing)) = other {
            let energy = crossing.energy / KCAL_MOL;
            warnings.push(format!(
                "the harmonic surfaces have a second crossing, where an atom is {:.2} bohr away \
                 and the energy is {:.1} kcal/mol {}. The integral over the time belongs to it and \
                 is 10^{:.1} times the instanton, and this rate does not contain it",
                crossing.distance,
                energy.abs(),
                if energy < 0.0 { "lower" } else { "higher" },
                ratio / ln_certified(10.0),
            ));
        }
        if unknown {
            warnings.push(
                "a singularity of the correlation function of the harmonic surfaces separates the \
                 path from the integral over the time, and nothing is known about the error of the \
                 rate"
                    .to_string(),
            );
        }
        let path = checks().map(|check| check.image).fold(0.0, f64::max);
        let images = [
            ("crossing point", self.undecided_image),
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
        joined(warnings)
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
                harmonic_ratio_to_exact: found
                    .and_then(Solved::log_ratio_to_exact)
                    .map(exp_certified),
                stationary_temperature_k: found
                    .filter(|solved| solved.next_order.is_some())
                    .map(Solved::temperature),
                refusal: own
                    .and_then(|own| own.as_ref().err())
                    .map(NoResult::refusal),
            }
        };
        self.kinds.iter().enumerate().map(record).collect()
    }
}

/// Largest return of the correlation function among the channels of a row.
fn largest_return(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<f64> {
    let checks = solved.iter().flatten().flatten();
    checks
        .filter_map(|solved| {
            let check = &solved.check;
            check
                .held_return
                .or_else(|| check.quadratic.as_ref()?.returned)
        })
        .max_by(f64::total_cmp)
}

/// Whether so much comes back that the first pass is no rate.
fn comes_back(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    largest_return(solved).is_some_and(|share| share > DOUBTFUL_RETURN)
}

fn no_exact_result() -> NoResult {
    NoResult::new(
        "no-exact-result",
        "the exact golden-rule rate is known for the models only, not for a molecule",
    )
}

impl Solved {
    fn log_ratio_to_exact(&self) -> Option<f64> {
        self.check.quadratic.as_ref()?.log_ratio_to_exact()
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
    /// Both states to second order in the mass-weighted internal coordinates of the crossing
    /// point.
    internal: [Quadratic; 2],
    /// The last path, from which the next one starts.
    last: RefCell<Option<(f64, Start)>>,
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
        let [least, most] = if is_normal(self.share) {
            [
                START_SHARE.min(self.share),
                (1.0 - START_SHARE).max(self.share),
            ]
        } else {
            [1.0 - INVERTED_SHARE, INVERTED_SHARE]
        };
        Self {
            share: share.clamp(least, most),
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
    fn new(molecule: &'a Molecule, kind: &'a EquivalentCrossings) -> Result<Self, SiError> {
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
            masses,
            split,
            internal,
            last: RefCell::new(None),
        })
    }

    /// Lowest vibrational levels of the reactant and the product, where they are known and
    /// can be above that of the reactant minimum. The minimum of an engine is the reactant.
    fn lowest_levels(&self, cost: &mut Cost) -> [Option<f64>; 2] {
        let Some(engines) = &self.molecule.engines else {
            return [0, 1].map(|state| self.internal[state].lowest_level());
        };
        let linear = self.split.modes == 5;
        let level = |well: &Well| {
            let shape = ReactantWell {
                coordinates: &well.coordinates,
                energy: 0.0,
                hessian: &well.hessian,
                spin_degeneracy: 1.0,
            };
            let (partition, _) = reactant_partition(&shape, &self.masses, 1.0, 1.0, true).ok()?;
            Some(well.energy + 0.5 * exact_sum_f64(&partition.frequencies))
        };
        let product = engines.product_well(&self.molecule.crossing, linear, cost);
        [None, product.and_then(level)]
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

    /// Options of a path on the quadratic surfaces.
    fn quadratic_options(&self) -> LobattoGoldenOptions {
        LobattoGoldenOptions {
            reactant_check: ReactantCheck::NoReactant,
            // The states can curve down together along the normal of the seam. A path is a
            // minimum there only together with its times. In the inverted regime only a path
            // next to a barrier has a value in this form.
            hop_held: is_normal(start_share(self.normal().1)),
            ..LobattoGoldenOptions::default()
        }
    }

    /// A hop at the crossing point and the turning points of the free fall from there.
    fn crossing_start(&self, beta: f64) -> Start {
        let share = start_share(self.normal().1);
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

    /// Path on the quadratic surfaces in the coordinates of the engines. It costs no
    /// gradients.
    fn quadratic_path(&self, beta: f64, coupling: f64) -> Option<Start> {
        let start = self.crossing_start(beta);
        let found = self.solve_quadratic(start, beta, coupling, &self.quadratic_options());
        Some(self.placed(Start::of_path(&found.ok()?, beta)))
    }

    fn placed(&self, start: Start) -> Start {
        Start {
            share: start.share,
            hop: self.geometry(&start.hop),
            turning: start.turning.map(|point| self.geometry(&point)),
        }
    }

    /// First start of a path at `beta`, in the coordinates of its surfaces.
    fn first_start(&self, beta: f64, coupling: f64) -> Start {
        if self.molecule.engines.is_none() {
            return self.crossing_start(beta);
        }
        self.quadratic_path(beta, coupling)
            .unwrap_or_else(|| self.placed(self.crossing_start(beta)))
    }

    /// The last path, moved to `beta` as the one on the quadratic surfaces moves.
    fn next_start(&self, beta: f64, coupling: f64) -> Option<Start> {
        let (before, last) = self.last.borrow().clone()?;
        if self.molecule.engines.is_none() || before == beta {
            return Some(last);
        }
        let paths = [before, beta].map(|beta| self.quadratic_path(beta, coupling));
        Some(match paths {
            [Some(old), Some(new)] => last.moved(&old, &new),
            _ => last,
        })
    }

    fn solve_quadratic(
        &self,
        start: Start,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let [reactant, product] = self.internal.clone();
        let masses = vec![1.0; reactant.gradient.len()];
        let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
        lobatto_golden_rule_rate(&mut pair, &start.seed(beta), options)
    }

    fn solve(
        &self,
        start: Start,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let found = match &self.molecule.engines {
            Some(Engines { states, zero, .. }) => {
                let [reactant, product] = [0, 1].map(|state| EngineSide {
                    engine: &states[state],
                    zero: *zero,
                });
                let masses = self.masses.clone();
                let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
                let near_seed = !is_normal(start.share);
                let seed = start.seed(beta);
                let near = LobattoGoldenOptions {
                    near_seed,
                    ..options.clone()
                };
                let found = lobatto_golden_rule_rate(&mut pair, &seed, &near);
                if near_seed && found.is_err() {
                    lobatto_golden_rule_rate(&mut pair, &seed, options)
                } else {
                    found
                }
            }
            None => self.solve_quadratic(start, beta, coupling, options),
        }?;
        *self.last.borrow_mut() = Some((beta, Start::of_path(&found, beta)));
        Ok(found)
    }

    /// `ln` of the factor of the rigid motions that a partition function has for the hop.
    fn log_rigid(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        if self.molecule.engines.is_some() {
            log_rigid_factor(path.dtn.rigid_modes, path.dtn.log_det_g_rigid_hop, beta)
        } else {
            self.split.log_factor(beta)
        }
    }

    /// Largest distance of an atom of the path from its place in an image of the path. The
    /// images are those that leave the crossing point as it is.
    fn farthest_image(&self, path: &LobattoGoldenRate) -> f64 {
        let orbit = &path.orbit;
        let points = [
            orbit.hop(),
            orbit.turning_reactant(),
            orbit.turning_product(),
        ];
        let points = if self.molecule.engines.is_some() {
            points.concat()
        } else {
            points.map(|point| self.geometry(point)).concat()
        };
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

    /// What the integral over the time belongs to when a singularity separates it from a path
    /// with this time on the product.
    fn other_crossing(&self, correlation: &Correlation, time: f64) -> Option<Integral> {
        let (time, hop) = correlation.convergent_path(time)?;
        let log_integral = correlation.behaviour(time)?.log_integral?;
        let [reactant, product] = &self.internal;
        if let Some(engines) = &self.molecule.engines {
            let gap = |x: &[f64]| product.value(x) - reactant.value(x);
            if !self.has_crossing(engines, &hop, gap).unwrap_or(true) {
                return Some(Integral::OfQuadraticSurfacesOnly);
            }
        }
        let atoms = self.displacement(&hop);
        let distances = atoms.chunks(3).map(|step| exact_dot_f64(step, step).sqrt());
        Some(Integral::OfOtherCrossing(OtherCrossing {
            log_integral,
            energy: reactant.value(&hop) - reactant.energy,
            distance: distances.fold(0.0, f64::max),
        }))
    }

    /// Whether the states of the engines can cross again on the straight line to a crossing of
    /// the quadratic surfaces, which have this gap between the states. They do not when their
    /// own gap keeps its sign and does not get small towards the end. A crossing beside the line
    /// is not seen.
    fn has_crossing(
        &self,
        engines: &Engines,
        end: &[f64],
        gap: impl Fn(&[f64]) -> f64,
    ) -> Result<bool, SiError> {
        let mut quadratic = 0.0_f64;
        let mut last = 0.0;
        let mut same_sign = true;
        for k in 1..=GAPS {
            let part = k as f64 / GAPS as f64;
            let x: Vec<f64> = end.iter().map(|step| part * step).collect();
            quadratic = quadratic.max(gap(&x).abs());
            let geometry = self.geometry(&x);
            let energy = |state: usize| -> Result<f64, SiError> {
                Ok(engines.states[state].borrow_mut().one(&geometry)?.0)
            };
            let found = energy(1)? - energy(0)?;
            same_sign &= k == 1 || found * last > 0.0;
            last = found;
        }
        Ok(!(same_sign && last.abs() > 0.5 * quadratic))
    }

    /// Return of the correlation function without the downward vibrations of the product that
    /// have no force along them. `None` without such a vibration, or when the product of the
    /// engines falls apart.
    fn return_without_free_bends(
        &self,
        surfaces: [(f64, &[f64], &[f64]); 2],
        beta: f64,
        cost: &mut Cost,
    ) -> Option<f64> {
        let held = without_free_bends(surfaces, self.molecule.engines.is_some()).ok()??;
        if let Some(engines) = &self.molecule.engines {
            let linear = self.split.modes == 5;
            if !engines.product_holds(self.molecule, linear, cost) {
                return None;
            }
        }
        let held = held.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        Correlation::new(held, beta).ok()?.returned_without_path()
    }

    /// Compares the instanton with the integral over the real time on the quadratic surfaces.
    fn check(&self, path: &LobattoGoldenRate, beta: f64, coupling: f64, cost: &mut Cost) -> Check {
        let surfaces = self.internal.each_ref().map(|surface| {
            let Quadratic {
                energy,
                gradient,
                hessian,
            } = surface;
            (*energy, &gradient[..], &hessian[..])
        });
        let held_return = self
            .return_without_free_bends(surfaces, beta, cost)
            .filter(|share| *share > DOUBTFUL_RETURN);
        if held_return.is_some() {
            return Check {
                held_return,
                quadratic: None,
                image: self.farthest_image(path),
            };
        }
        let compare = |path: &LobattoGoldenRate| -> Option<QuadraticCheck> {
            let correlation = Correlation::new(surfaces, beta).ok()?;
            let log_instanton = path.log_rate_times_zr - 2.0 * ln_certified(coupling.abs());
            let reactant_bends_down = correlation.reactant_bends_down();
            let time = beta - path.orbit.tau();
            let behaviour = correlation.behaviour(time);
            Some(QuadraticCheck {
                returned: behaviour.and_then(|behaviour| behaviour.returned),
                integral: match behaviour {
                    Some(behaviour) => Integral::OfPath(behaviour.log_integral),
                    None => self
                        .other_crossing(&correlation, time)
                        .unwrap_or(Integral::Unknown),
                },
                log_instanton,
                reactant_bends_down,
            })
        };
        let quadratic = if self.molecule.engines.is_some() {
            let start = self.crossing_start(beta);
            let found = self.solve_quadratic(start, beta, coupling, &self.quadratic_options());
            found.ok().as_ref().and_then(compare)
        } else {
            compare(path)
        };
        Check {
            held_return: None,
            quadratic,
            image: self.farthest_image(path),
        }
    }
}

impl ThermalPaths for Channel<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        let exact = self.quadratic_options();
        if self.molecule.engines.is_none() {
            return exact;
        }
        // A finer mesh only gets shorter elements, and the error of the gradient at a node is
        // proportional to the length of its element, so this holds on every mesh.
        let nodes = (exact.elements_reactant + exact.elements_product) as f64;
        LobattoGoldenOptions {
            free_cartesian: true,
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
        let last = self.next_start(beta, coupling);
        let first = || self.solve(self.first_start(beta, coupling), beta, coupling, options);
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
                let start = self.first_start(hotter(*step), coupling);
                self.solve(start, hotter(*step), coupling, options).is_ok()
            });
            for step in (0..warm.unwrap_or(0)).rev() {
                let Some(last) = self.next_start(hotter(step), coupling) else {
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
        if self.molecule.engines.is_some() {
            path.log_rate_times_zr - self.log_rigid(path, beta)
        } else {
            path.log_rate_times_zr
        }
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
        product_springs(x, product.then_some(|step| pulled(step, 0.3, -0.12)))
    }

    /// Energy and slope of the product along the first bond, from the crossing point on.
    type Bond = fn(f64) -> (f64, f64);

    fn pulled(step: f64, constant: f64, pull: f64) -> (f64, f64) {
        let energy = 0.5 * constant * step * step + pull * step;
        (energy, constant * step + pull)
    }

    fn product_springs(x: &[f64], product: Option<Bond>) -> (f64, Vec<f64>) {
        let mut energy = if product.is_some() { 0.019_44 } else { 0.0 };
        let mut gradient = vec![0.0; x.len()];
        for (pair, (i, j)) in PAIRS.into_iter().enumerate() {
            let apart = [0, 1, 2].map(|k| x[3 * i + k] - x[3 * j + k]);
            let length = blue_norm2(&apart);
            let (constant, rest) = if pair < 3 { (0.3, 1.9) } else { (0.05, 3.1) };
            let mut slope = constant * (length - rest);
            let mut stretched = 0.5 * constant * (length - rest).powi(2);
            if let Some(bond) = product.filter(|_| pair == 0) {
                (stretched, slope) = bond(length - rest - 0.36);
            }
            energy += stretched;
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

    /// A pyramid in the inverted regime: the product rises along the bond that breaks, and
    /// more steeply than the reactant.
    fn inverted_pyramid(engines: bool) -> Molecule {
        pyramid_with([LIGHT; 3], |step| pulled(step, 0.3, 0.3), engines)
    }

    fn pyramid_with(hydrogen: [f64; 3], bond: Bond, engines: bool) -> Molecule {
        let mut molecule = pyramid(hydrogen, engines);
        let surface = move |x: &[f64]| product_springs(x, Some(bond));
        let mut point = shipped("product");
        let slope = |i: usize, step: f64| {
            let mut moved = point.coordinates_bohr.clone();
            moved[i] += step;
            surface(&moved).1
        };
        let hessian = (0..12).flat_map(|i| {
            let ends = slope(i, 1e-4).into_iter().zip(slope(i, -1e-4));
            ends.map(|(a, b)| (a - b) / 2e-4).collect::<Vec<_>>()
        });
        let hessian: Vec<f64> = hessian.collect();
        point.gradient_hartree_bohr = surface(&point.coordinates_bohr).1;
        point.hessian_hartree_bohr2 = (0..144)
            .map(|cell| 0.5 * (hessian[cell] + hessian[12 * (cell % 12) + cell / 12]))
            .collect();
        molecule.crossed[1] = State::of_point(point);
        if let Some(engines) = &mut molecule.engines {
            let surface: EngineEval = Box::new(move |x: &[f64]| Ok(surface(x)));
            engines.states[1] = RefCell::new(RgpotGate::new(surface));
        }
        molecule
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
                assert_ne!(row.status, "refused", "{:?}", row.refusal);
                (row.ln_rate.unwrap(), row.classical_rate_per_s.unwrap())
            });
            assert!((a.1 / b.1 - 1.0).abs() < 1e-12);
            let gap = (a.0 - b.0).abs();
            assert!(gap < largest && gap < last, "{temperature}: {gap:e}");
            last = gap;
        }
    }

    /// Both slopes have one sign, and the path has a negative time on the product. The springs
    /// have a second crossing, whose path is refused, and a search from the reactant minimum ends
    /// there at 4000 K and above.
    #[test]
    fn an_inverted_molecule_has_a_rate() {
        let mut last = f64::INFINITY;
        for (temperature, largest) in [
            (1_000.0, 0.6),
            (2_000.0, 0.3),
            (4_000.0, 0.15),
            (12_000.0, 0.05),
        ] {
            let [a, b] = [false, true].map(|engines| {
                let row = inverted_pyramid(engines).thermal_row(temperature, 1e-4);
                assert_ne!(row.status, "refused", "{:?}", row.refusal);
                assert!(row.product_time_fraction.unwrap() < 0.0);
                let warning = row.warning.unwrap_or_default();
                assert!(!warning.contains("singularity"), "{warning}");
                row.ln_rate.unwrap()
            });
            let gap = (a - b).abs();
            assert!(gap < largest && gap < last, "{temperature}: {gap:e}");
            last = gap;
        }
    }

    #[test]
    fn a_path_in_space_has_a_rate_at_a_fixed_energy() {
        let [quadratic, engine] =
            [false, true].map(|engines| pyramid([LIGHT; 3], engines).energy_row(9.0, 1e-4));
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
        let channels = molecule.channels().unwrap();
        let [reactant, product] = channels[0].lowest_levels(&mut Cost::default());
        let level = (reactant.unwrap() - zero_point) / KCAL_MOL;
        assert!(product.unwrap() < reactant.unwrap());
        let row = molecule.energy_row(level - 0.01, 1e-4);
        let refusal = row.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("reactant"), "{}", refusal.reason);
        assert_eq!((row.thermal_paths, row.gradients), (0, 0));
        assert_ne!(molecule.energy_row(level + 1.0, 1e-4).status, "refused");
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
        let row = molecule.energy_row(1.0, 1e-4);
        let refusal = row.refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(refusal.reason.contains("product"), "{}", refusal.reason);
        assert_eq!((row.thermal_paths, row.hessians), (0, 1));
        assert!((1..200).contains(&row.gradients), "{}", row.gradients);
        // The product is relaxed once.
        assert_eq!(molecule.energy_row(1.0, 1e-4).gradients, 0);
        let well = molecule.engines.as_ref().unwrap().product.get().unwrap();
        let bottom = 0.019_44 - 0.12 * 0.12 / (2.0 * 0.3) + 0.01;
        let found = well.as_ref().unwrap().energy;
        assert!((found - bottom).abs() < 1e-8, "{found} {bottom}");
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
        let channels = molecule.channels().unwrap();
        let levels = channels[0].lowest_levels(&mut Cost::default());
        assert_eq!(levels, [None, None]);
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
            let channels = molecule.channels().unwrap();
            let levels = |i: usize| channels[i].lowest_levels(&mut Cost::default());
            assert_eq!(levels(1)[1], None);
            levels(0)[1].unwrap() - zero_point
        };
        molecule.crossed[1].energy += 5.3 * KCAL_MOL - level;
        let row = molecule.energy_row(5.0, 1e-4);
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
            assert_eq!(row.status, "approximate");
            assert!(row.correlation_return.unwrap() > 0.9);
            let warning = row.warning.as_ref().unwrap();
            assert!(warning.contains("99 % of the correlation"), "{warning}");
        }
        let energy = pyramid([LIGHT; 3], false).energy_row(4.0, 1e-4);
        assert_eq!(energy.status, "approximate");
        assert!(energy.warning.unwrap().contains("comes back"));
        let hot = pyramid([LIGHT; 3], false).thermal_row(8_000.0, 1e-4);
        assert!(hot.correlation_return.unwrap() < DOUBTFUL_RETURN);
        assert!(!hot.warning.unwrap_or_default().contains("comes back"));
    }

    /// The product bends down where the second and the third bond change in opposite directions,
    /// and has no force along this. A wall holds the molecule in it or not. Every row has one
    /// warning at most.
    #[test]
    fn a_bend_without_a_force_brings_back_a_product_that_holds_together() {
        let bent = |wall: f64| -> EngineEval {
            Box::new(move |x: &[f64]| {
                let (mut energy, mut gradient) = springs(x, true);
                let apart = |j: usize| [0, 1, 2].map(|k| x[3 * j + k] - x[k]);
                let bonds = [apart(2), apart(3)];
                let lengths = bonds.map(|bond| blue_norm2(&bond));
                let change = lengths[0] - lengths[1];
                energy += -0.08 * change.powi(2) + wall * change.powi(4);
                let slope = -0.16 * change + 4.0 * wall * change.powi(3);
                for (j, sign) in [(0, 1.0), (1, -1.0)] {
                    for k in 0..3 {
                        let part = sign * slope * bonds[j][k] / lengths[j];
                        gradient[3 * (j + 2) + k] += part;
                        gradient[k] -= part;
                    }
                }
                Ok((energy, gradient))
            })
        };
        let molecule = |wall: f64, engines: bool| {
            let mut molecule = pyramid([LIGHT; 3], true);
            let product = RefCell::new(RgpotGate::new(bent(wall)));
            molecule.crossed[1] = State::of_engine(&product, &molecule.crossing).unwrap();
            if engines {
                molecule.engines.as_mut().unwrap().states[1] = product;
            } else {
                molecule.engines = None;
            }
            molecule.thermal_row(600.0, 1e-4)
        };
        for row in [molecule(0.05, false), molecule(0.05, true)] {
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            assert!(row.correlation_return.unwrap() > 0.5);
            let warning = row.warning.unwrap();
            assert!(warning.contains("comes back"), "{warning}");
            assert!(!warning.contains(';'), "{warning}");
        }
        let open = molecule(0.0, true);
        assert_eq!(open.status, "ok", "{:?}", open.refusal);
        assert!(open
            .correlation_return
            .is_none_or(|share| share < DOUBTFUL_RETURN));
        assert!(!open.warning.unwrap_or_default().contains("comes back"));
    }

    /// The product bends down a little along the bond that breaks, so nothing comes back. The
    /// row has the ratio of the sums over its two kinds of crossing.
    #[test]
    fn a_rate_has_its_ratio_to_the_exact_one_of_the_quadratic_surfaces() {
        let falling: Bond = |step| pulled(step, -0.1, -0.05);
        let row = pyramid_with([HEAVY, LIGHT, LIGHT], falling, false).thermal_row(300.0, 1e-4);
        let channels = row.channels.unwrap();
        let parts = channels.iter().map(|channel| {
            let (rate, ratio) = (channel.rate_per_s, channel.harmonic_ratio_to_exact);
            (rate.unwrap(), ratio.unwrap())
        });
        let parts: Vec<(f64, f64)> = parts.collect();
        assert!((parts[0].1 - 0.919).abs() < 2e-3 && (parts[1].1 - 0.888).abs() < 2e-3);
        let exact: f64 = parts.iter().map(|(rate, ratio)| rate / ratio).sum();
        let ratio = row.harmonic_ratio_to_exact.unwrap();
        assert!((ratio * exact / row.rate_per_s.unwrap() - 1.0).abs() < 1e-9);
        // The limit is a factor of 1.1, and one of the two is beyond it.
        let warning = row.warning.unwrap();
        assert!(warning.contains("instanton is 0.89 times"), "{warning}");

        let returns = pyramid([LIGHT; 3], false).thermal_row(600.0, 1e-4);
        assert_eq!(returns.harmonic_ratio_to_exact, None);
        let channels = returns.channels.unwrap();
        assert_eq!(channels[0].harmonic_ratio_to_exact, None);
    }

    /// The product bends down along the bond that breaks. Its quadratic surface therefore falls
    /// on the side of the reactant too and crosses it a second time, close to its minimum. The
    /// first engine does the same, and the product of the second one goes up there.
    #[test]
    fn a_second_crossing_has_a_warning_where_the_molecule_has_it() {
        let falling: Bond = |step| pulled(step, -0.3, -0.05);
        let closed: Bond = |step| {
            let (energy, slope) = pulled(step.max(-0.1), -0.3, -0.05);
            (energy + slope * (step + 0.1).min(0.0), slope)
        };
        let [quadratic, second, only] =
            [(falling, false), (falling, true), (closed, true)].map(|(bond, engines)| {
                pyramid_with([LIGHT; 3], bond, engines).thermal_row(600.0, 1e-4)
            });
        for row in [&quadratic, &second] {
            assert_eq!(row.status, "ok", "{:?}", row.refusal);
            let warning = row.warning.as_ref().unwrap();
            assert!(warning.contains("have a second crossing"), "{warning}");
            assert!(warning.contains("kcal/mol lower"), "{warning}");
            assert!(warning.contains("10^"), "{warning}");
            assert_eq!(row.harmonic_ratio_to_exact, None);
        }
        assert_eq!(only.warning, None);
        let [second, only] = [second, only].map(|row| row.ln_rate.unwrap());
        assert!((second - only).abs() < 1e-3, "{second} {only}");
    }

    #[test]
    fn an_image_that_can_be_a_second_crossing_has_a_warning() {
        let mut molecule = pyramid([LIGHT; 3], false);
        assert_eq!(molecule.undecided_image, None);
        molecule.undecided_image = Some(0.15);
        let warning = molecule.thermal_row(8_000.0, 1e-4).warning.unwrap();
        assert!(warning.contains("crossing point is 0.15 bohr"), "{warning}");
        assert!(warning.contains("twice"), "{warning}");
        let both = molecule.thermal_row(600.0, 1e-4).warning.unwrap();
        assert!(both.contains("comes back"), "{both}");
        assert!(both.contains("; an image of the crossing point"), "{both}");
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
}
