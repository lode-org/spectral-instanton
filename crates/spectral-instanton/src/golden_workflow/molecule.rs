//! Rows of the `golden-rule` command for a molecule that is free to move and turn.
//!
//! The two surfaces come from rgpot engines or from the diabatic states of a potlibc surface,
//! or are quadratic around the crossing point. A
//! minimum often reaches several crossing points that are rearrangements of the one in the
//! file. The rate is the sum over them, and isotopes can make some of them different.

mod bridge_factor;
mod engine_line;
pub(super) mod third_state;

use std::cell::{Cell, OnceCell, RefCell};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Instant;

use rgsafemath_core::{blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, ln_certified};
use serde::{Deserialize, Serialize};

use crate::spin_boson::log_vibrational_partition;

use super::bend_integral::{BendIntegral, Vibrating};
use super::bond::level_rates::{AtAnEnergy, Product};
use super::bond::{unknown_interference, BondStates, Level, Probability};
use super::correlation::{without_free_bends, Average, Correlation, QuadraticPath, SUM_ERROR, WIDTHS};
use super::fixed_energy::{
    counted_density, descends, descent_warning, flux, level_scatter, log_rate,
    near_the_lowest_level, reactant_states, require_bound_energy, require_rotation,
    separate_levels, settles, thermal_density, too_close_for_a_path, BondLevel, BondOverlap, Cost,
    Density, EnergyAverage, EnergyRecord, Flux, NoResult,
};
use super::lowest_levels::{
    CountedPart, LowestLevels, Misfit, SharpLevel, SmoothPart, ThermalNode, ThermalNodes,
};
use super::miss::{Miss, REST, USELESS};
use super::noise::{bar_from_samples, deviation_of, noise_bar, HessianNoise, Signs, DIRECTIONS, DRAWS};
use super::near_line::{
    log_turn, moment_about_axis, needed, principal_moments, AlmostStraight, BendPlane, BendSlopes,
    NearLine, States,
};
use super::flat_seam::{self, FlatSeam, SeamWidth};
use super::fourth_order::{self, FourthOrder, FourthOrders};
use super::on_line::{Moved, OntoLine};
use super::reach::{Around, Departure, ReachRecord, Vibrations};
use super::shared_wells::{SharedWells, WayToImage};
use super::three_atoms::{StateSum, ThreeAtoms};
use super::turning::{turned_hessian, turned_vector, Frame, Turning};
use super::valence::{self, curved_hessians, point_behind, vibrations_without_point, Behind, Doubted};
use super::wide_bend::{AngleForces, Bend};
use super::{
    instanton, is_normal, joined, start_share, within, GoldenRecord, ThermalPaths,
    TimeIntegralRecord, FAR_FROM_EXACT, FINE_ENOUGH, INVERSE_CM, INVERTED_SHARE, KCAL_MOL,
    START_SHARE, WRONG,
};
use crate::climb::relax_downhill;
use crate::crossed_lines::CrossedLines;
use crate::dft::{AMU_TO_AU, AU_TIME_S};
use crate::error::{GoldenRefusal, SiError};
use crate::golden::DiabaticPair;
use crate::hpc::BlasThreadScope;
use crate::laplace_inversion::{AtEnergy, WithoutNoise, INTERVALS};
use crate::linalg;
use crate::line::{self, straighten, MolecularLine};
use crate::lower_adiabatic::Local;
use crate::nonadiabatic_lobatto::{
    harmonic_minimum, height_of_minimum, largest_component, lobatto_golden_rule_recorded_rate,
    lobatto_golden_rule_sparse_rate, log_extra_turn, log_rigid_factor, mass_weighted,
    minimum_offset, na_tst_and_wc_rate, per_root_mass, raised_by_noise, reactant_partition,
    rigid_part, row_major, CrossingPoint, ElementLengths, Guide, LobattoGoldenOptions,
    LobattoGoldenOrbit, LobattoGoldenRate, LobattoGoldenSeed, NaTstWcRate, NearbyHessians,
    PathCurvatureOptions, PlacedHessian, ReactantCheck, ReactantWell, RefusedPaths, RigidSplit,
    RIGID_FORCE,
};
use crate::pes::{symmetric_hessian, Pes, PesDeriv};
use crate::rearrangements::{
    distance, equivalent_crossings, rearrangements, CrossingStates, Crossings, EquivalentCrossings,
};
use crate::potlibc::states::{Part, PotlibcStates, SecondOrder, StatesReader};
use crate::potlibc::{PotlibcStatesConfig, SurfaceCharge};
use crate::spectral::{molecule_is_linear, ExternalMotion};
use crate::state_count::{log_smooth_density, Bond, BondDensity, Rotation, Rotor};
use crate::units::{BOHR_TO_ANGSTROM, KB_HARTREE};
use crate::RgpotGate;
use crate::workflow::saddle::{self, Target};
use crate::workflow::{
    engine_gate, force_calls, read_xyz, refusal_kind, resolve_path, step_share, with_shorter_steps,
    EngineGate, HvpMethod, Refusal, StationaryPoint, FOUR_CALL_STEP_BOHR,
};

mod inverted;
mod level_mean;
mod linear_bonds;
mod lower_well;
mod narrow;
mod nearest_image;
mod own_path;
mod real_well;
mod straight_levels;
mod uphill;

use engine_line::{ByTheLine, KnownLine, LineRatio, WithoutLine};
use inverted::FittedMolecule;
use lower_well::LowerWell;
use real_well::{RealWell, Shell};
pub use inverted::SurfaceFitRecord;
pub use level_mean::LevelMeanRecord;
use linear_bonds::LinearBonds;
pub use linear_bonds::LinearBondsRecord;
use own_path::{OwnPath, WithoutIntegral};
use straight_levels::StraightLevels;
pub use straight_levels::StraightLevelsRecord;

/// Mass between those of deuterium and tritium, in atomic mass units.
const HEAVIER_THAN_DEUTERIUM: f64 = 2.5;
/// Error of a gradient of an engine that a path has to live with, in hartree/bohr.
const GRADIENT_ERROR: f64 = 3e-6;
/// Hessians of an engine along a path. The largest order takes 66, and the rate and its error from
/// the nodes of a cold path take about 240. The gradients between the nodes of such a path are off
/// by up to 4 % of the largest one, and those of another electronic state by about all of it.
const PATH_HESSIANS: PathCurvatureOptions = PathCurvatureOptions {
    max_order: 32,
    tolerance: 0.5 * FINE_ENOUGH,
    gradient_tolerance: 0.1,
};
/// Smallest tolerance of a path on surfaces of an engine.
const ENGINE_TOLERANCE: f64 = 2e-4;
/// Residual to which a path on surfaces of an engine goes on where their noise allows it. The
/// tolerance leaves enough force along a soft direction to change the fluctuations about a cold
/// path, and the error of the rate does not see this change.
pub(super) const PATH_GOAL: f64 = 1e-6;
/// Largest displacement of an atom between the hop and a turning point at the start, in bohr.
const START_REACH: f64 = 0.5;
/// The largest distance of an atom from the turning point of a path to the minimum below it, in
/// bohr.
const WAY_DOWN: f64 = 3.0;
/// Distance of an atom between two minima that are the same one, in bohr.
const SAME_MINIMUM: f64 = 0.05;
/// Distance of an atom from its mirror image where a path and the image are two, in bohr.
const TWO_PATHS: f64 = 0.2;
/// The same distance from which the image can already be a path of its own.
const DOUBTFUL_PATHS: f64 = 0.1;
/// The warning of a rate whose error the noise of an engine leaves unknown.
const UNKNOWN_ERROR: &str = "the noise of the forces of the engine is large enough to remove a \
                             soft vibration, so no error of the rate can be given and the rate is \
                             not confirmed";
/// Refusal of a path that is not the one of the crossing point.
const OTHER_CROSSING: &str =
    "the search for the path of this crossing point went to the second crossing of the harmonic \
     surfaces";
/// The shortest step on the way past a second crossing, which starts with [`COOLING`].
const SMALLEST_COOLING: f64 = 1.01;
/// Warning of a row whose molecule comes back to the crossing point.
const COMES_BACK: &str =
    "the molecule vibrates in the product and comes back to the crossing point. The rate has the \
     first pass only. The later ones can make the true rate larger or smaller. By how much is not \
     known here, so there is no error of the rate";
/// The same where the return is that without the vibrations that bend down. Then the product may
/// hold the molecule further out, but a molecule with much energy can also leave it there.
const CAN_COME_BACK: &str =
    "the product may hold the molecule beyond the crossing point, and then it can come back. The \
     rate has the first pass only. The later ones can make the true rate larger or smaller. By how \
     much is not known here, so there is no error of the rate";
const UNCONFIRMED: &str =
    "a molecule at rest in the product has a lower action than the path, and only a second search \
     says that the path gives the rate. The rate has the leading order of the path, and nothing \
     checks it here, so there is no error of the rate";
/// Masses over those of the molecule where the rate of the harmonic surfaces is the classical one.
const HEAVIER: f64 = 1e4;
/// Return of the correlation function from which a rate has a warning.
const DOUBTFUL_RETURN: f64 = 0.05;
/// Growth of the longest link between the atoms from which on a relaxation of the product has
/// taken the molecule apart.
const APART: f64 = 2.0;
/// Distance below which two atoms are at the same place, in bohr.
///
/// A surface without repulsion at short distances can pull two atoms onto each other. The slope
/// jumps there, so the minimiser stops, and the Hessian from differences looks like that of a stiff
/// well. The shortest bond, that of H2, has 1.4 bohr, so no molecule comes near this limit.
const SHORTEST_BOND: f64 = 0.5;
/// Largest step of an atom that takes a product from a saddle, in bohr.
const PUSH: f64 = 0.2;
/// Saddles that a product can leave on its way to a minimum.
const PUSHES: usize = 3;
/// A product whose softest vibration has a lower wavenumber is in pieces, in cm^-1.
const SOFTEST_WELL: f64 = 20.0;
/// Geometries at which the engines are asked whether they have a second crossing too.
const GAPS: usize = 8;
/// Most steps from the path of the quadratic surfaces to the one next to it. A close path takes
/// fewer than ten.
const NEAR_ITERATIONS: usize = 15;
/// Factor between the instanton and the integral over the time from which a rate has a warning.
const DOUBTFUL_FACTOR: f64 = 1.2;
/// Largest way to an image of the crossing point that is the same one without a doubt, in widths of
/// the vibrations there. Two equal crossing points this close have 0.95 times the flux of one, for
/// a quartic between them.
const SAME_IMAGE: f64 = 1.0;
/// The same way from which on the two are different ones. They have twice the flux of one then.
const OTHER_IMAGE: f64 = 4.0;
/// Lowest levels and smooth rest over the thermal rate, in either direction, from which on a row at an
/// energy has a warning.
const DOUBTFUL_SUM: f64 = 1.15;
/// Largest factor that the energies below the lowest level of the reactant can add to a rate.
const LARGEST_EXCESS: f64 = 2.0;
/// Largest part of the error of `ln k` for energies where only one of the two reactant surfaces,
/// that at the minimum and that at the crossing point, has states, in a row that is `ok`.
const OPEN_LEVELS: f64 = 0.3;
/// What the row of a linear molecule from files says, see [`Molecule::has_stiff_bends`].
const STIFF_BENDS: &str =
    "the molecule is linear, and the quadratic surface of its crossing point \
                           makes the bends too stiff where a bond is stretched. States of the \
                           reactant are then missing, the rate can be several times too small, and \
                           the error of the row does not have this. Engines have the real bends";
/// Step of the action, in which the rate gives the mean square of a coordinate.
const ACTION_STEP: f64 = 1e-3;
/// Least error of `ln k` where the minima and the lowest levels of the engines have opposite orders.
/// The two paths differ there, and neither has the exact rate. In harmonic models of three
/// vibrations this covers 94 % of 723 rates.
const CHOICE_OF_PATH: f64 = 0.3;
/// The same for `ln N(E)`, whose paths are colder at a low energy. This covers 99 % of 363 rates of
/// the same models, and at least 91 % at each energy.
const CHOICE_AT_ENERGY: f64 = 0.5;
/// The same error from which on it is in the row. Two equal states have levels and minima whose
/// orders are rounding, and an error of about `1e-12` for it.
const SMALLEST_CHOICE: f64 = 0.01;
/// Relative change of `beta` for the mean energy of a rate.
const MEAN_ENERGY_STEP: f64 = 0.01;
/// Largest change of a distance between two atoms at the hop, in bohr, in one step of the shift of
/// the product or of the temperature, or with a finer mesh. On the way to a shift of 5.6 kcal/mol
/// the hop of a molecule moves by about as much, and the two crossings of one molecule are 0.65
/// apart.
const SAME_CROSSING: f64 = 0.1;
/// What the action of such a path can differ from the one that its times allow.
const ACTION_ERROR: f64 = 0.02;
/// Calls of each engine for each coordinate that the searches of one row always have after its first
/// path, where the harmonic surfaces have a second crossing. They have more where the first path
/// took more.
const CALLS_OF_ROW: u64 = 20_000;
const ANOTHER_CROSSING: &str = "the search went to another crossing";
/// Smallest step to the shift of the product, as a part of it, and to a colder path, as a part of
/// [`COOLING`].
const SMALLEST_RISE: f64 = 1.0 / 64.0;
/// Largest distance between the crossing points of two quadratic surfaces, in bohr.
const SAME_POINT: f64 = 1e-6;
/// Largest distance in bohr between the atoms of a minimum and of a crossing point with one
/// geometry. Files with four decimals in ångström are this close.
const SAME_GEOMETRY: f64 = 2e-4;
/// Largest difference in hartree/bohr of the forces of one state in two files with one geometry.
const SAME_FORCE: f64 = 1e-5;
/// Temperatures from one path to the next one, on the way to a path that the crossing point
/// does not lead to.
const COOLING: f64 = 1.25;
const COOLING_STEPS: i32 = 6;
/// Added to the error of `ln N(E)` from the instanton of a bond with engines, times the quanta in
/// the bond. The size is a choice, from random bonds below their crossing: the distance to the exact
/// value times the quanta had a median of 0.04, and 1 to 2 % of the rows were above this constant,
/// by up to 0.16. Where the distance comes from is not known.
const NEXT_ORDER_OF_A_BOND: f64 = 1.0 / 12.0;
/// The levels of two atoms go up to this temperature times `k_B` above the crossing. A rate at
/// 2000 K has about 0.1 % from higher ones.
const LISTED_KELVIN: f64 = 14_000.0;
/// Halvings of the energy where a bond breaks below the levels that are asked for.
const BREAKING_STEPS: usize = 10;
/// Largest factor between the curvature at the minimum and that over a quantum around it for which
/// the first one is the unit of a bond.
const SAME_QUANTUM: f64 = 1.5;
/// Steps to the quantum of a bond with another curvature at its minimum.
const QUANTUM_STEPS: usize = 12;
/// Frequency in hartree, 0.2 per cm, up to which a surface counts as straight in this direction for
/// the first temperature of the cold paths. Rounding alone gave 8e-10. For 6e-7 one path of a
/// molecule with three atoms took three minutes.
const NO_VIBRATION: f64 = 1e-6;
/// Places beyond the turning point of a path on the product where a molecule at rest can have a
/// lower action. Each is twice as far from the hop as the one before.
const REST_PLACES: i32 = 6;
/// Largest displacement of an atom from the hop at such a place, in bohr.
const REST_REACH: f64 = 10.0;
/// Action that a path can lose by a change of its times until it is the lowest one, and still give
/// the rate. Paths that give it lost less than 0.25 in the molecules that were tried, and those
/// next to a second path that does lost at least 0.4.
const LOST_ACTION: f64 = 0.3;
/// Largest error of the logarithm of a rate from images of the minimum that may be wells of their
/// own, for a row that is `ok`.
const WELLS_THAT_MEET: f64 = 0.3;
/// The same error from which a row has a warning.
const WELLS_THAT_ADD: f64 = 0.05;
/// Differences of the action and of the relative time on the reactant below which two paths are the
/// same one. The closest actions of two paths that were seen were 0.49 apart.
const SAME_ACTION: f64 = 0.01;
const SAME_TIMES: f64 = 1e-3;
/// Difference of the actions of two paths below which a rate has a warning.
const CLOSE_ACTIONS: f64 = 3.0;
/// Largest part of the time by which the path of the quadratic surfaces is off from the one of the
/// engines next to it, where no other path is looked for.
const CLOSE_TIMES: f64 = 0.05;
/// Action of the path of the quadratic surfaces over that of a path of the engines above which no
/// path next to the former is looked for. The quadratic surfaces of one bond had 45 where the
/// search on the engines came down to 22.
const FAR_ACTION: f64 = 2.5;
/// Largest difference of the Hessians of one state from two sources, by the largest entry.
const SAME_CURVATURE: f64 = 1e-3;
/// Largest slope in hartree/bohr along the seam at the lowest crossing of two engines.
const LOWEST_CROSSING: f64 = 5e-6;
/// Largest number of steps to it.
const CROSSING_STEPS: usize = 10;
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

/// Refuses a minimum with the geometry of the crossing point where the reactant has another force
/// there. Its vibrations and moments of inertia are then those of the crossing point, and the rate
/// can be wrong by any factor.
fn require_own_minimum(
    minimum: &SurfacePoint,
    crossing: &SurfacePoint,
    masses: &[f64],
) -> Result<(), SiError> {
    if minimum.elements != crossing.elements {
        return Ok(());
    }
    let split = RigidSplit::new(&crossing.coordinates_bohr, masses, true)?;
    let frame = Frame::new(&crossing.coordinates_bohr, masses, split.modes)?;
    let Some((rotation, moved)) = frame.onto(&minimum.coordinates_bohr) else {
        return Ok(());
    };
    if largest_component([&moved[..]]) > SAME_GEOMETRY {
        return Ok(());
    }
    // A net force or torque has a warning of its own.
    let inner = |gradient: &[f64]| -> Vec<f64> {
        let weighted = per_root_mass(gradient, masses);
        let columns = split.internal.columns().into_iter();
        let along: Vec<f64> = columns
            .map(|column| exact_dot_f64(&column.to_vec(), &weighted))
            .collect();
        let atoms = split.internal.rows().into_iter().zip(masses);
        atoms
            .map(|(row, mass)| exact_dot_f64(&row.to_vec(), &along) * mass.sqrt())
            .collect()
    };
    let of_minimum = inner(&turned_vector(&rotation, &minimum.gradient_hartree_bohr));
    let of_crossing = inner(&crossing.gradient_hartree_bohr);
    let pairs = of_minimum.iter().zip(&of_crossing);
    let apart: Vec<f64> = pairs.map(|(a, b)| a - b).collect();
    if largest_component([&apart[..]]) <= SAME_FORCE {
        return Ok(());
    }
    let [of_minimum, of_crossing] = [of_minimum, of_crossing].map(|g| largest_component([&g[..]]));
    Err(SiError::value(format!(
        "the files model.surfaces.minimum and model.surfaces.reactant have the same geometry, but \
         the largest force on the reactant is {of_minimum:.1e} hartree/bohr in the first and \
         {of_crossing:.1e} in the second. A crossing point where the reactant has a force is not \
         its minimum. Optimize the geometry of the reactant, and put the energy, gradient and \
         Hessian from there into the file of the minimum"
    )))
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

    /// Energy and slope of a surface of one coordinate.
    fn along(&self, x: f64) -> [f64; 2] {
        let slope = self.hessian[0] * x + self.gradient[0];
        [self.value(&[x]), slope]
    }

    /// The curvatures, each with the slope along its direction.
    fn curvatures_and_slopes(&self) -> Result<Vec<[f64; 2]>, SiError> {
        let n = self.gradient.len();
        let (curvatures, columns) = linalg::eigh(&self.hessian, n)?;
        let slope = |k: usize| {
            let direction: Vec<f64> = columns.iter().skip(k).step_by(n).copied().collect();
            exact_dot_f64(&direction, &self.gradient)
        };
        let modes = curvatures.into_iter().enumerate();
        Ok(modes.map(|(k, curvature)| [curvature, slope(k)]).collect())
    }

    /// Frequencies at the minimum, or `None` without a minimum.
    fn frequencies(&self) -> Option<Vec<f64>> {
        let curvatures = linalg::eigvalsh_values(&self.hessian, self.gradient.len()).ok()?;
        let bound = curvatures.iter().all(|curvature| *curvature > 0.0);
        bound.then(|| curvatures.iter().map(|value| value.sqrt()).collect())
    }

    /// The minimum and its energy, or `None` without a minimum.
    fn bottom(&self) -> Option<(Vec<f64>, f64)> {
        self.frequencies()?;
        let shift = linalg::solve(&self.hessian, self.gradient.len(), &self.gradient).ok()?;
        let energy = self.energy - 0.5 * exact_dot_f64(&self.gradient, &shift);
        Some((shift.iter().map(|value| -value).collect(), energy))
    }
}

/// Surface of an engine with its energies from `zero`.
struct EngineSide<'a> {
    engine: &'a RefCell<EngineGate>,
    zero: f64,
    /// Calls of the engine after which it is not asked any more.
    most: u64,
}

/// The calls of both engines for the path of one row.
#[derive(Clone, Copy)]
struct RowCalls {
    beta: f64,
    before: [u64; 2],
    /// After which no search goes on. `None` before the row has a path.
    most: Option<[u64; 2]>,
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
            if engine.calls() >= self.most {
                return Err(SiError::runtime("the search has no engine calls left"));
            }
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
#[derive(Clone, Debug)]
pub(super) struct State {
    pub energy: f64,
    pub gradient: Vec<f64>,
    pub hessian: Vec<f64>,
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

    /// Whether the two surfaces differ by a constant only, to second order.
    ///
    /// A path between them has no time of its own and no width in it, so a rate of it is
    /// rounding error.
    fn is_parallel_to(&self, other: &Self) -> bool {
        let apart = |a: &[f64], b: &[f64]| -> f64 {
            let gaps = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            gaps.fold(0.0, f64::max)
        };
        let largest = self
            .hessian
            .iter()
            .fold(0.0_f64, |most, h| most.max(h.abs()));
        apart(&self.gradient, &other.gradient) <= GRADIENT_ERROR
            && apart(&self.hessian, &other.hessian) <= SAME_CURVATURE * largest
    }

    fn of_states(part: SecondOrder) -> Self {
        Self {
            energy: part.energy,
            gradient: part.gradient,
            hessian: part.hessian,
        }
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
    /// The lowest crossing, where it is not the geometry of the files.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crossing: Option<StationaryPoint>,
    /// Vibrations of the reactant minimum as wavenumbers.
    pub reactant_frequencies_cm1: Vec<f64>,
    /// Energy of the reactant at the crossing point above the minimum.
    pub crossing_height_kcal_mol: f64,
    /// Energy of the product minus that of the reactant at the crossing point.
    pub crossing_gap_kcal_mol: f64,
    /// Calls of both engines before the first row: for the search of the minimum, at the
    /// minimum and at the crossing point, and for the noise of the forces there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_calls: Option<u64>,
    /// Present when the states are those of a potlibc surface.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<StatesSource>,
}

/// The potlibc surface that a molecule has its states from.
#[derive(Clone, Debug, Serialize)]
pub struct StatesSource {
    pub surface: String,
    /// Numbers of the states in the order of potlibc, from 1 on.
    pub reactant: usize,
    pub product: usize,
    pub charge: SurfaceCharge,
    pub minimum_bohr: Vec<f64>,
    pub crossing_bohr: Vec<f64>,
    pub coupling_at_minimum_cm1: f64,
    pub coupling_at_crossing_cm1: f64,
}

/// The crossing points of one kind in a row.
#[derive(Clone, Debug, Serialize)]
pub struct ChannelRecord {
    /// Masses of the atoms at the crossing point, in the order of the atoms in its file.
    pub masses_amu: Vec<f64>,
    /// Number of these crossing points around the minimum.
    pub equivalent_crossings: usize,
    /// Number of equal wells, with the one of the minimum, that share one of these crossing
    /// points. The rate has this share of what goes through it.
    pub wells_at_a_crossing: usize,
    /// Rate through all of them.
    pub rate_per_s: Option<f64>,
    /// Estimated error of the logarithm of the rate, as `ln_rate_error` at a temperature and
    /// as [`EnergyRecord::ln_error`] without the density of states at an energy.
    pub ln_error: Option<f64>,
    /// `S / hbar`.
    pub action: Option<f64>,
    /// Share of `beta hbar` that the path spends on the product.
    pub product_time_fraction: Option<f64>,
    /// Instanton over exact rate on the harmonic surfaces at this crossing point.
    pub harmonic_ratio_to_exact: Option<f64>,
    /// Instanton over exact rate of the engines on the line from the minimum to the hop.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instanton_over_exact_on_line: Option<f64>,
    /// Temperature at which the thermal instanton has the energy of the row.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stationary_temperature_k: Option<f64>,
    /// What the rate has for the bends of the two structures where they are close to a line.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub near_line: Option<NearLine>,
    /// Which of the two structures of a linear molecule were a little off their line.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub moved_onto_line: Option<OntoLine>,
    /// What the fourth orders of the bends of the linear structures change in `ln k`, which the
    /// rate does not have.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fourth_order_of_bends: Option<FourthOrders>,
    pub refusal: Option<Refusal>,
}

/// A path of one channel and its logarithm of the rate or of `N(E)`, for one crossing point.
struct Solved {
    log: f64,
    /// With the noise.
    error: Option<f64>,
    /// Not finite where the noise leaves no error, see [`Molecule::deviation_by_minimum`].
    noise: Option<f64>,
    beta: f64,
    next_order: Option<f64>,
    /// What steepest descent leaves of it, for a row at an energy.
    remainder: f64,
    /// Against the exact rate of the harmonic surfaces, or why it is not known. Only for a row at an
    /// energy.
    measured: Option<Result<Measured, String>>,
    /// Where the noise of an engine is known.
    certain: Option<WithoutNoise>,
    /// Distance of the energy to the lowest level of the reactant surface over the width of the
    /// thermal distribution, for a row at an energy.
    widths: Option<f64>,
    /// Logarithm of [`EnergyRecord::time_integral_factor`].
    log_time_factor: Option<f64>,
    /// Of a molecule of two atoms at an energy.
    passages: Passages,
    /// The factor of the rate or of the density of states has it already, and `error` too.
    near_line: NearLine,
    /// Only `error` has it.
    fourth_orders: FourthOrders,
    /// Only `error` has it. For a row at a temperature.
    seam: Option<SeamWidth>,
    /// Set where the integral over the time belongs to another crossing. Only `error` has it.
    without_integral: Option<WithoutIntegral>,
    /// A path at a higher temperature where this one has none, see [`WithoutIntegral`].
    path: LobattoGoldenRate,
    /// `None` where the harmonic surfaces say nothing about the rate, and for a fixed energy.
    miss: Option<Miss>,
    /// The part of the ratio of the harmonic surfaces that the rate has in its integral over the
    /// bends, see [`Channel::log_ratio_of_heavy_atoms`].
    in_bends: f64,
    check: Check,
    excess: Excess,
    /// The instanton of an engine at a temperature on the line from the minimum to its hop, or why
    /// it is not checked there.
    line: Option<Result<LineRatio, SiError>>,
    /// What stands in for the line where it was not checked.
    without_line: Option<WithoutLine>,
    /// What the line adds to the error below and above the rate only.
    beside: [f64; 2],
    /// `None` where both orders of the states agree, or where the rate is not that of the path.
    opposite: Option<OppositeOrders>,
}

/// A product whose minimum is on the other side of that of the reactant than its lowest level.
#[derive(Clone, Copy, Debug, PartialEq)]
struct OppositeOrders {
    /// The minimum of the product relative to that of the reactant.
    minimum: f64,
    /// The same for the lowest vibrational levels.
    level: f64,
    /// Least error of the logarithm of the rate.
    error: f64,
}

impl OppositeOrders {
    fn worst(all: impl Iterator<Item = Self>) -> Option<Self> {
        all.reduce(|a, b| if b.error > a.error { b } else { a })
    }

    fn warning(&self) -> String {
        let place = |energy: f64| {
            let side = if energy < 0.0 { "below" } else { "above" };
            format!("{:.2} kcal/mol {side}", energy.abs() / KCAL_MOL)
        };
        format!(
            "the minima and the lowest vibrational levels of the two states have opposite orders: \
             the minimum of the product is {} that of the reactant, and its lowest level is {} that \
             of the reactant. Two paths can give the rate then, and for the choice between them the \
             error of its logarithm is at least {}",
            place(self.minimum),
            place(self.level),
            (100.0 * self.error).round() / 100.0
        )
    }
}

/// About the largest difference in `ln k` between the paths with and without `shift` in the energy
/// of the product, from `beta`, the time `tau` on the reactant and `S''` of one of them, and the
/// highest frequency of the states.
///
/// The shift changes the action by at most itself times the longest time of the path, which is more
/// than `beta` in the inverted region. It also moves the hop by the shift over `S''`, and `ln S''`
/// changes with this time by at most the frequency. In the cold `S''` is so small that the paths
/// can differ by a factor of 5 where the first part is 0.001.
fn between_paths(shift: f64, [beta, tau]: [f64; 2], curvature: f64, highest: f64) -> f64 {
    let longest = beta.max(tau.abs()).max((beta - tau).abs());
    shift.abs() * (longest + highest / curvature.abs())
}

/// Both states of two atoms along the bond.
struct HeldBond {
    bond: BondStates,
    /// Standard deviation of the slope of a sample.
    slope_noise: f64,
}

/// A row of two atoms from the wave functions along the bond.
struct RowOfABond {
    decay: Probability,
    log_density: f64,
    /// The part of the error that the noise of the forces makes, infinite where it was not
    /// measured.
    noise: Option<f64>,
    /// All other errors.
    left: f64,
}

impl Probability {
    /// What the row is less certain of.
    fn warning(&self, zero_point: f64) -> Option<String> {
        let vanishes = self.vanishes.then(|| {
            "the parts of the overlap cancel each other close to this energy. The rate is so close \
             to zero that only its size is known"
                .to_string()
        });
        let between = self.between.map(|levels| {
            let [lower, upper] = levels.map(|level| bond_level(level, zero_point));
            format!(
                "the energy is between the levels {} and {} of the bond, at {:.2} and {:.2} \
                 kcal/mol. The bond has no state here, and N(E) is that of a bond with another wall \
                 on the side away from the crossing, which has a level at this energy",
                lower.vibrational_quantum_number,
                upper.vibrational_quantum_number,
                lower.energy_kcal_mol,
                upper.energy_kcal_mol
            )
        });
        joined([between, vanishes].into_iter().flatten())
    }
}

fn bond_level(level: Level, zero_point: f64) -> BondLevel {
    BondLevel {
        vibrational_quantum_number: level.number,
        energy_kcal_mol: (level.energy - zero_point) / KCAL_MOL,
    }
}

/// The square of an angular momentum.
fn square_of(momentum: u32) -> f64 {
    f64::from(momentum) * (f64::from(momentum) + 1.0)
}

/// Refusal of an energy at which two atoms have no level, or their product no wave.
fn no_state(state: &str) -> NoResult {
    let reason = format!("the {state} has no state at this energy");
    NoResult::new("no-rate", reason).closed()
}

/// The exact rate of the harmonic surfaces at an energy over that of their instanton.
struct Measured {
    /// Logarithms for the averages with the first ones of the [`WIDTHS`], in `N(E)`.
    flux: Vec<Average>,
    /// The same with the density of states.
    rate: Vec<Average>,
    /// What the error of the row has beside this distance.
    rest: f64,
}

/// Whether the exact rate of the harmonic surfaces confirms a rate. `distances` are its logarithms
/// over the rate for the first ones of the [`WIDTHS`]. A narrower average that depends on the window
/// says nothing about the rate, and one that does not can still be far from it.
fn is_confirmed(distances: &[Average]) -> bool {
    let is_right = |log: f64| within(WRONG, log);
    let mut averages = distances.iter();
    let thermal = averages.next().and_then(Average::steady);
    thermal.is_some_and(is_right)
        && averages.all(|one| one.steady().is_none() || one.own().is_some_and(is_right))
}

/// The error of a row. A distance that is measured on the harmonic surfaces takes the place of the
/// estimate of it. On other surfaces it is an estimate too, and the larger one of both counts.
fn with_measured(estimate: Option<f64>, measured: Option<f64>, harmonic: bool) -> Option<f64> {
    match measured {
        Some(measured) if harmonic => Some(measured),
        Some(measured) => estimate.map(|estimate| estimate.max(measured)),
        None => estimate,
    }
    .filter(|error| error.is_finite())
}

/// What the row of a molecule of two atoms knows of its passages through the crossing.
enum Passages {
    /// Nothing is missing: a temperature, more than one vibration, or an instanton below the
    /// crossing.
    Averaged,
    /// `N(E)` is that of the overlap in [`super::bond`].
    Overlap {
        ln_instanton: f64,
        /// Whether the bond can come back from the product.
        held: bool,
        vanishes: bool,
        between: Option<[Level; 2]>,
    },
    /// Two passages interfere, and the row has only their mean.
    Unknown,
}

impl Passages {
    fn is_overlap(&self) -> bool {
        matches!(self, Self::Overlap { .. })
    }

    /// Whether what the harmonic surfaces say of the path holds for the row. The overlap has the
    /// surfaces themselves, with every crossing and both passages.
    fn needs_harmonic_check(&self) -> bool {
        matches!(self, Self::Overlap { held: true, .. }) || !self.is_overlap()
    }

    fn record(&self, zero_point: f64) -> Option<BondOverlap> {
        let Self::Overlap {
            ln_instanton,
            between,
            ..
        } = self
        else {
            return None;
        };
        let level = |level: Level| bond_level(level, zero_point);
        Some(BondOverlap {
            ln_instanton_probability: Some(*ln_instanton),
            interpolated_between_levels: between.map(|levels| levels.map(level)),
        })
    }

    /// What the row is less certain of.
    fn warning(&self, zero_point: f64) -> Option<String> {
        match self {
            Self::Averaged => None,
            Self::Unknown => Some(
                "the bond passes the crossing twice at this energy, and both passages interfere. \
                 The overlap of the wave functions could not be calculated, so N(E) is the mean, \
                 and the rate can be anything between almost zero and a few times this one"
                    .to_string(),
            ),
            Self::Overlap { vanishes: true, .. } => Some(
                "the passages of the bond through the crossing cancel each other close to this \
                 energy. The rate is so close to zero that only its size is known"
                    .to_string(),
            ),
            Self::Overlap { .. } => {
                let [lower, upper] = self.record(zero_point)?.interpolated_between_levels?;
                Some(format!(
                    "the energy is between the levels {} and {} of the bond, at {:.2} and {:.2} \
                     kcal/mol. The bond has no state here, and N(E) is interpolated between these \
                     two",
                    lower.vibrational_quantum_number,
                    upper.vibrational_quantum_number,
                    lower.energy_kcal_mol,
                    upper.energy_kcal_mol
                ))
            }
        }
    }

    fn is_certain(&self) -> bool {
        matches!(
            self,
            Self::Averaged
                | Self::Overlap {
                    vanishes: false,
                    ..
                }
        )
    }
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
    /// The opposite: the lowest level of the surface that the rate comes from is above that of the
    /// reactant. The rate is too small by at most this logarithm.
    Missing(f64),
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
            Self::Small(_) | Self::Missing(_) | Self::Unknown => return Ok(()),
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

    /// Largest logarithm of the factor between the rate and the one with the states of the
    /// reactant, in either direction.
    fn log_error(self) -> f64 {
        match self {
            Self::Small(log) | Self::Missing(log) => log,
            _ => 0.0,
        }
    }
}

/// What the quadratic surfaces and the images of a path say about its rate.
struct Check {
    /// Set when the molecule can come back from a product that bends down at the crossing point.
    /// A second crossing or a singularity then comes from such a bend, and `quadratic` is an
    /// error.
    held: Option<Held>,
    /// Or why the rate is not compared with these surfaces.
    quadratic: Result<QuadraticCheck, SiError>,
    /// Distance of the path from its farthest image, in bohr.
    image: f64,
    /// Largest distance of an atom from the crossing point at the hop, in bohr, when no path leads
    /// from there to this temperature.
    elsewhere: Option<f64>,
    /// What a second path has to do with the rate.
    second: Option<SecondPath>,
}

/// A product that holds the molecule, so that it comes back to the crossing point.
struct Held {
    /// Return of the correlation function without the vibrations that bend down there. It is above
    /// [`DOUBTFUL_RETURN`], or `None` where the other vibrations have none.
    returned: Option<f64>,
}

struct QuadraticCheck {
    returned: Option<f64>,
    /// The quadratic surface of the product brings the molecule back, but the engine takes it
    /// apart.
    falls_apart: bool,
    integral: Integral,
    /// Logarithm of the integral to the first time where the function has died out, where the
    /// whole integral is missing or depends on its end.
    log_first_pass: Option<f64>,
    /// Logarithm of the leading order at the time of the path of these surfaces.
    log_leading: Option<f64>,
    reactant_bends_down: bool,
}

/// What the integral over the time on the quadratic surfaces has to do with a path.
enum Integral {
    /// Its logarithm, if it converges.
    OfPath(Option<f64>),
    /// A singularity separates the two, and the integral belongs to the path of another crossing.
    OfOtherCrossing(OtherCrossing),
    /// The same, but the molecule does not have the other crossing, by its engines or by its
    /// surfaces in bonds and angles.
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
    /// Whether other surfaces than the quadratic ones say that it is there.
    confirmed: bool,
}

impl QuadraticCheck {
    /// Whether the integral over the time does not belong to the path of the rate.
    fn is_of_another_path(&self) -> bool {
        !matches!(self.integral, Integral::OfPath(_))
    }

    /// Logarithm of the integral at another crossing of the molecule over the instanton.
    fn log_gap(&self) -> Option<f64> {
        match &self.integral {
            Integral::OfOtherCrossing(crossing) => Some(crossing.log_integral - self.log_leading?),
            _ => None,
        }
    }

    /// Logarithm of the instanton over the integral over the time. `None` when the function
    /// returns, because the integral then depends on where it ends.
    fn log_ratio(&self) -> Option<f64> {
        let Integral::OfPath(Some(integral)) = self.integral else {
            return None;
        };
        self.log_leading
            .filter(|_| !self.returns())
            .map(|leading| leading - integral)
    }

    fn returns(&self) -> bool {
        self.returned.is_some_and(|share| share > DOUBTFUL_RETURN)
    }

    /// Whether a singularity separates the path from the integral, and these surfaces do not say
    /// how far the rate is off.
    fn is_beyond_singularity(&self) -> bool {
        match self.integral {
            Integral::Unknown => true,
            Integral::OfOtherCrossing(_) => self.log_leading.is_none(),
            Integral::OfQuadraticSurfacesOnly | Integral::OfPath(_) => false,
        }
    }

    /// The ratio to the whole integral, or that to the first pass where it is missing. The integral
    /// and its leading order have the same surfaces, so it is known for a reactant that bends down
    /// at the crossing point too.
    fn miss(&self) -> Miss {
        let whole = self.log_ratio();
        let first = || Some(self.log_leading? - self.log_first_pass?);
        Miss {
            log_ratio: whole.or_else(first),
            of_first_pass: whole.is_none(),
        }
    }

    /// The integral over the time divided by its leading order. `None` when the function
    /// returns, because the integral then depends on where it ends.
    fn log_factor(&self) -> Option<f64> {
        self.log_ratio().map(|ratio| -ratio)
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
    /// The mean of the factors of the channels.
    time_factor: Option<f64>,
    noise: Option<f64>,
    /// One of them has no error because of the noise, or because it was not measured.
    unknown_error: bool,
    /// `None` where no channel has a [`Measured`], or where one is not compared because its molecule
    /// comes back.
    measured: Option<MeasuredSum>,
    /// The mean of [`Solved::beside`].
    beside: [f64; 2],
    /// The largest [`Solved::least_error`] of the channels. A mean would leave the row less than its
    /// warning says.
    least_error: f64,
}

/// [`Measured`] for the sum of the channels. One without an exact rate counts with the rate of its
/// instanton, and one that lacks the narrow widths with its narrowest average there.
struct MeasuredSum {
    rate: Vec<Average>,
    /// The mean of [`Measured::rest`], with the whole estimate of the error for a channel without an
    /// exact rate. `None` where such a channel has no estimate.
    rest: Option<f64>,
    /// The mean thermal width of the averages.
    thermal: f64,
    /// Part of the rate from the channels with an exact rate.
    share: f64,
}

/// What is known about a structure that has to be the minimum of the reactant or the lowest
/// crossing.
enum Found {
    /// It is there, or an engine shows how far it is from there.
    There,
    /// The point behind the structure of a file, from the gradients and the Hessians of the file.
    Behind {
        behind: Behind,
        point: StationaryPoint,
        /// Height of a crossing in a file above the lowest one behind it, in hartree. Zero for a
        /// minimum.
        height: f64,
    },
    /// The structure of a file is not the point, and the file does not show where that is. It can
    /// show how much its vibrations may be wrong.
    Hidden(Option<Doubted>),
}

impl Found {
    /// The point behind the structure `x` of a file, which `x` and `states` become.
    fn of_file(
        elements: &[String],
        x: &mut Vec<f64>,
        states: &mut [State],
        masses: &[f64],
    ) -> Result<Self, SiError> {
        if valence::is_there(states, masses) {
            return Ok(Self::There);
        }
        let Some(behind) = point_behind(elements, x, states, masses)? else {
            let vibrations = vibrations_without_point(elements, x, states, masses)?;
            return Ok(Self::Hidden(vibrations));
        };
        let point = StationaryPoint {
            moved_angstrom: behind.moved * BOHR_TO_ANGSTROM,
            energy_change_hartree: behind.states[0].energy - states[0].energy,
            gradient_hartree_per_bohr: valence::slope_left(states, masses),
            coordinates_angstrom: (behind.coordinates.chunks_exact(3))
                .map(|atom| [0, 1, 2].map(|axis| atom[axis] * BOHR_TO_ANGSTROM))
                .collect(),
            forces: 0,
            hvps: 0,
        };
        let height = height_on_seam(states, &behind.states, masses);
        x.clone_from(&behind.coordinates);
        states.clone_from_slice(&behind.states);
        Ok(Self::Behind {
            behind,
            point,
            height,
        })
    }

    /// Error of the logarithm of the rate, infinite where it is not known.
    ///
    /// The way to the lowest crossing has the first and the second order of the surfaces. The higher
    /// ones change its energy by less than the way itself as long as the orders get smaller, so the
    /// whole height is the error. For minima the constants of [`Doubted::log_error`] have it.
    fn log_error(&self, beta: f64) -> f64 {
        match self {
            Self::There => 0.0,
            Self::Behind { behind, height, .. } => {
                behind.vibrations.log_error(beta) + beta * height.abs()
            }
            Self::Hidden(Some(vibrations)) => vibrations.log_error(beta),
            Self::Hidden(None) => f64::INFINITY,
        }
    }

    /// Whether the point behind the structure is so far from it that the error cannot be trusted
    /// to hold what the surface there leaves out. The height of a crossing does not count here,
    /// because it holds what the way leaves out also where the way is long.
    fn is_too_far(&self, beta: f64) -> bool {
        matches!(self, Self::Behind { behind, .. }
            if behind.vibrations.log_error(beta) > valence::LARGEST_ERROR)
    }

    fn point(&self) -> Option<&StationaryPoint> {
        match self {
            Self::Behind { point, .. } => Some(point),
            _ => None,
        }
    }

    /// What to do where the structure `name` of a file leaves the rate uncertain.
    fn warning(&self, name: &str, place: &str, beta: f64) -> Option<String> {
        let error = self.log_error(beta);
        let what = match self {
            Self::Behind { point, height, .. } if error > ln_certified(DOUBTFUL_FACTOR) => {
                let lower = match height.abs() / KCAL_MOL {
                    height if height < 0.01 => String::new(),
                    height => format!(" and {height:.2} kcal/mol lower"),
                };
                format!(
                    "the structure of {name} is not optimized well enough: {place} is {:.3} \
                     angstrom away{lower}, and what the gradients and the Hessians of the files \
                     leave open there can change the rate by a factor of {:.1}{}",
                    point.moved_angstrom,
                    exp_certified(error),
                    if self.is_too_far(beta) {
                        " or more, so the rate has no error"
                    } else {
                        ""
                    }
                )
            }
            Self::Hidden(vibrations) => {
                let known = match vibrations {
                    Some(_) => format!(
                        "the rate has the vibrations of the structure and can be wrong by a factor \
                         of {:.1}",
                        exp_certified(error)
                    ),
                    None => {
                        "no error of the rate can be given and the rate is not confirmed".into()
                    }
                };
                format!(
                    "the structure of {name} is not {place}, and the gradients and the Hessians of \
                     the files do not show where that is, so {known}"
                )
            }
            _ => return None,
        };
        Some(format!(
            "{what}. Optimize it with a tighter threshold and calculate the files there, or use \
             engines"
        ))
    }
}

/// Height of the crossing of a file above the lowest one behind it, for the mixture of both states
/// that has no slope there. A gap between the states of the file is not height along the seam and
/// has no part in it. Zero for a minimum.
fn height_on_seam(file: &[State], lowest: &[State], masses: &[f64]) -> f64 {
    let [[a, b], [c, d]] = [file, lowest].map(|states| [states.first(), states.get(1)]);
    let (Some(a), Some(b), Some(c), Some(d)) = (a, b, c, d) else {
        return 0.0;
    };
    let share = valence::seam_share(lowest, masses);
    (1.0 - share) * (a.energy - c.energy) + share * (b.energy - d.energy)
}

/// A molecule with the energies of both states from the minimum of the reactant.
pub(super) struct Molecule {
    elements: Vec<String>,
    /// Of the atoms, in daltons.
    masses_amu: Vec<f64>,
    minimum: Vec<f64>,
    reactant: State,
    frequencies: Vec<f64>,
    /// The same with the noise of the Hessian of the minimum added to it.
    raised_frequencies: Vec<f64>,
    crossing: Vec<f64>,
    /// The reactant and the product at the crossing point.
    crossed: [State; 2],
    /// Without engines the surfaces are quadratic around the crossing point.
    engines: Option<Engines>,
    crossings: Crossings,
    /// Between the wells that share a crossing point. `None` also where nothing is known of it.
    shared: Option<SharedWells>,
    /// From the crossing point to the image that adds a well, and to the nearest one that would add
    /// one if it were the same crossing point. `None` also where a vibration there curves down.
    images: [Option<WayToImage>; 2],
    /// Whether an energy contains the rotation.
    rotates: bool,
    source: Option<StatesSource>,
    /// The minimum of the reactant and the crossing point.
    found: [Found; 2],
    /// Those of them that a linear molecule had a little off its line.
    moved: [Option<Moved>; 2],
    /// Of the bends of those of them that are linear.
    fourth_orders: [Option<FourthOrder>; 2],
    /// The bends at the minimum of the reactant.
    bends: Option<BendPlane>,
    /// See [`Self::lower_well`], once a row asked for it.
    lower: OnceCell<Option<LowerWell>>,
    /// See [`Self::row_on_bonds`], once a row asked for it.
    bonds: OnceCell<Result<Box<LinearBonds>, String>>,
    /// Whether a third state is between the two, whose steps have the harmonic bends.
    has_bridge: bool,
}

struct Engines {
    states: [RefCell<EngineGate>; 2],
    /// A coupling that depends on the geometry, in place of the constant one.
    coupling: Option<StatesReader>,
    /// The same coupling as an engine, for its second derivatives.
    coupling_engine: Option<RefCell<EngineGate>>,
    /// Whether three atoms get the sum over their quantum states.
    sums_states: bool,
    /// Energy of the reactant minimum.
    zero: f64,
    /// The minimum where it is not the geometry of the file, and what noise leaves of the way
    /// to it.
    minimum: Option<StationaryPoint>,
    /// The way from the crossing point of the file to the lowest one.
    crossing: Option<StationaryPoint>,
    left: saddle::Left,
    /// `None` for an engine that knows no second way to a product, and the refusal of a call
    /// that only the measurement needs.
    noise: Result<Option<EngineNoise>, SiError>,
    /// Minimum of the product below the crossing point, once it was looked for.
    product: OnceCell<Option<Well>>,
    /// Energies with gradients that both engines had calculated before the first row.
    first_calls: u64,
    /// Whether the product has a minimum where the molecule holds together, once it was asked.
    holds: OnceCell<bool>,
    /// Whether a relaxation of the product took the molecule apart.
    apart: Cell<bool>,
    /// Energy of the product where a relaxation took the molecule apart, from the minimum of the
    /// reactant.
    opening: Cell<f64>,
    /// The same for the molecule that moves from the crossing point, when it falls apart.
    behind_the_rim: OnceCell<Option<f64>>,
    /// What the energies along the vibrations of the reactant have beside smooth curves, once a
    /// row needed them.
    narrow: OnceCell<Result<Vec<narrow::Rest>, SiError>>,
    /// The surfaces around the minimum of the reactant for an inverted crossing, once a row
    /// needed them.
    fit: RefCell<Option<FittedMolecule>>,
    /// The straight lines from the minimum to the hops of the rows.
    lines: RefCell<Vec<KnownLine>>,
    /// Rays from the minimum of the reactant, once a row at an energy needed them.
    real_well: RefCell<Option<RealWell>>,
    /// The rates from the levels of a straight molecule, once a row needed them, and the inverse
    /// temperatures of all rows that share them.
    straight: RefCell<Option<Result<StraightLevels, SiError>>>,
    betas: RefCell<Vec<f64>>,
    /// The way along the bend of the reactant and of the crossing, or why there is none, once a
    /// row needed it.
    bends: [OnceCell<Result<RefCell<BendIntegral>, SiError>>; 2],
}

impl Engines {
    fn new(states: [RefCell<EngineGate>; 2], zero: f64, first_calls: u64) -> Self {
        Self {
            states,
            coupling: None,
            coupling_engine: None,
            sums_states: false,
            zero,
            minimum: None,
            crossing: None,
            left: saddle::Left::default(),
            noise: Ok(None),
            product: OnceCell::new(),
            first_calls,
            holds: OnceCell::new(),
            apart: Cell::new(false),
            opening: Cell::new(f64::INFINITY),
            behind_the_rim: OnceCell::new(),
            narrow: OnceCell::new(),
            fit: RefCell::new(None),
            lines: RefCell::new(Vec::new()),
            real_well: RefCell::new(None),
            straight: RefCell::new(None),
            betas: RefCell::new(Vec::new()),
            bends: Default::default(),
        }
    }

    /// Energies with gradients that both engines have calculated, also for differences and
    /// for paths that were given up. Only the search for the minimum has calls that are not
    /// in it, and it comes before the first row.
    fn calls(&self) -> u64 {
        self.states.iter().map(|state| state.borrow().calls()).sum()
    }

    /// Energies and gradients of the first `count` states, `None` where one of them fails.
    fn forces_of(&self, count: usize) -> impl FnMut(&[f64]) -> Option<Vec<(f64, Vec<f64>)>> + '_ {
        move |x| {
            let states = self.states.iter().take(count);
            states.map(|state| state.borrow_mut().one(x).ok()).collect()
        }
    }

    /// The fourth order of the bends of a linear structure, and [`FourthOrder::Unknown`] where
    /// the engines fail. `was_moved` says that the energies of the states are not those of the
    /// engines at `x`, because this structure or the one that has the energy zero was moved.
    fn fourth_order(
        &self,
        x: &[f64],
        states: &[State],
        weights: &[f64],
        masses: &[f64],
        was_moved: bool,
    ) -> Result<FourthOrder, SiError> {
        let mut forces = self.forces_of(states.len());
        let mut states = states.to_vec();
        if was_moved {
            let Some(found) = forces(x) else {
                return Ok(FourthOrder::Unknown);
            };
            for (state, (energy, _)) in states.iter_mut().zip(found) {
                state.energy = energy;
            }
        }
        let found = FourthOrder::of_engines(x, &states, weights, masses, &mut forces)?;
        Ok(found.unwrap_or(FourthOrder::Unknown))
    }

    /// Minimum that the product relaxes to from the crossing point. There is none when the
    /// molecule falls apart, or when the engine fails on the way.
    fn product_well(
        &self,
        crossing: &[f64],
        masses: &[f64],
        linear: bool,
        cost: &mut Cost,
    ) -> Option<&Well> {
        let relax = || self.relax_product(crossing, masses, linear, cost);
        self.product.get_or_init(relax).as_ref()
    }

    /// Where the relaxation of the product ends, or `None` where the engine fails or no molecule is
    /// left.
    fn relax_product(
        &self,
        from: &[f64],
        masses: &[f64],
        linear: bool,
        cost: &mut Cost,
    ) -> Option<Well> {
        let engine = &mut *self.states[1].borrow_mut();
        let before = engine.calls();
        let (mut last, mut lowest) = (from.to_vec(), f64::INFINITY);
        let shared = RgpotGate::new(|x: &[f64]| {
            let found = engine.one(x)?;
            last.copy_from_slice(x);
            lowest = lowest.min(found.0);
            Ok(found)
        });
        let motion = ExternalMotion::Molecule { linear };
        let relaxed = relax_downhill(shared, from, motion);
        cost.gradients += (engine.calls() - before) as usize;
        if longest_link(&last) > APART * longest_link(from) {
            self.apart.set(true);
            self.opening.set(self.opening.get().min(lowest - self.zero));
        }
        let (coordinates, report, converged) = relaxed.ok()?;
        // Neither a molecule in pieces nor one with two atoms at the same place is at a minimum.
        if !converged
            && (longest_link(&coordinates) > APART * longest_link(from)
                || closest_atoms(&coordinates) < SHORTEST_BOND)
        {
            return None;
        }
        cost.hessians += 1;
        let mut well = Well {
            energy: report.value - self.zero,
            hessian: engine
                .checked_hessian(&coordinates, FOUR_CALL_STEP_BOHR)
                .ok()?,
            coordinates,
            is_reached: true,
        };
        if !converged {
            cost.gradients += 1;
            let (_, gradient) = engine.one(&well.coordinates).ok()?;
            well.is_reached = well.is_near(&gradient, masses).ok()?;
        }
        Some(well)
    }

    /// Whether the product relaxes from the crossing point to a minimum. A symmetric geometry can
    /// end on a saddle, see [`Self::holds_from`].
    fn product_holds(&self, crossing: &[f64], masses: &[f64], cost: &mut Cost) -> bool {
        let mut look = || {
            let linear = molecule_is_linear(crossing, masses).ok()?;
            let well = self.product_well(crossing, masses, linear, cost)?;
            Some(self.holds_from(well, masses, PUSHES, cost))
        };
        *self.holds.get_or_init(|| look().unwrap_or(false))
    }

    /// Whether the product takes the molecule apart from the crossing point. `false` also when
    /// the engine fails before this is seen.
    fn product_falls_apart(&self, crossing: &[f64], masses: &[f64], cost: &mut Cost) -> bool {
        !self.product_holds(crossing, masses, cost) && self.apart.get()
    }

    /// Whether the product is at a minimum, or reaches one with at most `pushes` along the softest
    /// vibration of a saddle. The two sides of a saddle can differ, and the molecule comes back
    /// from a minimum on either one. A relaxation that stopped early beside a saddle is pushed too:
    /// the way from there only goes down, and its end has to be a minimum in any case.
    fn holds_from(&self, well: &Well, masses: &[f64], pushes: usize, cost: &mut Cost) -> bool {
        let Ok((curvature, push)) = well.softest_vibration(masses) else {
            return false;
        };
        if curvature > 0.0 || pushes == 0 {
            return well.is_reached && curvature > (SOFTEST_WELL * INVERSE_CM).powi(2);
        }
        [1.0, -1.0].into_iter().any(|side| {
            let start = well.coordinates.iter().zip(&push);
            let start: Vec<f64> = start.map(|(x, step)| x + side * step).collect();
            self.relax_product(&start, masses, false, cost)
                .is_some_and(|well| self.holds_from(&well, masses, pushes - 1, cost))
        })
    }
}

/// Noise of the Hessians that the forces of both engines give.
struct EngineNoise {
    minimum: HessianNoise,
    /// Along the path on the reactant and on the product.
    path: [HessianNoise; 2],
}

impl EngineNoise {
    /// The Hessians have the first step also where the products of the measurement needed a
    /// shorter one, which has more noise.
    fn over_the_first_step(mut self, [reactant, product]: [f64; 2]) -> Self {
        let [on_reactant, on_product] = &mut self.path;
        for (noise, share) in [
            (&mut self.minimum, reactant),
            (on_reactant, reactant),
            (on_product, product),
        ] {
            for value in noise.columns.iter_mut().flatten() {
                *value *= share;
            }
        }
        self
    }

    /// Noise of a component of a force at the two structures.
    fn of_a_force(&self) -> f64 {
        let columns = self.path.iter().flat_map(|own| own.columns.concat());
        let entries: Vec<f64> = columns.collect();
        let size = blue_norm2(&entries) / (entries.len() as f64).sqrt();
        // A column is a central difference of two forces.
        size * 2.0_f64.sqrt() * FOUR_CALL_STEP_BOHR
    }

    /// [`HessianNoise::first_order`] of both states where they cross.
    fn first_order(&self, crossed: &[State; 2]) -> f64 {
        let states = self.path.iter().zip(crossed);
        states.fold(1.0, |least, (noise, state)| {
            least.min(noise.first_order(&state.hessian))
        })
    }

    fn measure(
        [reactant, product]: &[RefCell<EngineGate>; 2],
        minimum: &[f64],
        crossing: &[f64],
    ) -> Result<Option<Self>, SiError> {
        let at = |engine: &RefCell<EngineGate>, x: &[f64]| {
            HessianNoise::measure(&mut *engine.borrow_mut(), x)
        };
        let Some(minimum) = at(reactant, minimum)? else {
            return Ok(None);
        };
        let crossed = at(reactant, crossing)?.zip(at(product, crossing)?);
        Ok(crossed.map(|(reactant, product)| Self {
            path: [minimum.with(&reactant), product],
            minimum,
        }))
    }
}

fn closest_atoms(coordinates: &[f64]) -> f64 {
    let atoms: Vec<&[f64]> = coordinates.chunks(3).collect();
    (1..atoms.len())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| distance(atoms[i], atoms[j]))
        .fold(f64::INFINITY, f64::min)
}

/// Longest of the links between the atoms, when each part of the molecule is linked to the rest
/// where they are closest.
fn longest_link(coordinates: &[f64]) -> f64 {
    let atoms: Vec<&[f64]> = coordinates.chunks(3).collect();
    // The distance from the atoms that are linked.
    let mut open: Vec<(usize, f64)> = (1..atoms.len()).map(|i| (i, f64::INFINITY)).collect();
    let (mut last, mut longest) = (0, 0.0_f64);
    while !open.is_empty() {
        for (i, nearest) in &mut open {
            *nearest = nearest.min(distance(atoms[*i], atoms[last]));
        }
        let closest = (0..open.len()).min_by(|a, b| open[*a].1.total_cmp(&open[*b].1));
        let (next, link) = open.swap_remove(closest.unwrap_or(0));
        (last, longest) = (next, longest.max(link));
    }
    longest
}

/// A minimum of an engine, with its energy from the minimum of the reactant.
struct Well {
    coordinates: Vec<f64>,
    energy: f64,
    hessian: Vec<f64>,
    /// `false` where the relaxation stopped too far from a minimum or a saddle, see
    /// [`Self::is_near`].
    is_reached: bool,
}

/// The minimum of the reactant next to `file`, and what noise leaves of the way to it.
///
/// The vibrations change in first order with the distance from the minimum. A file with three
/// decimals so misses the rate by far more than the path does, and its energy does not show it.
fn relaxed_reactant(
    engine: &RefCell<EngineGate>,
    file: &[f64],
    masses: &[f64],
    most: f64,
) -> Result<(Option<StationaryPoint>, Vec<f64>, saddle::Left), SiError> {
    let mut engine = engine.borrow_mut();
    let before = engine.calls();
    let search = saddle::locate_within(
        most,
        Target::Minimum,
        &mut *engine,
        file,
        masses,
        true,
        false,
        None,
        f64::INFINITY,
    )
    .map_err(|error| engine.remedies().added_to_error(error))?;
    let forces = engine.calls() - before;
    let Some(found) = search.found else {
        return Ok((None, file.to_vec(), search.left));
    };
    let (energy, _) = engine.settled(file)?;
    let mut point = found.shift(&found.x, file, energy);
    point.forces = forces;
    Ok((Some(point), found.x, search.left))
}

/// The lowest crossing next to `file` with the way to it, its geometry and the states there. It
/// is the point of the file where the slope along the seam does not get smaller.
///
/// The path finds its own way through the crossing. The rate of classical motion and the harmonic
/// surfaces that check the path belong to the lowest point.
fn lowest_crossing(
    engines: &[RefCell<EngineGate>; 2],
    elements: &[String],
    file: &[f64],
    masses: &[f64],
) -> Result<(Option<StationaryPoint>, Vec<f64>, [State; 2]), SiError> {
    let at = |x: &[f64]| -> Result<[State; 2], SiError> {
        Ok([
            State::of_engine(&engines[0], x)?,
            State::of_engine(&engines[1], x)?,
        ])
    };
    let calls = || -> u64 { engines.iter().map(|engine| engine.borrow().calls()).sum() };
    let given = at(file)?;
    let slope = valence::slope_left(&given, masses);
    let off = valence::left(&given, masses);
    if off <= LOWEST_CROSSING {
        return Ok((None, file.to_vec(), given));
    }
    let before = calls();
    let (mut x, mut states) = (file.to_vec(), given.to_vec());
    let mut best = (off, None);
    for _ in 0..CROSSING_STEPS {
        let Some(behind) = point_behind(elements, &x, &states, masses)? else {
            break;
        };
        (x, states) = (behind.coordinates, behind.states);
        for (state, engine) in states.iter_mut().zip(engines) {
            (state.energy, state.gradient) = engine.borrow_mut().settled(&x)?;
        }
        let left = valence::left(&states, masses);
        let nearer = left < 0.5 * best.0;
        if nearer {
            best = (left, Some(x.clone()));
        }
        if !nearer || left <= LOWEST_CROSSING {
            break;
        }
    }
    let Some(x) = best.1 else {
        return Ok((None, file.to_vec(), given));
    };
    let states = at(&x)?;
    let apart = x.chunks_exact(3).zip(file.chunks_exact(3));
    let apart = apart.map(|(a, b)| blue_norm2(&[a[0] - b[0], a[1] - b[1], a[2] - b[2]]));
    let point = StationaryPoint {
        moved_angstrom: apart.fold(0.0, f64::max) * BOHR_TO_ANGSTROM,
        energy_change_hartree: states[0].energy - given[0].energy,
        gradient_hartree_per_bohr: slope,
        coordinates_angstrom: (x.chunks_exact(3))
            .map(|atom| [0, 1, 2].map(|axis| atom[axis] * BOHR_TO_ANGSTROM))
            .collect(),
        forces: calls() - before,
        hvps: 0,
    };
    Ok((Some(point), x, states))
}

impl Well {
    /// Curvature of the softest vibration in mass-weighted coordinates, and a push of the atoms
    /// along it.
    fn softest_vibration(&self, masses: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let (split, curvatures, modes) = self.vibrations(masses)?;
        let n = curvatures.len();
        let mode: Vec<f64> = modes.iter().step_by(n).copied().collect();
        let rows = split.internal.rows().into_iter().zip(masses);
        let step = rows.map(|(row, mass)| exact_dot_f64(&row.to_vec(), &mode) / mass.sqrt());
        let step: Vec<f64> = step.collect();
        let largest = step.chunks(3).map(blue_norm2).fold(0.0, f64::max);
        let push = step.iter().map(|part| PUSH / largest * part);
        Ok((curvatures[0], push.collect()))
    }

    /// Curvatures and directions of the vibrations in the internal coordinates of the split.
    fn vibrations(&self, masses: &[f64]) -> Result<(RigidSplit, Vec<f64>, Vec<f64>), SiError> {
        let split = RigidSplit::new(&self.coordinates, masses, true)?;
        let matrix = split.reduce(&mass_weighted(&self.hessian, masses)?);
        let (curvatures, modes) = linalg::eigh(&row_major(&matrix), matrix.nrows())?;
        Ok((split, curvatures, modes))
    }

    /// Whether the point with this `gradient` belongs to a minimum or a saddle next to it: the
    /// energy between the two is less than half a quantum of the softest vibration.
    ///
    /// The noise of a semiempirical engine leaves about 1e-4 of that. With noise of 1e-4 eV/Å in
    /// the forces it is at most 1e-3. The Hessian is the limit: with 1e-3 eV/Å its softest
    /// vibration can bend down or be below [`SOFTEST_WELL`] by the noise alone.
    fn is_near(&self, gradient: &[f64], masses: &[f64]) -> Result<bool, SiError> {
        let (split, curvatures, modes) = self.vibrations(masses)?;
        let n = curvatures.len();
        let weighted: Vec<f64> = (gradient.iter().zip(masses))
            .map(|(slope, mass)| slope / mass.sqrt())
            .collect();
        let slopes: Vec<f64> = (split.internal.columns().into_iter())
            .map(|column| exact_dot_f64(&column.to_vec(), &weighted))
            .collect();
        let left = curvatures.iter().enumerate().map(|(k, curvature)| {
            let mode: Vec<f64> = modes.iter().skip(k).step_by(n).copied().collect();
            0.5 * exact_dot_f64(&mode, &slopes).powi(2) / curvature.abs()
        });
        let left = exact_sum_f64(&left.collect::<Vec<_>>());
        let softest = curvatures
            .iter()
            .map(|one| one.abs())
            .fold(f64::INFINITY, f64::min);
        Ok(left < 0.5 * softest.sqrt())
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
                let mut crossing = read_xyz(crossing, Some(masses_amu))?;
                straighten(&mut crossing.coordinates_bohr)?;
                let open = |state: &EngineConfig| {
                    // A free molecule has no periodic images.
                    let check_images = false;
                    // The Hessians are differences of forces, also where the engine has exact
                    // products. Differenced products show the noise of the forces. Their step is
                    // given, because the engine would take a longer one than the Hessians have
                    // where it finds noise.
                    engine_gate(
                        &state.engine,
                        &state.config,
                        Some(HvpMethod::FourCall),
                        Some(FOUR_CALL_STEP_BOHR),
                        check_images,
                        None,
                        &minimum,
                    )
                    .map(|(gate, engine, _)| (RefCell::new(gate), engine))
                };
                let (reactant, product) = (open(reactant)?, open(product)?);
                let states = [reactant.0, product.0];
                let masses = coordinate_masses(masses_amu);
                let handles = [&reactant.1, &product.1];
                let (moved, bottom, left) = with_shorter_steps(&handles, || {
                    relaxed_reactant(
                        &states[0],
                        &minimum.coordinates_bohr,
                        &masses,
                        saddle::FARTHEST,
                    )
                })?;
                let well = State::of_engine(&states[0], &bottom)?;
                let given = &crossing.coordinates_bohr;
                let (lowest, at_crossing, crossed) =
                    lowest_crossing(&states, &crossing.symbols, given, &masses)?;
                let zero = well.energy;
                let noise = with_shorter_steps(&handles, || {
                    let noise = EngineNoise::measure(&states, &bottom, &at_crossing)?;
                    let shares = [step_share(handles[0])?, step_share(handles[1])?];
                    Ok(noise.map(|noise| noise.over_the_first_step(shares)))
                });
                let first_calls = force_calls(&reactant.1)? + force_calls(&product.1)?;
                let engines = Engines {
                    minimum: moved,
                    crossing: lowest,
                    left,
                    noise,
                    ..Engines::new(states, zero, first_calls)
                };
                Self::new(
                    masses_amu,
                    (minimum.symbols, bottom, well),
                    (crossing.symbols, at_crossing, crossed),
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
                let product = SurfacePoint::read(product)?;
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
                let masses = coordinate_masses(masses_amu);
                require_own_minimum(&minimum, &reactant, &masses)?;
                let mut well = [State::of_point(minimum.clone())];
                let mut crossed = [reactant.clone(), product].map(State::of_point);
                let crossing = &mut reactant.coordinates_bohr;
                if crossing_height_kcal_mol.is_some() {
                    crossed[1].energy = crossed[0].energy;
                }
                let elements = &minimum.elements;
                let found = [
                    Found::of_file(elements, &mut minimum.coordinates_bohr, &mut well, &masses)?,
                    Found::of_file(elements, crossing, &mut crossed, &masses)?,
                ];
                let [mut well] = well;
                let bends = angle_forces(&minimum.coordinates_bohr, &well, &masses)?;
                if let Some(bends) = bends {
                    bends.require_curved(elements)?;
                }
                let depth = match found[0].point() {
                    Some(point) => -point.energy_change_hartree,
                    None => {
                        let (depth, _) = height_of_minimum(
                            &minimum.coordinates_bohr,
                            &well.gradient,
                            &well.hessian,
                            &masses,
                            true,
                        )?;
                        well.energy -= depth;
                        depth
                    }
                };
                if depth.abs() > LARGEST_DEPTH {
                    return Err(SiError::value(format!(
                        "the geometry of the reactant is {:.2} kcal/mol above the minimum of its \
                         quadratic surface, and at most {:.2} is accepted",
                        depth / KCAL_MOL,
                        LARGEST_DEPTH / KCAL_MOL
                    )));
                }
                let in_files = (crossed[0].energy - well.energy) / KCAL_MOL;
                if let Some(height) = crossing_height_kcal_mol {
                    let energy = well.energy + height * KCAL_MOL;
                    crossed.iter_mut().for_each(|state| state.energy = energy);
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
                        well,
                    ),
                    (
                        reactant.elements.clone(),
                        reactant.coordinates_bohr.clone(),
                        crossed,
                    ),
                    None,
                )
                .map(|molecule| Self { found, ..molecule })
            }
        }
    }

    /// Two diabatic states of a potlibc surface, and their coupling at the crossing point.
    pub fn of_states(
        masses_amu: &[f64],
        config: &PotlibcStatesConfig,
    ) -> Result<(Self, f64), SiError> {
        let mut read = PotlibcStates::read(masses_amu, config)?;
        straighten(&mut read.minimum)?;
        straighten(&mut read.crossing)?;
        let (minimum, crossing) = (read.minimum.clone(), read.crossing.clone());
        let well = read.second_order(Part::Reactant, &minimum)?;
        let reactant = read.second_order(Part::Reactant, &crossing)?;
        let product = read.second_order(Part::Product, &crossing)?;
        let reader = read.reader();
        let coupling = |x: &[f64]| reader.energy(Part::Coupling, x);
        let couplings = [coupling(&minimum)?, coupling(&crossing)?];
        let source = StatesSource {
            surface: config.surface.clone(),
            reactant: config.reactant,
            product: config.product,
            charge: read.charge,
            minimum_bohr: minimum.clone(),
            crossing_bohr: crossing.clone(),
            coupling_at_minimum_cm1: couplings[0] / INVERSE_CM,
            coupling_at_crossing_cm1: couplings[1] / INVERSE_CM,
        };
        let [first, second, third] = read.parts;
        let engines = Engines {
            coupling: Some(reader),
            coupling_engine: Some(RefCell::new(third)),
            sums_states: config.state_sum,
            ..Engines::new([first, second].map(RefCell::new), well.energy, 0)
        };
        let mut molecule = Self::new(
            masses_amu,
            (read.symbols.clone(), minimum, State::of_states(well)),
            (
                read.symbols,
                crossing,
                [reactant, product].map(State::of_states),
            ),
            Some(engines),
        )?;
        molecule.source = Some(source);
        Ok((molecule, couplings[1]))
    }

    fn new(
        masses_amu: &[f64],
        (elements, mut minimum, mut reactant): (Vec<String>, Vec<f64>, State),
        (at_crossing, mut crossing, mut crossed): (Vec<String>, Vec<f64>, [State; 2]),
        mut engines: Option<Engines>,
    ) -> Result<Self, SiError> {
        if elements != at_crossing {
            return Err(SiError::value(
                "the minimum and the crossing point need the same atoms in the same order",
            ));
        }
        if masses_amu.len() != elements.len() {
            return Err(mass_count());
        }
        if crossed[0].is_parallel_to(&crossed[1]) {
            return Err(SiError::value(
                "the reactant and the product have the same gradient and the same Hessian at the \
                 crossing point, so they are one state or do not cross",
            ));
        }
        let masses = coordinate_masses(masses_amu);
        let plane = plane_of_minimum(&minimum, &reactant.hessian, &masses)?;
        let off_line = [plane.and_then(|plane| plane.off_line()), None];
        let at_minimum = off_line[0]
            .map(|pair| {
                let states = std::slice::from_mut(&mut reactant);
                Moved::onto_line(&mut minimum, states, &[1.0], pair.curvatures)
            })
            .transpose()?;
        if let (Some(engines), Some(moved)) = (&mut engines, &at_minimum) {
            engines.zero += moved.energy;
        }
        let (plane, share) = plane_of_crossing(&crossing, &crossed, &masses)?;
        let off_line = [off_line[0], plane.and_then(|plane| plane.off_line())];
        let shares = [share, 1.0 - share];
        let at_crossing = off_line[1]
            .map(|pair| Moved::onto_line(&mut crossing, &mut crossed, &shares, pair.curvatures))
            .transpose()?;
        let fourth_order = |place: usize, x: &[f64], states: &[State], weights: &[f64]| {
            if x.len() < 9 || !MolecularLine::through(x)?.is_linear() {
                return Ok(None);
            }
            let pair = off_line[place];
            match &engines {
                Some(engines) => {
                    let was_moved = off_line[..=place].iter().any(Option::is_some);
                    engines.fourth_order(x, states, weights, &masses, was_moved)
                }
                None => Ok(FourthOrder::of_file(pair)),
            }
            .map(Some)
        };
        let calls_before = engines.as_ref().map_or(0, Engines::calls);
        let fourth_orders = [
            fourth_order(0, &minimum, std::slice::from_ref(&reactant), &[1.0])?,
            fourth_order(1, &crossing, &crossed, &shares)?,
        ];
        if let Some(engines) = &mut engines {
            engines.first_calls += engines.calls() - calls_before;
        }
        for state in &mut crossed {
            state.energy -= reactant.energy;
        }
        reactant.energy = 0.0;
        // A structure that is not quite optimized has less symmetry than its minimum. That of an
        // engine is already relaxed.
        let bottom = match engines {
            Some(_) => minimum.clone(),
            None => harmonic_minimum(&minimum, &reactant.gradient, &reactant.hessian, &masses)?,
        };
        let well = (&minimum[..], &bottom[..], &reactant.hessian[..]);
        let gradients = crossed.each_ref().map(|state| &state.gradient[..]);
        let hessians = crossed.each_ref().map(|state| &state.hessian[..]);
        let both = CrossingStates {
            gradients,
            hessians,
        };
        let crossings = equivalent_crossings(&elements, masses_amu, well, &crossing, both)?;
        let shared = match crossings.wells {
            1 => None,
            _ => SharedWells::new(&crossing, &masses, crossed[0].energy, gradients, hessians)?,
        };
        let step = crossings.shared.as_ref().map(|image| &image.step);
        let nearest = (crossings.undecided_sharing.as_ref()).map(|(_, step)| step);
        let images = [step, nearest].map(|step| {
            let known = |_: &[f64]| Ok(crossed.to_vec());
            let vibrations = Vibrations::new(&crossing, &masses, &known).ok();
            let modes = step.zip(vibrations);
            modes.map(|(step, seam)| WayToImage::new(step, &masses, seam.modes()))
        });
        let mut molecule = Self {
            elements,
            masses_amu: masses_amu.to_vec(),
            minimum,
            reactant,
            frequencies: Vec::new(),
            raised_frequencies: Vec::new(),
            crossing,
            crossed,
            engines,
            crossings,
            shared,
            images,
            rotates: false,
            source: None,
            found: [Found::There, Found::There],
            moved: [at_minimum, at_crossing],
            fourth_orders,
            bends: None,
            lower: OnceCell::new(),
            bonds: OnceCell::new(),
            has_bridge: false,
        };
        molecule.bends = plane_of_minimum(&molecule.minimum, &molecule.reactant.hessian, &masses)?;
        // The frequencies do not depend on the temperature.
        let (partition, _) = reactant_partition(&molecule.well(), &masses, 1.0, 1.0, true)?;
        molecule.frequencies = partition.frequencies;
        let State {
            gradient, hessian, ..
        } = &molecule.reactant;
        let raised = raised_by_noise(&molecule.minimum, gradient, hessian, &masses)?;
        let well = ReactantWell {
            hessian: &raised,
            ..molecule.well()
        };
        let (partition, _) = reactant_partition(&well, &masses, 1.0, 1.0, true)?;
        molecule.raised_frequencies = partition.frequencies;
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

    /// Change of the zero-point energy of the reactant by the noise of its Hessian.
    fn zero_point_noise(&self) -> f64 {
        let pairs = self.raised_frequencies.iter().zip(&self.frequencies);
        0.5 * exact_sum_f64(&pairs.map(|(raised, w)| raised - w).collect::<Vec<_>>())
    }

    /// Change of `ln Z_R` by the noise of the Hessian of the reactant. The integral over all angles
    /// is over the classical part of the same frequencies, which has no noise then.
    fn partition_noise(&self, beta: f64, over_all_angles: bool) -> f64 {
        let [raised, log] = [&self.raised_frequencies, &self.frequencies]
            .map(|omega| log_vibrational_partition(omega, beta));
        let pairs = self.raised_frequencies.iter().zip(&self.frequencies);
        let classical = pairs.filter(|_| over_all_angles);
        let classical: Vec<f64> = classical
            .map(|(raised, w)| ln_certified(raised / w))
            .collect();
        let rest = [raised, -log, -beta * self.zero_point_noise()];
        (exact_sum_f64(&rest) + exact_sum_f64(&classical)).abs()
    }

    pub fn summary(&self) -> MoleculeSummary {
        let [reactant, product] = [0, 1].map(|state| self.crossed[state].energy);
        let engines = self.engines.as_ref();
        MoleculeSummary {
            elements: self.elements.clone(),
            masses_amu: self.masses_amu.clone(),
            minimum: (self.found[0].point())
                .or(engines.and_then(|engines| engines.minimum.as_ref()))
                .cloned(),
            crossing: (self.found[1].point())
                .or(engines.and_then(|engines| engines.crossing.as_ref()))
                .cloned(),
            reactant_frequencies_cm1: self.frequencies.iter().map(|w| w / INVERSE_CM).collect(),
            crossing_height_kcal_mol: reactant / KCAL_MOL,
            crossing_gap_kcal_mol: (product - reactant) / KCAL_MOL,
            engine_calls: self.engines.as_ref().map(|engines| engines.first_calls),
            source: self.source.clone(),
        }
    }

    pub fn engine_calls(&self) -> Option<u64> {
        self.engines.as_ref().map(Engines::calls)
    }

    fn engine_calls_since(&self, before: Option<u64>) -> Option<u64> {
        self.engine_calls()
            .zip(before)
            .map(|(now, before)| now - before)
    }

    /// Error of the logarithm of the rate from the minimum of an engine, however large it is, or
    /// the refusal of a geometry that is not the minimum at this temperature. The energy of a
    /// quadratic surface is already the one of its minimum, and the error is that of the vibrations
    /// there and at the crossing point.
    fn minimum_error(&self, beta: f64) -> Result<f64, SiError> {
        self.require_reactant_bend(beta)?;
        self.minimum_error_beside_the_bend(beta)
    }

    /// [`Self::minimum_error`] of a rate that has the integral over the bend of the reactant, which
    /// can be flat.
    fn minimum_error_beside_the_bend(&self, beta: f64) -> Result<f64, SiError> {
        let moved = self.moved.iter().flatten();
        let onto_line: f64 = moved.map(|moved| moved.log_error(beta)).sum();
        let Some(engines) = &self.engines else {
            return Ok(self.file_error(beta) + onto_line);
        };
        let State {
            gradient, hessian, ..
        } = &self.reactant;
        let masses = coordinate_masses(&self.masses_amu);
        minimum_offset(&self.minimum, gradient, hessian, &masses, beta, true)?;
        engines.left.error(beta).map(|error| error + onto_line)
    }

    /// The part of [`Self::minimum_error`] from noise that is large enough to be named in a
    /// warning and to count in `noise_bar`, and zero elsewhere.
    fn unsure_minimum(&self, beta: f64) -> f64 {
        let engines = self.engines.as_ref();
        engines.map_or(0.0, |engines| engines.left.large(beta))
    }

    fn minimum_warning(&self, beta: f64) -> Option<String> {
        let unsure = self.unsure_minimum(beta);
        (unsure > 0.0).then(|| {
            format!(
                "the noise of the forces hides where the minimum of the reactant is, which can \
                 change the rate by a factor of {:.2}. noise_bar contains that, and forces with \
                 less noise make it smaller",
                exp_certified(unsure)
            )
        })
    }

    /// The softest bend of a straight reactant at its minimum.
    fn reactant_bend(&self, beta: f64) -> Result<Option<Bend>, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let bends = angle_forces(&self.minimum, &self.reactant, &masses)?;
        AngleForces::softest(bends.as_slice(), &[beta])
    }

    /// The integral over the bend of the reactant (0) or the crossing (1) of three atoms on
    /// engines, over that of the harmonic bend and the turn. An error is the reason why the rate
    /// keeps these two. The way along the bend stays for the next temperature.
    fn over_all_angles(
        &self,
        channel: &Channel<'_>,
        place: usize,
        beta: f64,
    ) -> Result<AlmostStraight, SiError> {
        let engines = self.engines.as_ref().ok_or_else(no_engine)?;
        if self.elements.len() != 3 || self.has_bridge {
            return Err(SiError::value(
                "only the rate of three atoms between two states has the integral over the bend",
            ));
        }
        let look = |which: usize, x: &[f64]| engines.states[which].borrow_mut().one(x);
        // The refusal of a crossing point depends on the temperature, so it does not stay.
        let in_crossing = match (place, engines.bends[place].get()) {
            (1, None) => self.classical(channel, beta, 1.0)?.seam_frequencies,
            _ => Vec::new(),
        };
        let way = engines.bends[place].get_or_init(|| {
            let own_masses = coordinate_masses(&self.masses_amu);
            let share = channel.share;
            let structure = match place {
                0 => Vibrating {
                    x: &self.minimum,
                    states: std::slice::from_ref(&self.reactant),
                    share: 1.0,
                    bend: self.reactant_bend(1.0)?.map(|bend| bend.stiffness()),
                    masses: &own_masses,
                    frequencies: Some(&self.frequencies),
                },
                _ => Vibrating {
                    x: &self.crossing,
                    states: &self.crossed,
                    share,
                    bend: (channel.bend_of_crossing([share, 1.0 - share])?)
                        .map(|bend| bend.stiffness()),
                    masses: &channel.masses,
                    frequencies: Some(&in_crossing),
                },
            };
            BendIntegral::new(&structure, &look).map(RefCell::new)
        });
        let quantum = channel.planes()[place].map(BendPlane::quantum);
        let mut way = way.as_ref().map_err(SiError::clone)?.borrow_mut();
        way.factor(beta, quantum, &look)
    }

    /// How many vibrations are the bend of three atoms, at the reactant or in the crossing. A linear
    /// structure has two.
    fn number_of_bends(&self, place: usize) -> usize {
        if self.elements.len() != 3 {
            return 0;
        }
        let linear = |channels: Vec<Channel>| channels[0].moments[place].is_none();
        match self.channels(Rotation::Without).map(linear) {
            Ok(true) => 2,
            Ok(false) => 1,
            Err(_) => 0,
        }
    }

    /// The integrals over the bends of both structures. The rate has both or none, because the
    /// harmonic bends have errors of the same kind that cancel in part.
    fn bends_over_all_angles(&self, channel: &Channel<'_>, beta: f64) -> Option<NearLine> {
        // The bonds end their valley in the crossing more often.
        let crossing = self.over_all_angles(channel, 1, beta).ok()?;
        let reactant = self.over_all_angles(channel, 0, beta).ok()?;
        Some(NearLine::over_all_angles([reactant, crossing]))
    }

    /// Refuses a straight reactant whose harmonic bend is wider than the sphere.
    fn require_reactant_bend(&self, beta: f64) -> Result<(), SiError> {
        match self.reactant_bend(beta)? {
            Some(bend) => bend.require(0, &self.elements),
            None => Ok(()),
        }
    }

    /// Error of the logarithm of the rate from structures of files that are not optimized well,
    /// infinite where the points behind them are not known well enough for one.
    fn file_error(&self, beta: f64) -> f64 {
        let known = |found: &Found| match found {
            _ if found.is_too_far(beta) => f64::INFINITY,
            _ => found.log_error(beta),
        };
        self.found.iter().map(known).sum()
    }

    /// Whether the structures or their bends make the rate only approximate.
    fn is_doubtful(&self, power: f64, beta: f64) -> bool {
        let error = power * self.file_error(beta);
        let hidden = self
            .found
            .iter()
            .any(|found| matches!(found, Found::Hidden(_)));
        hidden
            || error > valence::LARGEST_ERROR
            || fourth_order::is_doubtful(&self.fourth_orders, beta)
    }

    /// Why the noise of the engines is not known.
    fn unmeasured_noise(&self) -> Option<&SiError> {
        self.engines.as_ref()?.noise.as_ref().err()
    }

    /// Standard deviation of one energy of the reactant and of the product, zero where it was not
    /// measured. The first is that of the energy that all others count from.
    fn energy_noise(&self) -> [f64; 2] {
        match self.engines.as_ref().map(|engines| &engines.noise) {
            Some(Ok(Some(noise))) => noise.path.each_ref().map(HessianNoise::of_an_energy),
            _ => [0.0; 2],
        }
    }

    /// Standard deviation of a number that `of` takes from the Hessian of the minimum. `None`
    /// without the noise of an engine, and infinite where the noise was not measured or where a
    /// Hessian with noise has no such number.
    fn deviation_by_minimum(
        &self,
        of: impl Fn(&ReactantWell<'_>) -> Result<f64, SiError>,
    ) -> Result<Option<f64>, SiError> {
        let noise = match self.engines.as_ref().map(|engines| &engines.noise) {
            None | Some(Ok(None)) => return Ok(None),
            Some(Err(_)) => return Ok(Some(f64::INFINITY)),
            Some(Ok(Some(noise))) => noise,
        };
        let hessian = &self.reactant.hessian;
        let (scale, mut signs) = (noise.minimum.first_order(hessian), Signs::new(2));
        let exact = of(&self.well())?;
        let changes = (0..DRAWS)
            .map(|_| {
                let change = noise.minimum.draw(&mut signs, scale);
                let noisy: Vec<f64> = hessian.iter().zip(change).map(|(h, c)| h + c).collect();
                let well = ReactantWell {
                    hessian: &noisy,
                    ..self.well()
                };
                Ok(of(&well)? - exact)
            })
            .collect();
        Ok(Some(deviation_of(changes, scale)))
    }

    /// Standard deviation of the energy of the lowest level of the reactant, from which the energies
    /// count, as for [`Self::deviation_by_minimum`].
    fn deviation_of_the_lowest_level(&self) -> Result<Option<f64>, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let of_vibrations = self.deviation_by_minimum(|well| {
            let (partition, _) = reactant_partition(well, &masses, 1.0, 1.0, true)?;
            Ok(0.5 * exact_sum_f64(&partition.frequencies))
        })?;
        Ok(of_vibrations.map(|own| blue_norm2(&[own, self.energy_noise()[0]])))
    }

    /// Change of the logarithm of a rate by its `bends` at the minimum with the Hessian of `well`.
    fn change_by_bends(
        &self,
        bends: Option<&BendSlopes>,
        well: &ReactantWell<'_>,
    ) -> Result<f64, SiError> {
        let Some(bends) = bends else {
            return Ok(0.0);
        };
        let masses = coordinate_masses(&self.masses_amu);
        bends.change(plane_of_minimum(&self.minimum, well.hessian, &masses)?.as_ref())
    }

    /// Standard deviation of what a rate has from the bends in the crossing, by the noise of the
    /// Hessians of both states there. `masses` are those of the coordinates in the crossing.
    fn deviation_by_crossing(
        &self,
        masses: &[f64],
        bends: &BendSlopes,
    ) -> Result<Option<f64>, SiError> {
        let noise = match self.engines.as_ref().map(|engines| &engines.noise) {
            None | Some(Ok(None)) => return Ok(None),
            Some(Err(_)) => return Ok(Some(f64::INFINITY)),
            Some(Ok(Some(noise))) => noise,
        };
        let (scale, mut signs) = (noise.first_order(&self.crossed), Signs::new(5));
        let changes = (0..DRAWS)
            .map(|_| {
                let mut noisy = self.crossed.clone();
                for (state, noise) in noisy.iter_mut().zip(&noise.path) {
                    let change = noise.draw(&mut signs, scale);
                    state
                        .hessian
                        .iter_mut()
                        .zip(change)
                        .for_each(|(h, c)| *h += c);
                }
                let (plane, _) = plane_of_crossing(&self.crossing, &noisy, masses)?;
                bends.change(plane.as_ref())
            })
            .collect();
        Ok(Some(deviation_of(changes, scale)))
    }

    /// Standard deviation of the logarithm of `N(E)` or of the rate, the larger one, by the
    /// noise of the energy and of the Hessian of the minimum. The energy counts from its lowest
    /// level, and the rate has the density of states too, with its `bends`.
    fn deviation_at_energy(
        &self,
        energy: f64,
        rotation: Rotation,
        beta: f64,
        bends: Option<&BendSlopes>,
    ) -> Result<Option<f64>, SiError> {
        let masses = coordinate_masses(&self.masses_amu);
        let turning = Rotor::of_atoms(&self.minimum, &masses)?.log_partition(rotation)?;
        let logs = |well: &ReactantWell<'_>| -> Result<[f64; 2], SiError> {
            let (partition, _) = reactant_partition(well, &masses, 1.0, 1.0, true)?;
            let probability = 0.5 * beta * exact_sum_f64(&partition.frequencies);
            let density = thermal_density(self.modes(), energy, &|beta| {
                log_vibrational_partition(&partition.frequencies, beta) + turning(beta)
            })?;
            let of_bends = self.change_by_bends(bends, well)?;
            Ok([probability, probability - density.log + of_bends])
        };
        let probability = self.deviation_by_minimum(|well| Ok(logs(well)?[0]))?;
        let rate = self.deviation_by_minimum(|well| Ok(logs(well)?[1]))?;
        let of_energy = beta * self.energy_noise()[0];
        Ok(probability
            .zip(rate)
            .map(|(a, b)| blue_norm2(&[a.max(b), of_energy])))
    }

    /// Standard deviation of `ln(k Z)` by the noise of the energies and Hessians along `path`, but
    /// not of the energy of the minimum, which all paths have in common. It is infinite and
    /// `None` as for [`Self::deviation_by_minimum`].
    fn deviation_by_path(&self, path: &LobattoGoldenRate) -> Option<f64> {
        let Ok(noise) = &self.engines.as_ref()?.noise else {
            return Some(f64::INFINITY);
        };
        let noise = noise.as_ref()?;
        let scale = noise.first_order(&self.crossed);
        let mut signs = Signs::new(3);
        let mut draw = |state: usize| noise.path[state].draw(&mut signs, scale);
        let changes = path.changes_by_hessian_noise(DRAWS, &mut draw);
        let [reactant, product] = self.energy_noise();
        let of_energies = path.orbit.action_error(reactant.max(product));
        Some(blue_norm2(&[deviation_of(changes, scale), of_energies]))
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

    pub fn has_engines(&self) -> bool {
        self.engines.is_some()
    }

    /// Places where a state is known to second order, from the crossing point on. The energies
    /// are from the minimum of the reactant.
    pub fn crossed(&self, which: usize) -> (Vec<f64>, State) {
        (self.crossing.clone(), self.crossed[which].clone())
    }

    /// The minimum of the reactant below a place on a path from it. Its atoms have the order of
    /// the crossing point, where like atoms can have traded places.
    pub fn reactant_below(&self, from: &[f64]) -> Result<(Vec<f64>, State), SiError> {
        let engines = self.engines.as_ref().ok_or_else(no_engine)?;
        let masses = coordinate_masses(&self.masses_amu);
        let (_, found, _) = relaxed_reactant(&engines.states[0], from, &masses, WAY_DOWN)?;
        let mut own = self.minimum.clone();
        rgmin::align_rigid(&mut own, &found, None, [false; 3]);
        if distance(&own, &found) < SAME_MINIMUM {
            return Ok((self.minimum.clone(), self.reactant.clone()));
        }
        let state = self.second_order(0, &found)?;
        Ok((found, state))
    }

    /// A state of the engines at `x`.
    pub fn second_order(&self, which: usize, x: &[f64]) -> Result<State, SiError> {
        let engines = self.engines.as_ref().ok_or_else(no_engine)?;
        let mut state = State::of_engine(&engines.states[which], x)?;
        state.energy -= engines.zero;
        Ok(state)
    }

    /// The same without a Hessian.
    pub fn slope(&self, which: usize, x: &[f64]) -> Result<(f64, Vec<f64>), SiError> {
        let engines = self.engines.as_ref().ok_or_else(no_engine)?;
        let (energy, gradient) = engines.states[which].borrow_mut().settled(x)?;
        Ok((energy - engines.zero, gradient))
    }

    /// The coupling at `x` with its derivatives, or `None` when it is one number.
    pub fn coupling_second_order(&self, x: &[f64]) -> Result<Option<State>, SiError> {
        let engines = self.engines.as_ref();
        let engine = engines.and_then(|engines| engines.coupling_engine.as_ref());
        engine.map(|engine| State::of_engine(engine, x)).transpose()
    }

    /// The same without the second derivatives.
    pub fn coupling_slope(&self, x: &[f64]) -> Result<Option<(f64, Vec<f64>)>, SiError> {
        let engines = self.engines.as_ref();
        let reader = engines.and_then(|engines| engines.coupling.as_ref());
        reader
            .map(|reader| reader.energy_and_gradient(Part::Coupling, x))
            .transpose()
    }

    /// What to know about a geometry that is almost linear, when the rate has no factor for its
    /// bends.
    fn almost_linear(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Option<String> {
        let near_lines: Vec<NearLine> = (solved.iter().flatten().flatten())
            .map(|own| own.near_line)
            .collect();
        let known = |of: fn(&NearLine) -> bool| !near_lines.is_empty() && near_lines.iter().all(of);
        let places = [
            (
                "the reactant minimum",
                &self.minimum,
                known(|own| own.reactant.is_some()),
            ),
            (
                "the crossing point",
                &self.crossing,
                known(|own| own.crossing.is_some()),
            ),
        ];
        let open: Vec<_> = (places.into_iter())
            .filter(|(_, _, known)| !known)
            .map(|(name, x, _)| (name, x))
            .collect();
        line::warning(&open)
    }

    /// Whether the engines have a coupling, which an integral over a bend needs.
    fn has_coupling(&self) -> bool {
        let engines = self.engines.as_ref();
        engines.is_some_and(|engines| engines.coupling.is_some())
    }

    /// Refuses a rate whose bends need an integral.
    fn require_bends(&self, beta: f64) -> Result<(), SiError> {
        for channel in self.channels(Rotation::Without)? {
            channel.near_line(beta, false)?;
        }
        Ok(())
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

    /// The same for all crossing points of the kind, in atomic units of time.
    fn classical_rate(
        &self,
        channel: &Channel<'_>,
        beta: f64,
        coupling: f64,
    ) -> Result<f64, SiError> {
        let rate = self.classical(channel, beta, coupling)?;
        Ok(rate.na_tst_rate * self.crossings.ways(channel.kind))
    }

    /// Error of the logarithm of a rate for the parabolas around the wells that share a crossing
    /// point. Infinite where nothing is known of the way between them.
    fn between_wells(&self, beta: f64) -> f64 {
        match (self.crossings.wells, &self.shared) {
            (1, _) => 0.0,
            (_, Some(shared)) => shared.ln_error(beta),
            (_, None) => f64::INFINITY,
        }
    }

    /// Why the wells at the crossing point may be more or fewer than the rate has, with the change
    /// of its logarithm then.
    fn doubtful_wells(&self, beta: f64) -> Vec<(f64, String)> {
        let wells = self.crossings.wells;
        let widths = |which: usize| self.images[which].as_ref().map(|way| way.widths(beta));
        let mut doubts = Vec::new();
        if let Some(image) = self.crossings.shared.as_ref().filter(|_| wells > 1) {
            let other = format!(
                "If each well has a crossing of its own, the rate is {wells} times too small"
            );
            if let Some(change) = image.other_force {
                doubts.push((
                    ln_certified(wells as f64),
                    format!(
                        "the crossing point counts for {wells} equal wells of the reactant, but the \
                         swap of equal atoms that makes them changes a force there by {:.0} %. {other}",
                        100.0 * change
                    ),
                ));
            } else if let Some(widths) = widths(0).filter(|widths| *widths > SAME_IMAGE) {
                doubts.push((
                    ln_certified(wells as f64),
                    format!(
                        "the crossing point counts for {wells} equal wells of the reactant, but its \
                         image is {widths:.1} times the width of the vibrations away. {other}"
                    ),
                ));
            }
        }
        if let Some(change) = self.crossings.undecided_force {
            doubts.push((
                std::f64::consts::LN_2,
                format!(
                    "a swap of equal atoms leaves the crossing point as it is, but it changes a \
                     force there by {:.0} % and counts as making no other well of the reactant. If \
                     that is an error of the forces, other wells share the crossing point and the \
                     rate is at least twice too large",
                    100.0 * change
                ),
            ));
        }
        if let Some((away, _)) = self.crossings.undecided_sharing {
            if let Some(widths) = widths(1).filter(|widths| *widths < OTHER_IMAGE) {
                doubts.push((
                    std::f64::consts::LN_2,
                    format!(
                        "an image of the crossing point is {away:.2} bohr away and counts as another \
                         one, but that is only {widths:.1} times the width of the vibrations. If it \
                         is the same one, other wells share it and the rate is at least twice too \
                         large"
                    ),
                ));
            }
        }
        doubts
    }

    /// Error of the logarithm of a rate from the wells that share a crossing point.
    fn sharing_error(&self, beta: f64) -> f64 {
        let doubts = self.doubtful_wells(beta).into_iter();
        self.between_wells(beta) + doubts.map(|(error, _)| error).fold(0.0, f64::max)
    }

    /// The same from all other wells of equal atoms: those that share a crossing point, and those
    /// that count as one minimum.
    fn wells_error(&self, beta: f64) -> f64 {
        self.sharing_error(beta) + self.crossings.ln_of_wells(beta)
    }

    /// Whether the images of the minimum can change the rate too much for a row that is `ok`.
    fn wells_may_meet(&self, beta: f64) -> bool {
        self.crossings.ln_of_wells(beta) > WELLS_THAT_MEET
    }

    /// What a row says about images of the minimum that count as the minimum itself.
    fn meeting_warning(&self, beta: f64) -> Option<String> {
        let error = self.crossings.ln_of_wells(beta);
        if error <= WELLS_THAT_ADD {
            return None;
        }
        let energy = self.crossings.largest_link();
        let image = if energy.is_finite() {
            // Rounded up, so that it is never zero.
            let energy = (100.0 * energy / KCAL_MOL - 1e-6).ceil() / 100.0;
            format!("an image of it that is up to {energy:.2} kcal/mol higher")
        } else {
            "another minimum".to_string()
        };
        let source = match self.engines {
            Some(_) => "The Hessian does",
            None => "The files do",
        };
        Some(format!(
            "the minimum may not be symmetric: a swap of equal atoms or a reflection makes {image} \
             on its harmonic surface. If they are separate wells of a symmetric surface, the rate \
             is up to {:.2} times too large, because the partition function has only one of them. \
             {source} not tell this from an optimization that stopped early, so the error has \
             {error:.2} in ln k for it. To decide it, minimize again with symmetry \
             or with tighter limits",
            exp_certified(error)
        ))
    }

    /// The inverse temperature with the largest of these errors in a row, where it needs a warning.
    fn open_wells(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<f64> {
        let solved = solved.iter().flatten().flatten();
        let errors = solved.map(|own| (self.sharing_error(own.beta), own.beta));
        let largest = errors.max_by(|(a, _), (b, _)| a.total_cmp(b));
        largest
            .filter(|(error, _)| *error > ln_certified(DOUBTFUL_FACTOR))
            .map(|(_, beta)| beta)
    }

    /// Whether [`Self::wells_may_meet`] at the temperature of a rate in the row.
    fn any_wells_may_meet(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
        let mut solved = solved.iter().flatten().flatten();
        solved.any(|own| self.wells_may_meet(own.beta))
    }

    /// Whether the quadratic surface of the crossing point makes the bends of a linear molecule too
    /// stiff. A straight step of a bend stretches the bonds too, and a crossing point that pulls on a
    /// bond takes that for a larger force constant of the bend. Both lowest levels do not give the
    /// size of this, because the bend has many states below `k_B T`.
    fn has_stiff_bends(&self) -> bool {
        self.engines.is_none() && self.elements.len() > 2 && self.is_linear()
    }

    /// Whether the minimum and the crossing point are both on a line.
    fn is_linear(&self) -> bool {
        let masses = coordinate_masses(&self.masses_amu);
        let on_line = |x: &[f64]| molecule_is_linear(x, &masses).unwrap_or(false);
        on_line(&self.minimum) && on_line(&self.crossing)
    }

    /// The part of the error from energies where only one of the two quadratic surfaces of the
    /// reactant has states. An engine has one surface, and the bound of [`Channel::excess_of_path`]
    /// is only for the warning. For a linear molecule see [`Self::has_stiff_bends`].
    fn states_error(&self, excess: Excess) -> f64 {
        if self.engines.is_some() || self.has_stiff_bends() {
            0.0
        } else {
            excess.log_error()
        }
    }

    /// Whether this part is too large for a row that is `ok`.
    fn states_are_open(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
        let mut solved = solved.iter().flatten().flatten();
        solved.any(|own| self.states_error(own.excess) > OPEN_LEVELS)
    }

    /// What a row says about such an error.
    fn wells_warning(&self, beta: f64) -> String {
        let wells = self.crossings.wells;
        let error = self.between_wells(beta);
        let mut warnings = Vec::new();
        if !error.is_finite() {
            warnings.push(format!(
                "{wells} equal wells of the reactant share each crossing point. The reactant surface \
                 does not fall to them from there, so nothing is known about the way between them \
                 and the rate has no error"
            ));
        } else if error > ln_certified(DOUBTFUL_FACTOR) {
            warnings.push(format!(
                "{wells} equal wells of the reactant share each crossing point. The rate takes them \
                 as harmonic, and it can be wrong by a factor of {:.1} for the way between them",
                exp_certified(error)
            ));
        }
        let doubts = self.doubtful_wells(beta).into_iter();
        warnings.extend(doubts.map(|(_, text)| text));
        warnings.join("; ")
    }

    /// [`Self::classical_rate`] with what its bends change close to a line. That of the crossing is
    /// the second number, because an integral over the bend takes its place.
    fn classical_parts(
        &self,
        channel: &Channel<'_>,
        beta: f64,
        coupling: f64,
        over_all_angles: Option<NearLine>,
    ) -> Result<[f64; 2], SiError> {
        let rate = self.classical_rate(channel, beta, coupling)?;
        let near_line = match over_all_angles {
            Some(near_line) => near_line,
            None => channel.near_line(beta, self.has_coupling())?,
        };
        let [reactant, crossing] = [near_line.reactant, near_line.crossing]
            .map(|bend| exp_certified(bend.unwrap_or_default().ln_factor));
        Ok([rate / reactant, crossing])
    }

    /// The seam of files whose structures are bent. Engines have surfaces of any order, and a
    /// structure on a line has bends of its own.
    fn flat_seam(&self, masses: &[f64]) -> Result<Option<FlatSeam>, SiError> {
        if self.engines.is_some() || self.elements.len() < 3 {
            return Ok(None);
        }
        let crossing = (&self.crossing[..], &self.crossed);
        let minimum = (&self.minimum[..], &self.reactant.hessian[..]);
        let frame = Frame::new(&self.crossing, masses, 6)?;
        let mut turning = Turning {
            frame: &frame,
            energy: self.crossed[0].energy,
            gradient: &self.crossed[0].gradient,
            hessian: &self.crossed[0].hessian,
        };
        let found = turning.evaluate(&self.minimum, 1, self.minimum.len(), 2);
        let surface = (!frame.was_lost()).then_some(found);
        let surface = (surface.as_ref())
            .and_then(|found| Some((found.gradient.as_deref()?, found.hessian.as_deref()?)));
        match valence::bent(&self.elements, crossing, minimum, surface, masses)? {
            Some(bent) => FlatSeam::new(bent),
            None => Ok(None),
        }
    }

    /// What the rate at this temperature leaves out. An engine without a coupling of its own
    /// takes too long for the energies. `hop` is the geometry of the hop, or the crossing point
    /// when there are several paths.
    fn reach(&self, beta: f64, hop: &[f64], over_all_angles: bool) -> Option<ReachRecord> {
        let engines = self.engines.as_ref()?;
        let coupling = engines.coupling.as_ref()?;
        let look = || {
            let masses = coordinate_masses(&self.masses_amu);
            let around = |count: usize| {
                move |x: &[f64]| {
                    let states = engines.states[..count].iter();
                    states.map(|engine| State::of_engine(engine, x)).collect()
                }
            };
            let (reactant, both) = (around(1), around(2));
            let at = |x: &[f64]| coupling.energy(Part::Coupling, x);
            let well = Vibrations::new(&self.minimum, &masses, &reactant)?;
            let seam = Vibrations::new(&self.crossing, &masses, &both)?;
            let kinds = self.channels(Rotation::Without)?;
            let (_, product) = kinds[0].lowest_levels(&mut Cost::default());
            let above = |level: f64| beta * (level - (seam.lowest_level() - engines.zero));
            let bend = match self.crossings.kinds.as_slice() {
                [_] => seam.free_bend(beta, &at),
                _ => Err(SiError::value(
                    "the masses are not the same in all crossings",
                )),
            };
            // The two bends of a linear molecule are the softest vibrations.
            let covered = if matches!(bend, Ok(Some(_))) { 2 } else { 0 };
            let in_sum = self.over_all_angles(&kinds[0], 0, beta).is_ok();
            let around = || {
                let (reactant, _) = well.look(beta, None, 0)?;
                let (crossing, coupling) = seam.look(beta, Some((&at, at(hop)?)), covered)?;
                // Without the bends whose energies an integral over all angles has.
                let of_reactant = |has_integral: bool| {
                    let bends = well.bends(self.number_of_bends(0));
                    let left = reactant.iter().zip(bends);
                    Departure::largest(left.filter(|(_, bend)| !(has_integral && *bend)))
                };
                let bends = seam.bends(self.number_of_bends(1)).into_iter();
                let in_crossing = crossing.iter().zip(bends.skip(covered));
                Ok(Around {
                    reactant: of_reactant(over_all_angles),
                    reactant_of_sum: of_reactant(in_sum),
                    crossing: Departure::largest(
                        in_crossing.filter(|(_, bend)| !(over_all_angles && *bend)),
                    ),
                    coupling,
                })
            };
            Ok(ReachRecord::new(
                around(),
                bend,
                product.map(|(_, level)| above(level)),
            ))
        };
        Some(look().unwrap_or_else(|error: SiError| ReachRecord::new(Err(error), Ok(None), None)))
    }

    /// What a sum over quantum states has over the harmonic partition function of the reactant. An
    /// error is the reason why there is none, and a warning is that of a wide bend. The factor is
    /// that of the integral over its bend, which the last number says, or else of a reactant that is
    /// almost straight. The crossing is in the sum as it is.
    fn reactant_of_sum(
        &self,
        beta: f64,
    ) -> Result<(Option<String>, Option<AlmostStraight>, bool), SiError> {
        self.minimum_error_beside_the_bend(beta)?;
        let masses = coordinate_masses(&self.masses_amu);
        reactant_partition(&self.well(), &masses, beta, 1.0, true)?;
        if let Some(channel) = self.channels(Rotation::Without)?.first() {
            if let Ok(factor) = self.over_all_angles(channel, 0, beta) {
                return Ok((None, Some(factor), true));
            }
        }
        self.require_reactant_bend(beta)?;
        let bend = self.reactant_bend(beta)?.filter(Bend::is_wide);
        let channels = self.channels(Rotation::Without)?;
        let [reactant, crossing] = channels[0].planes();
        let factor = match reactant {
            Some(reactant) => reactant.alone(crossing, beta)?,
            None => None,
        };
        let warning = bend.map(|bend| bend.warning(0, &self.elements));
        Ok((warning, factor, false))
    }

    /// The sum over the quantum states of three atoms, with a warning where its
    /// error is not known.
    fn state_sum(&self, beta: f64) -> Option<Result<(StateSum, Option<String>), SiError>> {
        let engines = self.engines.as_ref()?;
        let (coupling, true) = (engines.coupling.as_ref()?, engines.sums_states) else {
            return None;
        };
        let masses = <[f64; 3]>::try_from(&self.masses_amu[..]).ok()?;
        let molecule = ThreeAtoms {
            elements: &self.elements,
            masses: masses.map(|mass| mass * AMU_TO_AU),
            minimum: &self.minimum,
            crossing: &self.crossing,
            frequencies: &self.frequencies,
            zero: engines.zero,
            states: &|geometries| coupling.energies(geometries),
        };
        let _one_thread = BlasThreadScope::new(1);
        let sum = || {
            let (bend, factor, over_all_angles) = self.reactant_of_sum(beta)?;
            let sum = molecule.rate(beta, factor, over_all_angles)?;
            let bend = bend.filter(|_| !sum.reactant_levels);
            // The states of a lower well are in the sum also where it is not on the way.
            let on_the_way = self.lower_well(beta, &mut Cost::default()).cloned();
            let (energy, place) = &sum.lowest;
            let on_the_grid = LowerWell::new(&self.minimum, place, *energy);
            let well = on_the_way.or(on_the_grid.filter(|well| well.counts(beta)));
            let well = well.map(|well| well.warning(&self.elements, beta));
            let open = joined(bend.into_iter().chain(well));
            Ok((sum, open))
        };
        Some(sum())
    }

    /// The row of a temperature from its instanton, with the paths. A crossing whose product has
    /// no state is not among them. A row that has the instanton only beside its rate does not
    /// `check` it on the line to the hop, and does not look for narrow features.
    fn row_of_paths(
        &self,
        temperature: f64,
        coupling: f64,
        check: bool,
    ) -> (GoldenRecord, Vec<Crossed<'_>>) {
        let beta = 1.0 / (KB_HARTREE * temperature);
        let (record, mut crossed) = self.from_the_minimum(temperature, coupling, check);
        // Known from the calls of this row.
        let Some(well) =
            (self.lower.get().and_then(Option::as_ref)).filter(|well| well.counts(beta))
        else {
            return (record, crossed);
        };
        for one in &mut crossed {
            one.is_open = true;
        }
        let warning = well.warning(&self.elements, beta);
        (record.above_a_well(warning), crossed)
    }

    /// [`Self::row_of_paths`] without a look at other wells of the reactant.
    fn from_the_minimum(
        &self,
        temperature: f64,
        coupling: f64,
        check: bool,
    ) -> (GoldenRecord, Vec<Crossed<'_>>) {
        let started = Instant::now();
        let calls_before = self.engine_calls();
        let beta = 1.0 / (KB_HARTREE * temperature);
        let per_second = ln_certified(AU_TIME_S);
        let mut cost = Cost::default();
        let mut newton_steps = 0;
        let masses = coordinate_masses(&self.masses_amu);
        let log_partition = |well: &ReactantWell<'_>| {
            reactant_partition(well, &masses, beta, 1.0, true).map(|(partition, _)| partition)
        };
        // The integral over real time has the bends on its contour.
        let over_all_angles = self.channels(Rotation::Without).ok().and_then(|channels| {
            let instanton = !self.has_time_integral(&channels, &mut cost);
            let channel = channels.first().filter(|_| instanton)?;
            self.bends_over_all_angles(channel, beta)
        });
        let left = match over_all_angles {
            Some(_) => self.minimum_error_beside_the_bend(beta),
            None => self.minimum_error(beta),
        };
        let prepared = left.and_then(|left| {
            let of_energy = beta * self.energy_noise()[0];
            let noise = self
                .deviation_by_minimum(|well| {
                    let partition = log_partition(well)?;
                    // The integral is over the classical part of the same frequencies.
                    let own = partition.frequencies.iter();
                    let classical = own.filter(|_| over_all_angles.is_some());
                    let classical: Vec<f64> = classical.map(|w| ln_certified(*w)).collect();
                    Ok(partition.log + exact_sum_f64(&classical))
                })?
                .map(|of_hessian| blue_norm2(&[of_hessian, of_energy]));
            Ok((
                self.channels(Rotation::Without)?,
                log_partition(&self.well())?,
                left,
                noise,
            ))
        });
        if prepared.is_ok() {
            self.lower_well(beta, &mut cost);
        }
        // The integral over real time has the first pass only, like an instanton.
        let held = |cost: &mut Cost| {
            let mut channels = prepared.iter().flat_map(|(channels, ..)| channels);
            channels.find_map(|own| own.comes_back(beta, cost))
        };
        let sum_of = |rates: &[[f64; 2]], bend: Option<f64>| {
            let rates = rates.iter();
            let rates = rates.map(|[rate, crossing]| rate * bend.unwrap_or(*crossing));
            exact_sum_f64(&rates.collect::<Vec<_>>())
        };
        let inverted = prepared.as_ref().ok().and_then(|(channels, ..)| {
            let parts = channels.iter();
            let parts = parts.map(|own| self.classical_parts(own, beta, coupling, None));
            let classical = parts.collect::<Result<Vec<_>, SiError>>();
            let found = self.inverted_rate(channels, beta, coupling, &mut cost)?;
            Some((found, classical.map(|parts| sum_of(&parts, None))))
        });
        let unknown = match inverted {
            Some((Ok(found), classical)) => {
                let classical = classical.map(|rate| rate / exp_certified(per_second));
                let found = found.with_return(held(&mut cost));
                return (
                    self.inverted_row(found, classical, started, temperature, calls_before),
                    Vec::new(),
                );
            }
            Some((Err(unsure), _)) => Some(unsure),
            None => None,
        };
        // The levels of a straight molecule are its rate, and the instanton is beside them.
        let has_levels =
            check && matches!(self.straight_levels(beta), Some((_, Ok(_)))) && prepared.is_ok();
        let (mut solved, mut classical) = match &prepared {
            Err(error) => (Err(NoResult::from(error.clone())), Err(error.clone())),
            Ok((channels, partition, left, at_minimum)) => {
                let solve = |channel: &Channel<'_>| -> Result<Solved, NoResult> {
                    let past_the_end = |coldest: f64| {
                        channel.past_the_end(beta, coupling, coldest, |warm| {
                            let own = reactant_partition(&self.well(), &masses, warm, 1.0, true);
                            own.map(|(partition, _)| partition.log)
                        })
                    };
                    let near_line = match over_all_angles {
                        Some(near_line) => near_line,
                        None => channel.near_line(beta, self.has_coupling())?,
                    };
                    let ended = channel.end_of_path(beta).map(past_the_end).transpose()?;
                    let found = match ended {
                        Some(past) => Err(past),
                        None => {
                            channel.require_path(beta)?;
                            match instanton(channel, beta, coupling) {
                                Ok(path) => Ok(path),
                                Err(refusal) => {
                                    let lost = channel.lost_at(beta).or_else(|| {
                                        channel.is_without_integral(beta).then_some(beta)
                                    });
                                    let Some(coldest) = lost else {
                                        return Err(refusal.into());
                                    };
                                    Err(past_the_end(coldest).map_err(|_| refusal)?)
                                }
                            }
                        }
                    };
                    let leading_of_rate = found.as_ref().err().map(|past| past.log_leading);
                    let (path, log_rate, without_integral) = match found {
                        Err(past) => (past.path, past.log_rate, Some(past.open)),
                        Ok(path) => {
                            let log_rate =
                                path.log_rate_times_zr - partition.log + channel.log_extra_turn();
                            let open = channel.without_integral(log_rate, beta, coupling)?;
                            (path, log_rate, open)
                        }
                    };
                    let has_ended = without_integral.is_some_and(|open| !open.has_path());
                    let near_line = channel.along_path(near_line, &path, [beta; 2])?;
                    if !self.has_coupling() {
                        near_line.require_bends(&self.elements)?;
                    }
                    let excess = if has_ended {
                        Excess::Small(0.0)
                    } else {
                        channel.excess(&path, beta, coupling)
                    };
                    excess.require_states()?;
                    cost.gradients += path.calls.gradients;
                    cost.hessians += path.calls.hessians;
                    newton_steps += path.orbit.iterations();
                    let along = self.deviation_by_path(&path);
                    let follows = self.has_coupling();
                    let needed = needed(channel.planes(), beta);
                    let bends = channel.bend_slopes(&near_line, needed, [beta; 2], follows)?;
                    let at_minimum = match &bends {
                        Some([bends, _]) => {
                            let of_hessian = self.deviation_by_minimum(|well| {
                                let of_bends = self.change_by_bends(Some(bends), well)?;
                                Ok(log_partition(well)?.log - of_bends)
                            })?;
                            let of_energy = beta * self.energy_noise()[0];
                            of_hessian.map(|own| blue_norm2(&[own, of_energy]))
                        }
                        None => *at_minimum,
                    };
                    let of_bends = channel.deviation_by_bends(bends.as_ref())?;
                    let noise = along
                        .zip(at_minimum)
                        .map(|(a, b)| bar_from_samples(DIRECTIONS, &[a, b, of_bends]));
                    // The crossing follows below, where its bend is known.
                    let of_bend = near_line.reactant.unwrap_or_default();
                    let mut checked = channel.check(&path, beta, &mut cost);
                    if let Some(log_leading) = leading_of_rate {
                        checked.quadratic = channel.check_past_the_end(beta, log_leading);
                    }
                    let in_bends = over_all_angles
                        .and_then(|_| channel.log_ratio_of_heavy_atoms(beta))
                        .unwrap_or(0.0);
                    let miss = channel.miss(&checked).map(|miss| miss.beside(in_bends));
                    let open = miss.map_or(0.0, Miss::log_error);
                    let of_path = without_integral.map_or(0.0, WithoutIntegral::ln_error);
                    let noise_at_minimum = self.partition_noise(beta, over_all_angles.is_some());
                    let errors = partition.rounding + left + noise.unwrap_or(0.0) + of_path;
                    let line = check
                        .then(|| self.line_ratio(channel, &path, beta, &mut cost))
                        .flatten();
                    let without_line = line
                        .as_ref()
                        .filter(|line| line.is_err() && self.modes() != 1 && !has_levels)
                        .map(|_| self.without_line(channel, beta, coupling, &mut cost));
                    let ByTheLine {
                        correction,
                        error: missed,
                        beside,
                    } = match (&line, &without_line) {
                        (Some(Ok(line)), _) => self.by_the_line(*line)?,
                        (_, Some(without)) => self.by_the_line_of(without)?,
                        _ => ByTheLine::default(),
                    };
                    let error = path.error.total().map(|error| {
                        let states = self.states_error(excess);
                        error + errors + noise_at_minimum + open + missed + states
                    });
                    let seam = channel.seam.as_ref().map(|seam| seam.at(beta, error));
                    let open_seam = seam.and_then(|seam| seam.ln_error).unwrap_or(0.0);
                    Ok(Solved {
                        log: log_rate - per_second - of_bend.ln_factor - correction,
                        error: error
                            .map(|error| error + open_seam)
                            .filter(|error| error.is_finite()),
                        noise: noise.map(|noise| noise + self.unsure_minimum(beta)),
                        beta,
                        next_order: None,
                        remainder: 0.0,
                        measured: None,
                        certain: None,
                        widths: None,
                        log_time_factor: None,
                        passages: Passages::Averaged,
                        near_line,
                        fourth_orders: FourthOrders::default(),
                        seam,
                        without_integral,
                        miss,
                        in_bends,
                        check: checked,
                        excess,
                        // A correction makes the rate of two atoms the exact one.
                        opposite: (channel.opposite_orders(&path, beta, CHOICE_OF_PATH))
                            .filter(|_| correction == 0.0),
                        path,
                        line,
                        without_line,
                        beside,
                    })
                };
                let solved: Vec<_> = channels.iter().map(solve).collect();
                let classical: Result<Vec<[f64; 2]>, SiError> = channels
                    .iter()
                    .map(|own| {
                        if !self.has_coupling() && over_all_angles.is_none() {
                            own.require_classical_bend(own.near_line(beta, false)?, beta)?;
                        }
                        self.classical_parts(own, beta, coupling, over_all_angles)
                    })
                    .collect();
                (Ok(solved), classical)
            }
        };
        self.refuse_far_from_integral(&mut solved);
        let total = self.total(&solved);
        let hop = self
            .single(&solved)
            .map(|solved| solved.path.orbit.hop().to_vec());
        let hop = hop.as_deref().unwrap_or(&self.crossing);
        let reach = total
            .as_ref()
            .ok()
            .and_then(|_| self.reach(beta, hop, over_all_angles.is_some()));
        let bend = reach.as_ref().and_then(|reach| reach.bend);
        let harmonic = bend.is_none() && over_all_angles.is_none();
        if harmonic && self.has_coupling() && solved.is_ok() {
            if let Err(error) = self.require_bends(beta) {
                solved = Err(NoResult::from(error.clone()));
                classical = classical.and(Err(error));
            }
            let mut paths = solved.iter().flatten().flatten();
            let straight = paths.try_for_each(|own| own.near_line.require_bends(&self.elements));
            if let Err(error) = straight {
                solved = Err(NoResult::from(error));
            }
            classical = classical.and_then(|rates| {
                for channel in self.channels(Rotation::Without)? {
                    channel.require_classical_bend(channel.near_line(beta, false)?, beta)?;
                }
                Ok(rates)
            });
        }
        for solved in solved.iter_mut().flatten().flatten() {
            let (factor, error) = match bend {
                Some(bend) => {
                    // The integral has the whole bend, and the harmonic one leaves nothing open.
                    solved.near_line = solved.near_line.without_crossing();
                    (bend.ln_factor, bend.ln_error)
                }
                None => (solved.near_line.crossing.unwrap_or_default().ln_factor, 0.0),
            };
            solved.log += factor;
            solved.fourth_orders =
                FourthOrders::new(&self.fourth_orders, &solved.near_line, beta, bend.is_some());
            let of_bends = solved.near_line.ln_error();
            let of_wells = self.wells_error(beta);
            // The bonds next to the integral are harmonic, and two wells of three atoms are apart
            // along the bonds. So both errors are for the same stretch.
            let open = match over_all_angles {
                Some(_) => of_bends.max(of_wells),
                None => of_bends + of_wells,
            };
            let error = error + open + solved.fourth_orders.ln_error;
            solved.error = (solved.error.map(|known| known + error)).filter(|sum| sum.is_finite());
            // The error of a rate whose molecule comes back stays unknown.
            if let Some(reach) = reach.as_ref().filter(|_| !solved.comes_back()) {
                let known = solved.error.zip(reach.error_of_the_rate());
                solved.error = known.map(|(error, left_out)| error + left_out);
            }
        }
        let total = self.total(&solved);
        let classical = classical.map(|rates| {
            let whole = bend.map(|bend| exp_certified(bend.ln_factor));
            sum_of(&rates, whole) * exp_certified(-per_second)
        });
        let found = total.as_ref().ok();
        let opening = found.and_then(|_| self.next_to_the_opening(beta, &mut cost));
        let narrow = (found.filter(|_| check))
            .and_then(|_| self.narrow_feature(beta, over_all_angles.is_some(), &mut cost));
        let may_be_far = opening.is_some() || narrow.is_some();
        let best = unknown.as_ref().filter(|_| found.is_none());
        let best = best.and_then(|unsure| {
            let exact = check.then(|| self.exact_of_bond(beta, coupling, &mut cost));
            exact
                .flatten()
                .map(|exact| self.without_an_instanton(unsure, exact, beta))
                .or_else(|| {
                    let channels = prepared.iter().flat_map(|(channels, ..)| channels);
                    let near_line = channels
                        .filter_map(|own| own.near_line(beta, false).ok())
                        .next();
                    let best = self.best_contour(unsure, beta)?;
                    Some(best.with_bends(near_line.unwrap_or_default()))
                })
        });
        if let Some(best) = best {
            let best = best.with_return(held(&mut cost));
            return (
                self.inverted_row(best, classical, started, temperature, calls_before),
                Vec::new(),
            );
        }
        // The integral says how far an instanton can be off. The status is that of the side with the
        // larger error.
        let beside = found.map_or([0.0; 2], |total| total.beside);
        let sides = found.and_then(|total| {
            let least = |error: f64| match &unknown {
                Some(unsure) => unsure.error(total.log).max(error),
                None => error.max(total.least_error),
            };
            let own = match &unknown {
                Some(_) if !is_of_another_path(&solved) => total.error.unwrap_or(0.0),
                _ => total.error?,
            };
            Some(beside.map(|more| least(own + more)))
        });
        let error = sides.map(|[below, above]| below.max(above));
        let far_by_line =
            beside != [0.0; 2] && error.is_some_and(|error| error > valence::LARGEST_ERROR);
        let ln_rate_error = error
            .filter(|_| !comes_back(&solved) && !is_unconfirmed(&solved) && !may_be_far)
            .filter(|_| !has_unknown_error(&solved) && !has_unknown_width(&solved));
        let single = self.single(&solved);
        let rate = found.map(|total| exp_certified(total.log));
        let classical_rate = classical.as_ref().ok().copied();
        let record = GoldenRecord {
            temperature_k: temperature,
            status: match found {
                None => "refused",
                Some(total) if total.unknown_error => "approximate",
                Some(_) if reach.as_ref().is_some_and(|reach| reach.approximate) => "approximate",
                Some(_)
                    if comes_back(&solved) || rests_above(&solved) || unknown.is_some() =>
                {
                    "approximate"
                }
                Some(_) if is_unconfirmed(&solved) => "approximate",
                Some(_) if open_bends(&solved).is_some() || may_be_far => "approximate",
                Some(_) if self.open_wells(&solved).is_some() => "approximate",
                Some(_) if self.any_wells_may_meet(&solved) => "approximate",
                Some(_) if is_of_another_path(&solved) => "approximate",
                Some(_) if self.states_are_open(&solved) => "approximate",
                Some(_) if self.has_stiff_bends() => "approximate",
                Some(_) if misses(&solved, error) || self.is_far_from_integral(&solved) => {
                    "approximate"
                }
                Some(_) if self.is_doubtful(1.0, beta) || large_bends(&solved) => "approximate",
                Some(_) if !self.inverted_is_right(&solved) => "approximate",
                Some(_) if !self.is_right_on_the_line(&solved) => "approximate",
                Some(_) if far_by_line || has_no_line(&solved) => "approximate",
                Some(_) if self.bent_and_light().is_some() => "approximate",
                Some(_) if has_flat_seam(&solved) => "approximate",
                Some(_) if without_integral(&solved).next().is_some() => "approximate",
                Some(_) => "ok",
            },
            integral_over_leading: None,
            correlation_return: found.and_then(|_| largest_return(&solved)),
            harmonic_ratio_to_exact: found.and_then(|_| self.ratio_to_exact(&solved)),
            ratio_to_classical: rate
                .zip(classical_rate)
                .filter(|_| found.is_some_and(|total| !total.unknown_error))
                .map(|(rate, other)| rate / other),
            exact_ratio_to_classical: None,
            rate_per_s: rate,
            exact_rate_per_s: None,
            classical_rate_per_s: classical_rate,
            ln_rate: found.map(|total| total.log),
            ln_rate_error,
            ln_rate_range: None,
            noise_bar: found.and_then(|total| total.noise),
            action: single.and_then(Solved::action),
            product_time_fraction: single.and_then(Solved::product_share),
            newton_steps: found.map(|_| newton_steps),
            gradients: found.map(|_| cost.gradients),
            hessians: found.map(|_| cost.hessians),
            engine_calls: self.engine_calls_since(calls_before),
            warning: joined(
                (found
                    .and_then(|total| {
                        let missing = unknown.as_ref().map(|unsure| {
                            format!(
                                "the crossing is inverted, where an instanton can miss the rate by far, \
                                 and the integral over real time has no result: {}",
                                unsure.reason
                            )
                        });
                        let own = self.warning(&solved, total, ln_rate_error.is_some());
                        joined(missing.into_iter().chain(own))
                    })
                    .into_iter())
                .chain(opening)
                .chain(narrow)
                .chain(self.almost_linear(&solved)),
            ),
            refusal: total.as_ref().err().cloned(),
            exact_refusal: Some(no_exact_result().refusal()),
            classical_refusal: classical.as_ref().err().map(|error| Refusal {
                kind: refusal_kind(error).to_string(),
                reason: error.to_string(),
            }),
            channels: Some(self.records(&solved, |solved| solved.log)),
            paths: None,
            target_met: unknown.as_ref().map(|_| false),
            time_integral: unknown.map(|unsure| TimeIntegralRecord::new(&Err(unsure), None, beta)),
            level_mean: None,
            straight_levels: None,
            linear_bonds: None,
            reach,
            state_sum: None,
            level_average: None,
            wall_seconds: started.elapsed().as_secs_f64(),
        };
        let record = GoldenRecord {
            ln_rate_range: (sides.zip(record.ln_rate))
                .filter(|([below, above], _)| below != above && record.ln_rate_error.is_some())
                .map(|([below, above], log)| [log - below, log + above]),
            ..record
        };
        let has_paths =
            record.refusal.is_none() && without_integral(&solved).all(WithoutIntegral::has_path);
        let crossed = match (has_paths, prepared, solved) {
            (true, Ok((channels, ..)), Ok(solved)) => channels
                .into_iter()
                .zip(solved)
                .filter_map(|(channel, solved)| {
                    let solved = solved.ok()?;
                    Some(Crossed {
                        log_rate: solved.log
                            + per_second
                            + ln_certified(self.crossings.ways(channel.kind)),
                        log_internal: channel.log_internal_flux(&solved.path, beta)
                            - channel.log_bends(1, beta),
                        log_ratio_to_exact: solved.log_ratio_to_exact(),
                        is_open: solved.near_line.has_soft_bend(),
                        path: solved.path,
                        channel,
                    })
                })
                .collect(),
            _ => Vec::new(),
        };
        (record.with_a_number(), crossed)
    }

    #[cfg(test)]
    fn energy_row(
        &self,
        energy_kcal_mol: f64,
        angular_momentum: Option<u32>,
        coupling: f64,
    ) -> EnergyRecord {
        let mut rows = self.energy_rows([(energy_kcal_mol, angular_momentum)], coupling);
        rows.remove(0)
    }

    /// The rows of these energies and angular momenta. The thermal paths of their lowest levels
    /// belong to all of them, and the first row that needs one has its calls.
    pub fn energy_rows(
        &self,
        energies: impl IntoIterator<Item = (f64, Option<u32>)>,
        coupling: f64,
    ) -> Vec<EnergyRecord> {
        let rows: Vec<_> = energies.into_iter().collect();
        let highest = rows
            .iter()
            .fold(0.0, |most: f64, (energy, _)| most.max(*energy));
        let mut apart = SeparateLevels {
            highest: highest * KCAL_MOL + 0.5 * exact_sum_f64(&self.frequencies),
            fastest: (rows.iter().filter_map(|(_, momentum)| *momentum))
                .max()
                .unwrap_or(0),
            ..SeparateLevels::default()
        };
        (rows.into_iter())
            .map(|(energy, momentum)| self.row_at_energy(energy, momentum, coupling, &mut apart))
            .collect()
    }

    fn row_at_energy<'a>(
        &'a self,
        energy_kcal_mol: f64,
        angular_momentum: Option<u32>,
        coupling: f64,
        apart: &mut SeparateLevels<'a>,
    ) -> EnergyRecord {
        let started = Instant::now();
        let rotation = match angular_momentum {
            Some(momentum) => Rotation::Momentum(momentum),
            None if self.rotates => Rotation::Whole,
            None => Rotation::Without,
        };
        let calls_before = self.engine_calls();
        let energy = energy_kcal_mol * KCAL_MOL;
        let mut cost = Cost::default();
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        // What noise of the energies does to the density of states along the only bond.
        let mut along_bond = 0.0;
        // Why the states of the reactant are not those of one well.
        let mut unbound = None;
        let highest = apart.highest;
        let of_bond = self.row_of_bond(apart, energy, rotation, &mut cost);
        let still = self.channels(Rotation::Without);
        // What the thermal paths do not have for a bend close to a line.
        let mut without_bends = match still.iter().flatten().any(Channel::turns_alone) {
            true => f64::INFINITY,
            false => 0.0,
        };
        let mut prepare = || -> Result<_, NoResult> {
            require_bound_energy(energy).map_err(NoResult::closed)?;
            let rotor = Rotor::of_atoms(&self.minimum, &coordinate_masses(&self.masses_amu))?;
            require_rotation("reactant", &rotor, rotation, 0.0, energy)
                .map_err(NoResult::closed)?;
            let harmonic = reactant_states(&self.frequencies, &rotor, rotation, energy)?;
            let turning = rotor.log_partition(rotation)?;
            let mut channels = self.channels(rotation)?;
            for channel in &mut channels {
                channel.needed = needed(channel.planes(), harmonic.beta);
                let bends = [0, 1].map(|place| channel.log_bends(place, harmonic.beta).abs());
                // No value of the factor leaves no value here either.
                let open = channel.near_line_at([harmonic.beta; 2], channel.needed, false);
                let open = open.map_or(f64::INFINITY, |near_line| near_line.ln_error());
                without_bends = without_bends.max(match open.is_finite() {
                    true => bends[0] + bends[1] + open,
                    false => f64::INFINITY,
                });
            }
            let bends = |beta: f64| channels[0].log_bends(0, beta);
            let density = match channels[0].has_bends() {
                true => thermal_density(self.modes(), energy, &|beta| {
                    log_vibrational_partition(&self.frequencies, beta) + turning(beta) + bends(beta)
                })?,
                false => harmonic,
            };
            let raised = thermal_density(self.modes(), energy, &|beta| {
                log_vibrational_partition(&self.raised_frequencies, beta)
                    + turning(beta)
                    + bends(beta)
            })?;
            let noise = (raised.log - density.log).abs();
            // The density of one vibration below does not have the bends.
            let of_bends = density.log - harmonic.log;
            let mut open = Vec::with_capacity(channels.len());
            for channel in channels {
                let (reactant, product) = channel.lowest_levels(&mut cost);
                // The reactant does have states at this energy, so its surface is wrong here.
                let (mut above, mut coldest) = (energy, density.beta);
                if let Some(level) = reactant {
                    require_rotation("reactant", &rotor, rotation, level - zero_point, energy)
                        .map_err(NoResult::closed)?;
                    let own = energy + zero_point - level;
                    above = above.min(own);
                    if let Some(states) = channel.reactant_states(own)? {
                        coldest = states.beta;
                    }
                }
                let product = match product {
                    Some((geometry, level)) => {
                        let rotor = Rotor::of_atoms(&geometry, &channel.masses)?;
                        require_rotation("product", &rotor, rotation, level - zero_point, energy)
                    }
                    None => Ok(()),
                };
                open.push(
                    product
                        .map(|()| (channel, above, coldest))
                        .map_err(NoResult::closed),
                );
            }
            let counted = move |beta: f64, longest: f64| {
                counted_density(
                    &self.frequencies,
                    (
                        rotor.classical_power(rotation),
                        &rotor.decay(rotation, beta).ok()?,
                    ),
                    log_vibrational_partition(&self.frequencies, beta) + turning(beta),
                    [beta, longest],
                    energy,
                )
            };
            // One vibration has one level in a quantum at every energy, and steepest descent is off by
            // several percent. With more of them the density is that of N(E), so that both sides of
            // the rate are the same average over the levels.
            let known = match self.modes() {
                1 => log_smooth_density(&self.frequencies, (&rotor, rotation), energy)?,
                _ => None,
            };
            let mut states = match known {
                Some((log, error)) => Density {
                    log: log + of_bends,
                    error: error + noise,
                    next_order: None,
                    remainder: (log - harmonic.log).abs(),
                },
                None => Density {
                    log: density.log,
                    error: density.total_error() + noise,
                    next_order: Some(density.next_order),
                    remainder: density.remainder,
                },
            };
            let real = of_bond
                .is_none()
                .then(|| self.real_bond(rotation, energy + zero_point, &mut cost));
            if let Some(found) = real.flatten() {
                match found {
                    Some(found) => {
                        states.log = found.log;
                        states.error += found.error;
                        along_bond = found.noise;
                    }
                    None => states.error = f64::INFINITY,
                }
            }
            let shell = Shell {
                energy: energy + zero_point,
                is_whole: matches!(rotation, Rotation::Whole),
                levels: match rotation {
                    Rotation::Momentum(momentum) => rotor.levels(momentum)?,
                    Rotation::Without | Rotation::Whole => vec![0.0],
                },
            };
            // Without a channel the row has no rate and needs no density.
            let share = (open.iter().any(Result::is_ok))
                .then(|| self.real_share(&shell, highest, &mut cost))
                .flatten();
            match share {
                Some(Ok(share)) => {
                    // The real surface has the bends of a straight reactant already.
                    states.log = harmonic.log + share.log;
                    states.error += share.error;
                }
                Some(Err(reason)) => {
                    states.error = f64::INFINITY;
                    unbound = Some(reason);
                }
                None => {}
            }
            // The density of the rate without the bends, as the exact rate of the harmonic surfaces.
            let own = known.map_or(harmonic.log, |(log, _)| log);
            // The levels have the same weight here as in N(E), so levels with one rate give this rate
            // in every window.
            let over_counted =
                move |beta: f64, width: f64| Some(own - counted(beta, beta / width)?);
            Ok((open, states, density.beta, over_counted))
        };
        let prepared = prepare();
        let no_state = match &prepared {
            Ok((channels, ..)) => channels
                .iter()
                .all(|one| one.as_ref().is_err_and(|refusal| refusal.closed)),
            Err(refusal) => refusal.closed,
        };
        let has_no_levels = without_bends > ln_certified(DOUBTFUL_FACTOR);
        let mut separate = (of_bond.is_some() || !no_state).then(|| match has_no_levels {
            true => Separate::failed(
                "the reactant or the crossing point is straight or almost straight, and its bend \
                 is no vibration with separate levels",
            ),
            false => apart.at(self, energy, rotation, coupling, &mut cost),
        });
        let smooth = separate.as_mut().and_then(|own| own.smooth.as_mut());
        if let Some(error) = smooth.and_then(|own| own.ln_error.as_mut()) {
            *error += without_bends;
        }
        let too_close = separate.as_ref().and_then(|separate| separate.too_close);
        let mut density = None;
        let mut filled = None;
        let solved = prepared.map(|(channels, states, beta, over_counted)| {
            density = Some(states);
            filled = Some(beta);
            type Open<'a> = Result<(Channel<'a>, f64, f64), NoResult>;
            let mut solve = |open: Open<'_>| -> Result<Solved, NoResult> {
                let (channel, above, coldest) = &open?;
                if let Some(above) = too_close {
                    let known = separate.as_ref().is_some_and(|own| own.smooth.is_some());
                    return Err(too_close_for_a_path(above, known));
                }
                let energy = energy + zero_point;
                // At one temperature a path has more energy than the reactant, since the rate rises
                // with the temperature. So it has this energy at a lower temperature.
                let start = channel.start_beta(energy)?.max(*coldest);
                let mut solve = |shifted: Shifted| {
                    channel.shift_paths(shifted);
                    flux(channel, energy, start, coupling, &mut cost)
                        .map_err(|error| channel.refusal_at_energy(error))
                };
                let cold = |flux: &Flux| {
                    let mut betas = flux.at.betas().into_iter();
                    betas.any(|beta| channel.needed_shift(beta).is_some())
                };
                let mut flux = match solve(Shifted::Never) {
                    Ok(flux) if !cold(&flux) => flux,
                    Ok(_) => solve(Shifted::Always)?,
                    Err(error) if channel.zero_point_shift().is_none() => return Err(error),
                    Err(error) => solve(Shifted::Always).ok().filter(cold).ok_or(error)?,
                };
                let excess = channel.excess_at_energy(&flux.path, flux.at.beta);
                excess.require_states()?;
                let near_line =
                    channel.near_line_at([beta, flux.at.beta], channel.needed, false)?;
                let near_line = channel.along_path(near_line, &flux.path, [beta, flux.at.beta])?;
                near_line.require_bends(&self.elements)?;
                // The density of states has the higher temperature of the two.
                self.require_reactant_bend(beta)?;
                let fourth_orders =
                    FourthOrders::new(&self.fourth_orders, &near_line, flux.at.beta, false);
                // The vibrations of the minimum are in the density of states too, with at most the
                // weight that they have here.
                let left = 2.0 * self.minimum_error(flux.at.beta)?;
                let of_minimum = 2.0 * self.unsure_minimum(flux.at.beta);
                let along = self.deviation_by_path(&flux.path);
                // `noise_bar` has this noise.
                let certain = along.and_then(|along| {
                    let harmonic = channel.harmonic_flux(&flux.at, &flux.path);
                    flux.take_noise_out(along, harmonic)
                });
                let betas = [beta, flux.at.beta];
                let bends = channel.bend_slopes(&near_line, channel.needed, betas, false)?;
                let at_minimum = bends.as_ref().map(|[at_minimum, _]| at_minimum);
                let minimum =
                    self.deviation_at_energy(*above, rotation, flux.at.beta, at_minimum)?;
                let of_bends = channel.deviation_by_bends(bends.as_ref())?;
                let noise = along.zip(minimum).map(|(along, minimum)| {
                    bar_from_samples(DIRECTIONS, &[flux.at.noise(along), minimum, of_bends])
                });
                let at_minimum = (flux.at.beta * self.zero_point_noise()).abs();
                let loose = [at_minimum, left, noise.unwrap_or(0.0)];
                // The ratio to the harmonic surfaces is in the error of the flux or in `measured`.
                let of_miss = if channel.can_miss() { REST } else { 0.0 };
                let rest = exact_sum_f64(&loose)
                    + of_miss
                    + near_line.ln_error()
                    + fourth_orders.ln_error
                    + self.wells_error(flux.at.beta);
                let check = channel.check(&flux.path, flux.at.beta, &mut cost);
                // The distance to a second crossing takes the place of what the time leaves.
                let again = check
                    .quadratic
                    .as_ref()
                    .is_ok_and(QuadraticCheck::is_of_another_path);
                let own = if again {
                    Some(flux.total_error() + flux.at.remainder)
                } else {
                    flux.error()
                };
                let mut solved = Solved {
                    log: flux.at.log + ln_certified(2.0 * PI),
                    error: own
                        .map(|error| error + rest)
                        .filter(|error| error.is_finite()),
                    // `flux.error` has the part of the width already.
                    noise: noise.map(|noise| noise + flux.at.error_by_width() + of_minimum),
                    measured: None,
                    beta: flux.at.beta,
                    next_order: Some(flux.at.next_order),
                    remainder: flux.at.remainder,
                    certain,
                    widths: Some(above / flux.at.spread),
                    log_time_factor: flux.log_time_factor(),
                    passages: Passages::Averaged,
                    near_line,
                    fourth_orders,
                    seam: None,
                    without_integral: None,
                    miss: None,
                    in_bends: 0.0,
                    check,
                    excess,
                    path: flux.path.clone(),
                    line: None,
                    without_line: None,
                    beside: [0.0; 2],
                    opposite: channel.opposite_orders(&flux.path, flux.at.beta, CHOICE_AT_ENERGY),
                };
                // Two atoms have separate levels at every energy, and the overlap knows these.
                if self.modes() > 1 && !solved.comes_back() && solved.log_gap().is_some() {
                    let found = channel.log_exact_over_instanton(&flux, energy, coupling);
                    let found = found.map(|over_instanton| {
                        let averages = over_instanton.iter().zip(WIDTHS);
                        let rate = averages.map(|(average, width)| {
                            average.map(|log, window| {
                                Some(log + over_counted(flux.at.beta, width * window)?)
                            })
                        });
                        let rate = rate.collect();
                        Measured {
                            flux: over_instanton,
                            rate,
                            rest: flux.total_error() + rest + SUM_ERROR,
                        }
                    });
                    solved.measured = Some(found);
                }
                if self.modes() == 1 && of_bond.is_none() {
                    let overlap = channel.overlap(energy, left, &mut cost)?;
                    if self.engines.is_some() {
                        let left_out = NEXT_ORDER_OF_A_BOND / (above / self.frequencies[0] + 0.5);
                        solved.error = solved.error.map(|error| error + left_out);
                    }
                    let twice = energy > channel.bond_crossing();
                    solved.take_overlap(overlap, coupling, twice);
                    if solved.passages.is_overlap() {
                        solved.noise = solved.noise.map(|noise| noise + of_minimum);
                        solved.opposite = None;
                    }
                }
                Ok(solved)
            };
            channels.into_iter().map(&mut solve).collect::<Vec<_>>()
        });
        let total = self.total(&solved);
        let found = total.as_ref().ok();
        let well = found.zip(filled).and_then(|(_, beta)| {
            let well = self.lower_well(beta, &mut cost)?;
            Some(well.warning(&self.elements, beta))
        });
        let single = self.single(&solved);
        let orders = || {
            let channels = solved.iter().flatten().flatten();
            channels.filter_map(|solved| solved.next_order)
        };
        let furthest = |a: &f64, b: &f64| a.abs().total_cmp(&b.abs());
        let next_order = found.and_then(|_| orders().max_by(furthest));
        let reactant_next_order =
            found.and_then(|_| density.as_ref().and_then(|density| density.next_order));
        let settled = (density.as_ref())
            .is_none_or(|one| one.error.is_finite() && settles(one.remainder))
            && (solved.iter().flatten().flatten()).all(|one| settles(one.remainder))
            && (solved.iter().flatten().flatten()).all(|one| !self.is_doubtful(2.0, one.beta));
        // The coldest path has the narrowest window.
        let coldest = (solved.iter().flatten().flatten()).map(|one| one.beta);
        let width = 1.0 / coldest.fold(0.0, f64::max);
        // Two atoms have the exact rate over the levels of their bond.
        let narrow = (found.filter(|_| self.modes() > 1))
            .and_then(|_| self.narrow_feature(1.0 / width, false, &mut cost));
        let unknown_levels = (density.as_ref().filter(|one| one.error.is_infinite())).map(|_| {
            if let Some(unbound) = unbound {
                return unbound.warning();
            }
            "the bond is not held on both sides at this energy, or the engine fails on its way, so \
             the density of states is that of the harmonic vibration"
                .to_string()
        });
        let level_scatter = found.zip(filled).and_then(|(_, beta)| {
            let rotor =
                Rotor::of_atoms(&self.minimum, &coordinate_masses(&self.masses_amu)).ok()?;
            let power = rotor.classical_power(rotation);
            let turning = rotor.decay(rotation, beta).ok()?;
            level_scatter(&self.frequencies, (power, &turning), beta, energy, width)
        });
        let energy_average = found
            .and_then(|total| total.measured.as_ref())
            .and_then(|sum| EnergyAverage::new(sum.thermal, &sum.rate));
        // The estimate, and the error with the comparison in its place.
        let errors = found
            .filter(|_| !comes_back(&solved) && !is_unconfirmed(&solved) && narrow.is_none())
            .filter(|_| !has_unknown_error(&solved))
            .zip(density.as_ref())
            .map(|(total, density)| {
                let estimate = total.error.map(|error| error + density.remainder);
                let error = match &total.measured {
                    None => estimate,
                    Some(sum) => sum.rate[0]
                        .steady()
                        .zip(sum.rest)
                        .and_then(|(distance, rest)| {
                            let measured = Some(rest + distance);
                            with_measured(estimate, measured, self.engines.is_none())
                        }),
                };
                [estimate, error].map(|error| {
                    let error = error.map(|error| (error + density.error).max(total.least_error));
                    error.filter(|error| error.is_finite())
                })
            });
        let [estimate, ln_error] = errors.unwrap_or_default();
        let unmeasured = (solved.iter().flatten().flatten())
            .find_map(|one| one.measured.as_ref()?.as_ref().err())
            .map(|reason| {
                let known = "the exact rate of the harmonic surfaces is not known here";
                let known = match found.and_then(|total| total.measured.as_ref()) {
                    Some(sum) => {
                        let missing = 100.0 * (1.0 - sum.share);
                        let part = if missing < 0.01 {
                            "less than 0.01 %".to_string()
                        } else {
                            format!("{missing:.2} %")
                        };
                        format!(
                            "{known} for {part} of the rate, from crossing points of another kind. \
                             energy_average has that part with the rate of its instanton"
                        )
                    }
                    None => known.to_string(),
                };
                match ln_error {
                    Some(_) => format!(
                        "{known}, so ln_error only has an estimate of the distance to it: {reason}"
                    ),
                    None => format!("{known}: {reason}"),
                }
            });
        let log = found.map(|total| total.log);
        let rate = |log: f64| {
            density
                .as_ref()
                .map_or(f64::NAN, |density| log_rate(log, density))
        };
        let record = EnergyRecord {
            energy_kcal_mol,
            angular_momentum,
            status: match found {
                None => "refused",
                Some(total)
                    if !total.unknown_error
                        && settled
                        && narrow.is_none()
                        && (solved.iter().flatten().flatten())
                            .all(|one| one.passages.is_certain())
                        && ln_error.is_some()
                        && !comes_back(&solved)
                        && !is_of_another_path(&solved)
                        && self.inverted_is_right(&solved)
                        && open_bends(&solved).is_none()
                        && !large_bends(&solved)
                        && self.open_wells(&solved).is_none()
                        && !self.any_wells_may_meet(&solved)
                        && !self.has_stiff_bends()
                        && !rests_above(&solved)
                        && !is_unconfirmed(&solved)
                        && (total.measured.as_ref()).is_none_or(|sum| is_confirmed(&sum.rate))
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
            ln_error,
            energy_average: energy_average.clone(),
            level_scatter,
            time_integral_factor: found.and_then(|total| total.time_factor),
            noise_bar: found
                .and_then(|total| total.noise)
                .map(|noise| blue_norm2(&[noise, along_bond])),
            next_order,
            reactant_next_order,
            stationary_temperature_k: single.map(Solved::temperature),
            correlation_return: found.and_then(|_| largest_return(&solved)),
            harmonic_ratio_to_exact: found.and_then(|_| self.ratio_to_exact(&solved)),
            action: single.and_then(Solved::action),
            product_time_fraction: single.and_then(Solved::product_share),
            thermal_paths: cost.paths,
            gradients: cost.gradients,
            hessians: cost.hessians,
            engine_calls: self.engine_calls_since(calls_before),
            warning: joined(
                (found
                    .and_then(|total| {
                        let channels = || solved.iter().flatten().flatten();
                        let worst = |a: &&Solved, b: &&Solved| {
                            let apart = |one: &Solved| !descends(one.next_order);
                            (apart(a).cmp(&apart(b))).then(a.remainder.total_cmp(&b.remainder))
                        };
                        let flux = channels().max_by(worst).and_then(|one| {
                            descent_warning(
                                "N(E)",
                                one.next_order,
                                one.remainder,
                                one.certain.as_ref(),
                            )
                        });
                        let states = density.as_ref().and_then(|one| {
                            descent_warning(
                                "the density of states",
                                one.next_order,
                                one.remainder,
                                None,
                            )
                        });
                        let widths =
                            (solved.iter().flatten().flatten()).filter_map(|one| one.widths);
                        let near = near_the_lowest_level(widths.fold(f64::INFINITY, f64::min));
                        let near = near.map(|text| match separate.as_ref().and_then(|own| own.smooth) {
                            Some(_) => format!(
                                "{text}. lowest_levels and without_lowest_levels together have that part"
                            ),
                            None => text,
                        });
                        let passages = || (solved.iter().flatten().flatten()).map(|one| &one.passages);
                        let levels = level_scatter
                            .filter(|_| !passages().any(Passages::is_overlap))
                            .and_then(|scatter| {
                                separate_levels(scatter, width, energy_average.as_ref())
                            });
                        let interference = passages().filter_map(|one| one.warning(zero_point));
                        joined(
                            self.warning(&solved, total, ln_error.is_some())
                                .into_iter()
                                .chain(flux)
                                .chain(states)
                                .chain(near)
                                .chain(energy_average.as_ref().and_then(|average| average.warning(estimate)))
                                .chain(unmeasured)
                                .chain(levels)
                                .chain(unknown_levels)
                                .chain(interference),
                        )
                    })
                    .into_iter())
                .chain(separate.as_ref().and_then(|own| own.warning.clone()))
                .chain(narrow)
                .chain(self.almost_linear(&solved)),
            ),
            refusal: total.as_ref().err().cloned(),
            exact_refusal: Some(no_exact_result().refusal()),
            lowest_levels: separate
                .as_ref()
                .and_then(|separate| separate.levels.clone()),
            without_lowest_levels: separate.as_ref().and_then(|separate| separate.smooth),
            bond_overlap: single.and_then(|solved| solved.passages.record(zero_point)),
            channels: Some(self.records(&solved, |solved| rate(solved.log))),
            wall_seconds: started.elapsed().as_secs_f64(),
        };
        let record = match of_bond {
            Some(row) => {
                let instanton = single.map(|solved| solved.log);
                let levels = separate.and_then(|own| own.warning);
                self.with_row_of_bond(record, row, instanton, levels, coupling)
            }
            None => record,
        };
        let record = match well.filter(|_| record.rate_per_s.is_some()) {
            Some(warning) => EnergyRecord {
                status: "approximate",
                ln_error: None,
                warning: joined(record.warning.into_iter().chain([warning])),
                ..record
            },
            None => record,
        };
        EnergyRecord {
            wall_seconds: started.elapsed().as_secs_f64(),
            ..record.with_a_number()
        }
    }

    /// The row of two atoms at an energy above the lowest level, from the wave functions along the
    /// bond. `None` for other molecules, and where the product does not fall apart.
    fn row_of_bond<'a>(
        &'a self,
        apart: &mut SeparateLevels<'a>,
        energy: f64,
        rotation: Rotation,
        cost: &mut Cost,
    ) -> Option<Result<RowOfABond, NoResult>> {
        let HeldBond { bond, slope_noise } = apart.exact_bond(self, cost)?;
        let energy_noise = self.energy_noise();
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        let at = |bond: &BondStates, energy: f64| match rotation {
            Rotation::Without => bond.at_energy(energy + zero_point, 0.0),
            Rotation::Momentum(momentum) => {
                bond.at_energy(energy + zero_point, square_of(momentum))
            }
            Rotation::Whole => bond.at_energy_of_any_rotation(energy + zero_point),
        };
        let (decay, log_density) = match at(bond, energy) {
            AtAnEnergy::Open(decay, log_density) => (decay, log_density),
            AtAnEnergy::Closed { .. } => return Some(Err(no_state("product"))),
            AtAnEnergy::BelowTheLevels(_) => return Some(Err(no_state("reactant"))),
            AtAnEnergy::Failed => return None,
        };
        let log_density = match log_density {
            Some(log) => log,
            None => self.log_density_of_bond(rotation, energy, cost)?,
        };
        let change = |bond: &BondStates, energy: f64| match at(bond, energy) {
            AtAnEnergy::Open(moved, _) => moved.log - decay.log,
            _ => f64::INFINITY,
        };
        // The energy counts from the lowest level of the harmonic minimum, which moves with the noise of
        // the energy there.
        let shifted = |shift: f64| {
            let changes = [-shift, shift].map(|shift| change(bond, energy + shift).abs());
            if shift == 0.0 {
                0.0
            } else {
                changes[0].max(changes[1])
            }
        };
        let quantum = self.frequencies[0];
        let minimum = self.minimum_error(1.0 / quantum).ok()? * quantum;
        let masses = coordinate_masses(&self.masses_amu);
        let zero_point = self.deviation_by_minimum(|well| {
            let (partition, _) = reactant_partition(well, &masses, 1.0, 1.0, true)?;
            Ok(0.5 * exact_sum_f64(&partition.frequencies))
        });
        let noise = zero_point.ok()?.map(|deviation| {
            let mut signs = Signs::new(4);
            let changes = (0..DRAWS).map(|_| {
                change(
                    &bond.with_noise(energy_noise, *slope_noise, &mut signs),
                    energy,
                )
            });
            let of_samples = deviation_of(Ok(changes.collect()), 1.0);
            let of_level = shifted(bar_from_samples(DIRECTIONS, &[deviation, energy_noise[0]]));
            blue_norm2(&[of_level, noise_bar(&[of_samples])])
        });
        // Without a noise the whole distance stays in the other part.
        let unsure = noise.map_or(0.0, |_| self.unsure_minimum(1.0 / quantum) * quantum);
        let noise = noise.map(|noise| noise + shifted(unsure));
        let place = shifted(minimum - unsure) + shifted(self.zero_point_noise());
        Some(Ok(RowOfABond {
            left: decay.error + place,
            decay,
            log_density,
            noise,
        }))
    }

    /// `ln` of the density of states over all angular momenta of two atoms.
    fn log_density_of_bond(&self, rotation: Rotation, energy: f64, cost: &mut Cost) -> Option<f64> {
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        if let Some(Some(found)) = self.real_bond(rotation, energy + zero_point, cost) {
            return Some(found.log);
        }
        let rotor = Rotor::of_atoms(&self.minimum, &coordinate_masses(&self.masses_amu)).ok()?;
        let smooth = log_smooth_density(&self.frequencies, (&rotor, rotation), energy);
        smooth.ok().flatten().map(|(log, _)| log)
    }

    /// `record` with the numbers of the wave functions. Those of the instanton that describe its
    /// path stay.
    fn with_row_of_bond(
        &self,
        record: EnergyRecord,
        row: Result<RowOfABond, NoResult>,
        ln_instanton_probability: Option<f64>,
        levels: Option<String>,
        coupling: f64,
    ) -> EnergyRecord {
        let row = match row {
            Ok(row) => row,
            Err(refusal) => {
                return EnergyRecord {
                    status: "refused",
                    cumulative_probability: None,
                    rate_per_s: None,
                    reactant_states_per_kcal_mol: None,
                    ln_cumulative_probability: None,
                    ln_error: None,
                    noise_bar: None,
                    warning: levels,
                    refusal: Some(refusal.refusal()),
                    ..record
                };
            }
        };
        let zero_point = 0.5 * exact_sum_f64(&self.frequencies);
        let count = self.crossings.kinds[0].count as f64;
        let log = row.decay.log + 2.0 * ln_certified(coupling.abs()) + ln_certified(count);
        let rate = exp_certified(log - ln_certified(2.0 * PI * AU_TIME_S));
        let error = Some(row.left + row.noise.unwrap_or(0.0)).filter(|error| error.is_finite());
        let certain = error.is_some()
            && settles(row.left)
            && !row.decay.vanishes
            && !self.is_doubtful(2.0, 1.0 / self.frequencies[0]);
        let unmeasured = self.unmeasured_noise().map(|error| {
            format!(
                "the noise of the forces of the engine could not be measured, so no error of the \
                 rate can be given and the rate is not confirmed: {error}"
            )
        });
        let channels = record.channels.map(|channels| {
            let own = channels.into_iter().map(|channel| ChannelRecord {
                rate_per_s: Some(rate).filter(|rate| rate.is_finite()),
                ln_error: error,
                refusal: None,
                ..channel
            });
            own.collect()
        });
        EnergyRecord {
            status: if certain { "ok" } else { "approximate" },
            cumulative_probability: Some(exp_certified(log + row.log_density)),
            rate_per_s: Some(rate),
            reactant_states_per_kcal_mol: Some(exp_certified(row.log_density) * KCAL_MOL),
            ln_cumulative_probability: Some(log + row.log_density),
            ln_error: error,
            time_integral_factor: None,
            noise_bar: row.noise.filter(|noise| noise.is_finite()),
            next_order: None,
            reactant_next_order: None,
            correlation_return: None,
            warning: joined(
                [
                    row.decay.warning(zero_point),
                    unmeasured,
                    self.minimum_warning(1.0 / self.frequencies[0]),
                    levels,
                    self.rigid_warning(),
                ]
                .into_iter()
                .flatten(),
            ),
            refusal: None,
            bond_overlap: Some(BondOverlap {
                ln_instanton_probability,
                interpolated_between_levels: (row.decay.between)
                    .map(|levels| levels.map(|level| bond_level(level, zero_point))),
            }),
            channels,
            ..record
        }
    }

    /// Logarithm of the density of states of two atoms on the surface of the engine at an `energy`
    /// above the minimum. The outer `None` is for a molecule that has no such
    /// density, and the inner one for a bond that is not held at this energy.
    fn real_bond(
        &self,
        rotation: Rotation,
        energy: f64,
        cost: &mut Cost,
    ) -> Option<Option<BondDensity>> {
        let engines = self.engines.as_ref()?;
        let (&[first, second], &[omega]) = (&self.masses_amu[..], &self.frequencies[..]) else {
            return None;
        };
        let way: Vec<f64> = (0..3)
            .map(|k| self.minimum[3 + k] - self.minimum[k])
            .collect();
        let length = blue_norm2(&way);
        let bond = Bond {
            reduced_mass: first * second / (first + second) * AMU_TO_AU,
            length,
            omega,
        };
        let engine = &mut *engines.states[0].borrow_mut();
        let before = engine.calls();
        let found = bond.log_density(
            &mut |stretched| {
                let mut x = self.minimum.clone();
                for (k, part) in way.iter().enumerate() {
                    x[3 + k] = x[k] + part * stretched / length;
                }
                let (height, gradient) = engine.settled(&x)?;
                let slope = exact_dot_f64(&gradient[3..], &way) / length;
                Ok((height - engines.zero, slope))
            },
            rotation,
            energy,
            noise_bar(&[self.energy_noise()[0]]),
        );
        cost.gradients += (engine.calls() - before) as usize;
        Some(found.ok().flatten())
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
            parts.push((solved.log + ln_certified(self.crossings.ways(kind)), solved));
        }
        let largest = parts
            .iter()
            .fold(f64::MIN, |most, (log, ..)| most.max(*log));
        let shares: Vec<f64> = parts
            .iter()
            .map(|(log, ..)| exp_certified(log - largest))
            .collect();
        let sum = exact_sum_f64(&shares);
        let mean = |of: &dyn Fn(&Solved) -> Option<f64>| {
            let values: Option<Vec<f64>> = parts.iter().map(|(_, solved)| of(solved)).collect();
            values.map(|values| exact_dot_f64(&shares, &values) / sum)
        };
        // Of the exponentials, which can be too large for a number.
        let log_mean = |of: &dyn Fn(&Solved) -> Option<f64>| {
            let logs: Option<Vec<f64>> = parts.iter().map(|(_, solved)| of(solved)).collect();
            let logs = logs?;
            let most = logs.iter().copied().fold(f64::MIN, f64::max);
            let parts: Vec<f64> = logs.iter().map(|log| exp_certified(log - most)).collect();
            Some(most + ln_certified(exact_dot_f64(&shares, &parts) / sum))
        };
        let unknown = |noise: &f64| !noise.is_finite();
        let unknown_error = parts
            .iter()
            .any(|(_, solved)| solved.noise.as_ref().is_some_and(unknown));
        let known = |noise: Option<f64>| noise.filter(|noise| !unknown(noise));
        let measured = || {
            if parts.iter().any(|(_, solved)| solved.measured.is_none()) {
                return None;
            }
            let widths = (parts.iter())
                .filter_map(|(_, solved)| Some(solved.exact()?.rate.len()))
                .max()?;
            // The exact rate of all channels together over that of their instantons.
            let ratio = |k: usize| {
                Average(std::array::from_fn(|window| {
                    let ratio = |solved: &Solved| match solved.exact() {
                        Some(found) => {
                            let average = found.rate.get(k).or(found.rate.last())?;
                            average.0[window].map(exp_certified)
                        }
                        None => Some(1.0),
                    };
                    mean(&ratio).map(ln_certified)
                }))
            };
            let share = mean(&|solved| Some(f64::from(solved.exact().is_some())))?;
            if share == 0.0 {
                return None;
            }
            let thermal = mean(&|solved| Some(solved.exact().map_or(0.0, |_| 1.0 / solved.beta)))?;
            Some(MeasuredSum {
                rate: (0..widths).map(ratio).collect(),
                rest: mean(&|solved| {
                    solved
                        .exact()
                        .map_or(solved.error_with_gap(), |found| Some(found.rest))
                }),
                thermal: thermal / share,
                share,
            })
        };
        // A few percent of the row that are far too low can be most of the integral, which the mean
        // of the logarithms does not show.
        let beside = mean(&|solved| Some(solved.error? - solved.log_miss().abs()));
        let of_sums = beside.map(|error| error + self.log_miss(solved).abs());
        let of_kinds = mean(&|solved| solved.error);
        Ok(Total {
            log: largest + ln_certified(sum),
            error: of_kinds
                .zip(of_sums)
                .zip(log_mean(&|solved| solved.log_gap()))
                .map(|((one, other), gap)| one.max(other) + gap.abs()),
            time_factor: mean(&|solved| solved.log_time_factor.map(exp_certified)),
            noise: mean(&|solved| known(solved.noise)),
            unknown_error,
            measured: measured(),
            beside: [0, 1].map(|side| mean(&|solved| Some(solved.beside[side])).unwrap_or(0.0)),
            least_error: (parts.iter()).fold(0.0, |most, (_, one)| one.least_error().max(most)),
        })
    }

    /// Instanton over exact rate on the harmonic surfaces for the sum over the crossing points
    /// that [`Self::total`] has. Each one counts with its rate, because the harmonic surfaces of
    /// two kinds of crossing have their own errors.
    fn ratio_to_exact(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> Option<f64> {
        self.over_integrals(solved, Solved::log_ratio_to_exact)
    }

    /// The rate of the row over what is left of it when each kind of crossing is divided by its own
    /// ratio. `None` where a kind has no ratio.
    fn over_integrals(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
        log_ratio: impl Fn(&Solved) -> Option<f64>,
    ) -> Option<f64> {
        let channels = solved.as_ref().ok()?.iter().zip(&self.crossings.kinds);
        let open: Vec<(&Solved, f64)> = channels
            .filter_map(|(solved, kind)| Some((solved.as_ref().ok()?, self.crossings.ways(kind))))
            .collect();
        let largest = open
            .iter()
            .fold(f64::MIN, |most, (solved, _)| most.max(solved.log));
        let mut rates = Vec::with_capacity(open.len());
        let mut exact = Vec::with_capacity(open.len());
        for (solved, count) in open {
            let rate = count * exp_certified(solved.log - largest);
            rates.push(rate);
            exact.push(rate * exp_certified(-log_ratio(solved)?));
        }
        Some(exact_sum_f64(&rates) / exact_sum_f64(&exact))
    }

    /// The logarithm of the instanton of the row over its integral over the time. A kind of crossing
    /// that does not know its own counts as if it were right.
    fn log_miss(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> f64 {
        self.over_integrals(solved, |own| Some(own.log_miss()))
            .map_or(0.0, ln_certified)
    }

    /// Refuses the kinds of crossing whose instanton says nothing about the rate, and the row with
    /// them, when the sum over all kinds is as far from its integral. The surfaces of engines are
    /// not harmonic, and a kind that adds little to the row does not take its rate away.
    fn refuse_far_from_integral(
        &self,
        solved: &mut Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) {
        if self.engines.is_some() || within(USELESS, self.log_miss(solved)) {
            return;
        }
        for channel in solved.iter_mut().flatten() {
            let own = channel.as_ref().ok().and_then(|own| own.miss);
            if let Some(refusal) = own.and_then(|miss| miss.require_rate().err()) {
                *channel = Err(refusal);
            }
        }
    }

    /// Whether the instanton is more than a factor of [`WRONG`] from the integral over the time on
    /// the harmonic surfaces. Where one kind of crossing does not know it, each of the others counts
    /// alone.
    fn is_far_from_integral(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> bool {
        let ratio = |own: &Solved| own.miss.and_then(|miss| miss.log_ratio);
        match self.over_integrals(solved, ratio) {
            Some(row) => !within(WRONG, ln_certified(row)),
            None => {
                let mut known = solved.iter().flatten().flatten().filter_map(ratio);
                known.any(|log| !within(WRONG, log))
            }
        }
    }

    /// Rate of all crossings over that of those which the minimum has for certain. Isotopes have
    /// rates of their own, so this is not the ratio of the counts. Infinite when only the others
    /// have an open product.
    fn excess_of_symmetry(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> f64 {
        let channels = solved.iter().flatten().zip(&self.crossings.kinds);
        let open: Vec<(f64, &EquivalentCrossings)> = channels
            .filter_map(|(solved, kind)| Some((solved.as_ref().ok()?.log, kind)))
            .collect();
        let largest = open.iter().fold(f64::MIN, |most, (log, _)| most.max(*log));
        let rate = |ways: fn(&Crossings, &EquivalentCrossings) -> f64| {
            let rates = open.iter();
            let rates =
                rates.map(|(log, kind)| ways(&self.crossings, kind) * exp_certified(log - largest));
            exact_sum_f64(&rates.collect::<Vec<_>>())
        };
        rate(Crossings::ways) / rate(Crossings::certain_ways)
    }

    /// Whether the exact rate of the quadratic surfaces confirms every path of the inverted
    /// regime. Wells of an engine that are not harmonic have an error that these surfaces do not
    /// show, so the line has to know such a path as well.
    fn inverted_is_right(&self, solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
        let mut inverted = solved
            .iter()
            .flatten()
            .flatten()
            .filter(|own| own.is_inverted());
        inverted.all(|own| {
            let ratio = own.log_ratio_to_exact();
            let is_right = ratio.is_some_and(|ratio| within(WRONG, ratio));
            // The line of an engine has the real wells, but not the vibrations beside it.
            match (&self.engines, self.modes()) {
                (None, _) => is_right,
                (Some(_), 1) => own.on_the_line().is_some(),
                (Some(_), _) => is_right && own.on_the_line().is_some(),
            }
        })
    }

    fn is_right_on_the_line(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
    ) -> bool {
        let mut lines = solved
            .iter()
            .flatten()
            .flatten()
            .filter_map(Solved::on_the_line);
        lines.all(|line| line.is_good(self.modes()))
    }

    /// What makes the rate of a row less certain than its status says. The row `has_error` or has
    /// none.
    fn warning(
        &self,
        solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
        total: &Total,
        has_error: bool,
    ) -> Option<String> {
        let checks = || {
            solved
                .iter()
                .flatten()
                .flatten()
                .map(|solved| &solved.check)
        };
        let factors = || solved.iter().flatten().flatten();
        let mut warnings = Vec::new();
        let coldest = factors().map(|solved| solved.beta).fold(0.0, f64::max);
        warnings.extend(self.found[0].warning("the reactant", "its minimum", coldest));
        warnings.extend(self.found[1].warning(
            "the crossing point",
            "the lowest crossing",
            coldest,
        ));
        let largest = factors()
            .map(|solved| solved.fourth_orders)
            .max_by(|a, b| a.ln_error.total_cmp(&b.ln_error));
        warnings.extend(fourth_order::warning(
            &self.fourth_orders,
            largest,
            coldest,
            has_error,
        ));
        if total.unknown_error {
            warnings.push(match self.unmeasured_noise() {
                Some(error) => format!(
                    "the noise of the forces of the engine could not be measured, so no error of \
                     the rate can be given and the rate is not confirmed: {error}"
                ),
                None => UNKNOWN_ERROR.to_string(),
            });
        }
        warnings.extend(self.minimum_warning(coldest));
        warnings.extend(self.has_stiff_bends().then(|| STIFF_BENDS.to_string()));
        warnings.extend(open_bends(solved).map(|near_line| near_line.warning(&self.elements)));
        warnings.extend(self.open_wells(solved).map(|beta| self.wells_warning(beta)));
        if comes_back(solved) {
            let left_out = |solved: &Solved| !solved.comes_back() || solved.check.held.is_some();
            let warning = if factors().all(left_out) {
                CAN_COME_BACK
            } else {
                COMES_BACK
            };
            warnings.push(warning.to_string());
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
        let missing = factors().filter_map(|solved| match solved.excess {
            Excess::Missing(log) => Some(log),
            _ => None,
        });
        let missing = missing.fold(0.0, f64::max);
        if missing > ln_certified(DOUBTFUL_FACTOR) {
            warnings.push(format!(
                "the reactant surface at the crossing point has its lowest level above that of the \
                 minimum, so the lowest states of the reactant are not in the rate, and it can be up \
                 to {:.1} times too small",
                exp_certified(missing)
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
        let ratio = factors()
            .filter_map(|solved| {
                if solved.comes_back() {
                    return None;
                }
                solved.log_factor().map(|factor| -factor)
            })
            .max_by(furthest)
            .filter(|ratio| ratio.abs() > ln_certified(FAR_FROM_EXACT));
        if let Some(ratio) = ratio {
            warnings.push(format!(
                "on the harmonic surfaces the instanton is {:.2} times the integral over the time",
                exp_certified(ratio)
            ));
        }
        let first_pass = factors()
            .filter_map(|solved| solved.miss.filter(|miss| miss.of_first_pass)?.log_ratio)
            .max_by(furthest)
            .filter(|ratio| ratio.abs() > ln_certified(FAR_FROM_EXACT));
        if let Some(ratio) = first_pass {
            warnings.push(format!(
                "on the harmonic surfaces the instanton is {:.2} times the first pass of the \
                 integral over the time",
                exp_certified(ratio)
            ));
        }
        let opposite = OppositeOrders::worst(factors().filter_map(|solved| solved.opposite));
        warnings.extend(opposite.map(|orders| orders.warning()));
        let mut only_quadratic = false;
        let mut other: Option<(f64, &OtherCrossing)> = None;
        for solved in factors().filter(|solved| solved.passages.needs_harmonic_check()) {
            let Ok(check) = &solved.check.quadratic else {
                continue;
            };
            match &check.integral {
                Integral::OfOtherCrossing(crossing) => {
                    // At an energy the error is from the average over the energy.
                    let measured = solved.exact().and_then(|found| found.rate.first()?.own());
                    let Some(ratio) = measured.or_else(|| check.log_gap()) else {
                        continue;
                    };
                    if other.is_none_or(|(most, _)| ratio.abs() > most.abs()) {
                        other = Some((ratio, crossing));
                    }
                }
                Integral::OfQuadraticSurfacesOnly if solved.without_integral.is_none() => {
                    only_quadratic = true;
                }
                Integral::OfQuadraticSurfacesOnly => {}
                Integral::Unknown | Integral::OfPath(_) => {}
            }
        }
        if let Some((ratio, crossing)) = other {
            let energy = crossing.energy / KCAL_MOL;
            warnings.push(format!(
                "the harmonic surfaces have a second crossing, where an atom is {:.2} bohr away \
                 and the energy is {:.1} kcal/mol {}. The integral over the time belongs to it and \
                 is 10^{:.1} times {}, and this rate does not contain it{}",
                crossing.distance,
                energy.abs(),
                if energy < 0.0 { "lower" } else { "higher" },
                ratio / ln_certified(10.0),
                if without_integral(solved).all(WithoutIntegral::has_path) {
                    "the instanton"
                } else {
                    "the rate"
                },
                if crossing.confirmed {
                    ""
                } else {
                    ". It was not checked whether the molecule has this crossing"
                }
            ));
        }
        if only_quadratic {
            let others = match self.engines {
                Some(_) => "engines",
                None => "same surfaces in bonds and angles",
            };
            warnings.push(format!(
                "only the harmonic surfaces have a second crossing, and the {others} do not have \
                 it. The integral over the time belongs to that crossing and says nothing about \
                 this rate, so no error of the rate can be given"
            ));
        }
        let furthest_line = factors()
            .filter_map(Solved::on_the_line)
            .max_by(|a, b| furthest(&a.log, &b.log));
        warnings.extend(furthest_line.and_then(|line| line.warning(self.modes(), only_quadratic)));
        let no_line = factors()
            .find_map(|solved| Some((solved.line.as_ref()?.as_ref().err()?, solved.without_line)));
        warnings.extend(no_line.map(|(error, without)| {
            let instead = without.map_or_else(String::new, |own| own.warning());
            format!(
                "the rate is not checked against the exact one on the straight line from the \
                 minimum to the hop: {error}{instead}"
            )
        }));
        let unchecked = |solved: &Solved| solved.is_inverted() && solved.on_the_line().is_none();
        if self.engines.is_some() && factors().any(unchecked) {
            warnings.push(
                "the rate is in the inverted regime, where a well that is not harmonic can take it \
                 far from the exact one, and this was not checked with the engine"
                    .to_string(),
            );
        }
        if has_unknown_error(solved) {
            warnings.push(
                "a singularity of the correlation function of the harmonic surfaces separates the \
                 path from the integral over the time, and nothing is known about the error of the \
                 rate"
                    .to_string(),
            );
        }
        if has_flat_seam(solved) {
            warnings.push(flat_seam::warning(has_error));
        }
        let largest = without_integral(solved)
            .filter(|_| !has_unknown_error(solved))
            .max_by(|a, b| a.ln_error().total_cmp(&b.ln_error()));
        warnings.extend(largest.map(|open| open.warning(has_error)));
        warnings.extend(self.rigid_warning());
        warnings.extend(self.bent_and_light());
        let unchecked = |check: &&Check| check.held.is_none();
        let error = |check: &Check| check.quadratic.as_ref().err().map(ToString::to_string);
        if let Some(error) = checks().filter(unchecked).find_map(error) {
            warnings.push(format!(
                "the rate is not checked against the integral over the time: {error}"
            ));
        }
        let apart = |solved: &Solved| {
            let quadratic = solved.check.quadratic.as_ref();
            !solved.passages.is_overlap()
                && quadratic.is_ok_and(|own| own.falls_apart)
                && solved.log_factor().is_none()
        };
        if factors().any(apart) {
            warnings.push(
                "the rate is not checked against the integral over the time, because the harmonic \
                 surface of the product holds the molecule and the product itself takes it apart"
                    .to_string(),
            );
        }
        let partial = |solved: &Solved| {
            !solved.passages.is_overlap()
                && solved.check.quadratic.as_ref().is_ok_and(|own| {
                    matches!(own.integral, Integral::OfPath(_))
                        && !own.returns()
                        && (own.returned.is_none() || solved.log_factor().is_none())
                })
        };
        if factors().any(partial) {
            warnings.push(
                "the integral over the time on the harmonic surfaces is not known in full, so the \
                 rate is only partly checked against it"
                    .to_string(),
            );
        }
        if let Some(far) = checks()
            .filter_map(|check| check.elsewhere)
            .max_by(f64::total_cmp)
        {
            warnings.push(format!(
                "no path leads from the crossing point to this temperature. This one changes the \
                 surface at another place, where an atom is {far:.2} bohr away"
            ));
        }
        let seconds = || checks().filter_map(|check| check.second.as_ref());
        let other = seconds().find_map(|second| match second {
            SecondPath::Taken { first, action, .. } => Some([*first, *action]),
            _ => None,
        });
        if let Some([first, action]) = other.filter(|[a, b]| (a - b).abs() < CLOSE_ACTIONS) {
            warnings.push(format!(
                "the molecule has two paths with close actions. The rate is that of the path with \
                 {action:.2}, and does not contain what the other one with {first:.2} can add"
            ));
        }
        if is_unconfirmed(solved) {
            warnings.push(UNCONFIRMED.to_string());
        }
        let above = seconds().find_map(|second| match second {
            SecondPath::Above(energy) => Some(energy / KCAL_MOL),
            _ => None,
        });
        if let Some(above) = above {
            warnings.push(format!(
                "the path is not the lowest one, and the product stays at least {above:.1} kcal/mol \
                 above the minimum of the reactant on the way out of the crossing point. The rate \
                 comes from the first levels of the reactant above the product, and how far it is \
                 from the one here is not known"
            ));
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
        let nearest = self.crossings.undecided_sharing.as_ref();
        // Close to it in widths the image has its warning from the error of the wells.
        let is_far = |beta: f64| {
            let way = self.images[1].as_ref();
            way.is_none_or(|way| way.widths(beta) >= OTHER_IMAGE)
        };
        let known = || solved.iter().flatten().flatten();
        if let Some((away, _)) = nearest.filter(|_| known().all(|own| is_far(own.beta))) {
            warnings.push(format!(
                "an image of the crossing point is {away:.2} bohr away and counts as another one: if \
                 it is the same one, other wells share it and the rate is at least twice too large"
            ));
        }
        if let Some(energy) = self.crossings.undecided_minimum {
            let doubt = if energy.is_finite() {
                format!(
                    "an image of the minimum is {:.1} kcal/mol higher on its harmonic surface and \
                     counts as the same one: if the surface itself is",
                    energy / KCAL_MOL
                )
            } else {
                "the structure in the file of the minimum is symmetric and counts as such, but the \
                 minimum of its harmonic surface is not: if the minimum is"
                    .to_string()
            };
            let excess = self.excess_of_symmetry(solved);
            let error = if excess.is_finite() {
                // Rounded up, but not for the rounding error of the sums.
                let excess = (10.0 * excess - 1e-6).ceil() / 10.0;
                format!("the rate is up to {excess} times too large")
            } else {
                "the molecule may have no rate, because the crossings that are left have a closed \
                 product"
                    .to_string()
            };
            warnings.push(format!("{doubt} not symmetric, {error}"));
        }
        warnings.extend(self.meeting_warning(coldest));
        joined(warnings)
    }

    /// Why a rate at a temperature is not sure for a bent molecule of three atoms with a hydrogen or
    /// deuterium atom on engines. Of 28 such rates with an error within a factor of 2, 9 had the
    /// exact one outside it.
    fn bent_and_light(&self) -> Option<String> {
        (self.has_light_atoms() && !self.is_straight()).then(|| light_atoms("bent"))
    }

    /// The same for a straight molecule whose sum over the quantum states is over the harmonic
    /// partition function of the reactant.
    fn straight_and_light(&self) -> Option<String> {
        (self.has_light_atoms() && self.is_straight()).then(|| light_atoms("straight"))
    }

    /// Whether three atoms on engines have a hydrogen or deuterium atom.
    fn has_light_atoms(&self) -> bool {
        self.engines.is_some()
            && self.elements.len() == 3
            && (self.masses_amu.iter()).any(|mass| *mass < HEAVIER_THAN_DEUTERIUM)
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
                wells_at_a_crossing: self.crossings.wells,
                rate_per_s: found
                    .map(|solved| exp_certified(log_rate(solved)) * self.crossings.ways(kind))
                    .filter(|rate| rate.is_finite()),
                ln_error: found
                    .filter(|solved| !solved.comes_back() && !solved.is_unconfirmed())
                    .filter(|solved| !solved.has_unknown_error() && !solved.has_unknown_width())
                    .and_then(|solved| solved.whole_error(self.engines.is_none())),
                action: found.and_then(Solved::action),
                product_time_fraction: found.and_then(Solved::product_share),
                harmonic_ratio_to_exact: found
                    .and_then(Solved::log_ratio_to_exact)
                    .map(exp_certified),
                instanton_over_exact_on_line: found
                    .and_then(Solved::on_the_line)
                    .map(|line| exp_certified(line.log)),
                stationary_temperature_k: found
                    .filter(|solved| solved.next_order.is_some())
                    .map(Solved::temperature),
                near_line: found
                    .map(|solved| solved.near_line)
                    .filter(|near_line| !near_line.is_empty()),
                moved_onto_line: found.and_then(|found| OntoLine::at(&self.moved, found.beta)),
                fourth_order_of_bends: found
                    .map(|solved| solved.fourth_orders)
                    .filter(|orders| !orders.is_empty()),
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

/// Largest return of the correlation function among the channels of a row, or `None` when one
/// of them comes back by an unknown share.
fn largest_return(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<f64> {
    let channels = || solved.iter().flatten().flatten();
    if channels().any(|channel| channel.comes_back() && channel.returned().is_none()) {
        return None;
    }
    channels()
        .filter_map(Solved::returned)
        .max_by(f64::total_cmp)
}

/// The largest error of a rate for bends close to a line, where it needs a warning.
fn open_bends(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> Option<NearLine> {
    let near_lines = solved.iter().flatten().flatten().map(|own| own.near_line);
    near_lines
        .filter(|near_line| near_line.ln_error() > ln_certified(DOUBTFUL_FACTOR))
        .max_by(|a, b| a.ln_error().total_cmp(&b.ln_error()))
}

/// Whether the fourth order of a bend can change the rate by more than a factor of 2.
fn large_bends(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    let mut solved = solved.iter().flatten().flatten();
    solved.any(|own| own.fourth_orders.is_large())
}

/// Whether the second derivatives of the files do not say how wide the seam is.
fn has_flat_seam(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    let mut seams = solved.iter().flatten().flatten().filter_map(|own| own.seam);
    seams.any(SeamWidth::is_flat)
}

/// What the rates leave open whose crossing points have no integral over the time.
fn without_integral(
    solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>,
) -> impl Iterator<Item = WithoutIntegral> + '_ {
    let found = solved.iter().flatten().flatten();
    found.filter_map(|own| own.without_integral)
}

/// Whether nothing is known about the error of this width.
fn has_unknown_width(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    (solved.iter().flatten().flatten()).any(Solved::has_unknown_width)
}

/// Whether so much comes back in one of the channels that the first pass is no rate.
fn comes_back(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    solved.iter().flatten().flatten().any(Solved::comes_back)
}

fn has_unknown_error(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    (solved.iter().flatten().flatten()).any(Solved::has_unknown_error)
}

/// Whether the integral over the time in one of the channels does not belong to its path.
fn is_of_another_path(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    solved
        .iter()
        .flatten()
        .flatten()
        .any(Solved::is_of_another_path)
}

fn no_engine() -> SiError {
    SiError::value("the molecule has no engine")
}

fn no_exact_result() -> NoResult {
    NoResult::new(
        "no-exact-result",
        "the exact golden-rule rate is known for the models only, not for a molecule",
    )
}

/// The share that comes back with bonds and angles as coordinates, where a return is doubtful with
/// straight steps and not with them. The integral over the time then has a return that the
/// molecule does not have.
fn return_only_in_straight_steps(
    straight: Option<f64>,
    with_bends: impl FnOnce() -> Option<f64>,
) -> Option<f64> {
    straight
        .filter(|share| *share > DOUBTFUL_RETURN)
        .and_then(|_| with_bends())
        .filter(|share| *share <= DOUBTFUL_RETURN)
}

/// Whether the `error` of a row that has what an instanton misses is above a factor of 2. Where
/// one crossing point does not know its miss, the error of the row is too small, and each of the
/// others counts alone.
fn misses(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>, error: Option<f64>) -> bool {
    let far = |error: Option<f64>| error.is_some_and(|error| error > valence::LARGEST_ERROR);
    let with_miss = || {
        let solved = solved.iter().flatten().flatten();
        solved.filter_map(|own| own.miss.map(|miss| (miss, own.error)))
    };
    let known = with_miss().all(|(miss, _)| miss.log_ratio.is_some());
    with_miss().next().is_some() && far(error) || !known && with_miss().any(|(_, error)| far(error))
}

/// Whether nothing on the line to a hop says how far the instanton is off.
fn has_no_line(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    let mut solved = solved.iter().flatten().flatten();
    solved.any(|own| matches!(own.without_line, Some(WithoutLine::Nothing)))
}

/// Whether only a second search says that one of the paths gives the rate.
fn is_unconfirmed(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    solved
        .iter()
        .flatten()
        .flatten()
        .any(Solved::is_unconfirmed)
}

/// Whether a path is not the lowest one, and the product rests above the reactant.
fn rests_above(solved: &Result<Vec<Result<Solved, NoResult>>, NoResult>) -> bool {
    let above = |solved: &Solved| matches!(solved.check.second, Some(SecondPath::Above(_)));
    solved.iter().flatten().flatten().any(above)
}

impl Solved {
    /// Return of the correlation function. `None` also when the product of the engines takes
    /// the molecule apart and only its quadratic surface does not, or when the overlap has the
    /// product itself and that lets two atoms go.
    fn returned(&self) -> Option<f64> {
        if !self.passages.needs_harmonic_check() {
            return None;
        }
        match &self.check.held {
            Some(held) => held.returned,
            None => {
                let quadratic = self.check.quadratic.as_ref().ok()?;
                quadratic.returned.filter(|_| !quadratic.falls_apart)
            }
        }
    }

    /// Whether a molecule at rest has a lower action, and only a second search says that the path
    /// gives the rate.
    fn is_unconfirmed(&self) -> bool {
        let unconfirmed = |second: &SecondPath| match second {
            SecondPath::Same => true,
            SecondPath::Taken { is_lowest, .. } => !is_lowest,
            _ => false,
        };
        !self.passages.is_overlap() && self.check.second.as_ref().is_some_and(unconfirmed)
    }

    /// Whether so much comes back that the first pass is no rate. Its error then says nothing
    /// about the rate.
    fn comes_back(&self) -> bool {
        self.passages.needs_harmonic_check()
            && (self.check.held.is_some()
                || self.returned().is_some_and(|share| share > DOUBTFUL_RETURN))
    }

    /// Whether a singularity separates the path from the integral over the time on the harmonic
    /// surfaces.
    fn is_of_another_path(&self) -> bool {
        self.passages.needs_harmonic_check()
            && (self.check.quadratic.as_ref()).is_ok_and(QuadraticCheck::is_of_another_path)
    }

    /// Logarithm of the integral at a second crossing over the instanton, and zero where the
    /// integral belongs to the path or the molecule does not have the crossing and the error is
    /// that of [`WithoutIntegral`]. `None` when nothing is known about the crossing, or when the
    /// integral says nothing about the rate.
    fn log_gap(&self) -> Option<f64> {
        if !self.is_of_another_path() {
            return Some(0.0);
        }
        let quadratic = self.check.quadratic.as_ref().ok()?;
        match quadratic.integral {
            Integral::OfQuadraticSurfacesOnly => self.without_integral.map(|_| 0.0),
            _ => quadratic.log_gap(),
        }
    }

    /// The error with the distance to a second crossing.
    fn error_with_gap(&self) -> Option<f64> {
        Some(self.error? + self.log_gap()?.abs())
    }

    fn exact(&self) -> Option<&Measured> {
        self.measured.as_ref()?.as_ref().ok()
    }

    /// Whether nothing says how far the rate is off. The exact `N(E)` of the harmonic surfaces does
    /// not exist behind a singularity either.
    fn has_unknown_error(&self) -> bool {
        self.passages.needs_harmonic_check()
            && (self.check.quadratic.as_ref()).is_ok_and(QuadraticCheck::is_beyond_singularity)
    }

    /// Whether nothing is known about the error of the width of the seam.
    fn has_unknown_width(&self) -> bool {
        self.seam.is_some_and(|seam| seam.ln_error.is_none())
    }

    /// The logarithm of [`Miss`], and 0 where it is not known.
    fn log_miss(&self) -> f64 {
        self.miss.and_then(|miss| miss.log_ratio).unwrap_or(0.0)
    }

    /// The error with the distance to the exact `N(E)` of the harmonic surfaces, see
    /// [`with_measured`].
    fn whole_error(&self, harmonic: bool) -> Option<f64> {
        match self.exact() {
            Some(found) => {
                let distance = found.flux.first()?.steady()?;
                with_measured(self.error_with_gap(), Some(found.rest + distance), harmonic)
            }
            None => with_measured(self.error_with_gap(), None, harmonic),
        }
        .map(|error| (error + self.beside[0].max(self.beside[1])).max(self.least_error()))
    }

    fn least_error(&self) -> f64 {
        self.opposite.map_or(0.0, |orders| orders.error)
    }

    /// Take the overlap of the wave functions where it is more certain than the instanton, which
    /// above the crossing it always is. `N(E)` is then no steepest descent.
    fn take_overlap(&mut self, overlap: Option<Overlap>, coupling: f64, above: bool) {
        match overlap {
            Some(Overlap {
                found,
                held,
                noise,
                remainder,
            }) if above || self.error.is_none_or(|error| found.error < error) => {
                self.error = Some(found.error);
                self.noise = noise;
                self.next_order = None;
                self.remainder = remainder;
                self.log_time_factor = None;
                self.passages = Passages::Overlap {
                    ln_instanton: self.log,
                    held,
                    vanishes: found.vanishes,
                    between: found.between,
                };
                self.log = found.log + 2.0 * ln_certified(coupling.abs());
            }
            None if above => {
                self.error = self.error.map(|error| error.max(unknown_interference()));
                self.passages = Passages::Unknown;
            }
            _ => {}
        }
    }

    /// Logarithm of the integral over the time divided by its leading order, in `N(E)` for a
    /// row at an energy. There the factor at the temperature of the path does not replace a
    /// missing one: it belongs to another integral.
    fn log_factor(&self) -> Option<f64> {
        if self.passages.is_overlap() {
            return None;
        }
        match self.next_order {
            Some(_) => self.log_time_factor,
            None => {
                let whole = self.check.quadratic.as_ref().ok()?.log_factor()?;
                Some(whole + self.in_bends)
            }
        }
    }

    fn log_ratio_to_exact(&self) -> Option<f64> {
        self.check.quadratic.as_ref().ok()?.log_ratio_to_exact()
    }

    fn on_the_line(&self) -> Option<LineRatio> {
        self.line.as_ref()?.as_ref().ok().copied()
    }

    /// Whether the path is that of the row, and not one at a higher temperature.
    fn has_path(&self) -> bool {
        self.without_integral.is_none_or(WithoutIntegral::has_path)
    }

    fn action(&self) -> Option<f64> {
        self.has_path().then(|| self.path.orbit.action())
    }

    fn product_share(&self) -> Option<f64> {
        let share = 1.0 - self.path.orbit.tau() / self.beta;
        self.has_path().then_some(share)
    }

    fn is_inverted(&self) -> bool {
        let warm = self.without_integral.and_then(WithoutIntegral::warm_share);
        !warm.or(self.product_share()).is_some_and(is_normal)
    }

    fn temperature(&self) -> f64 {
        1.0 / (KB_HARTREE * self.beta)
    }
}

/// `N(E)` of two atoms from the wave functions along the bond.
struct Overlap {
    /// With every error, which is infinite where the noise was not measured or the minimum is not
    /// known. The value stays the best one.
    found: Probability,
    /// Whether the bond can come back from the product.
    held: bool,
    /// The part of the error that the noise of the engine makes. The instanton has another one,
    /// because it takes derivatives by the temperature.
    noise: Option<f64>,
    /// The part that neither the noise nor the minimum explains.
    remainder: f64,
}

/// The thermal paths of one kind of crossing, and what the new ones have cost.
type ColdPaths<'a> = (ThermalNodes<'a>, Rc<Cell<Cost>>);

/// The lowest levels of all crossings of a molecule, for the rows of one run.
#[derive(Default)]
struct SeparateLevels<'a> {
    /// The highest energy of a row, from the minimum.
    highest: f64,
    /// The largest angular momentum of a row.
    fastest: u32,
    /// Of two atoms.
    bond: Option<Option<HeldBond>>,
    bonds: Vec<(Rotation, Option<LevelsOfABond>)>,
    /// The thermal paths of each kind of crossing.
    nodes: Vec<Result<ColdPaths<'a>, String>>,
    by_rotation: Vec<(Rotation, Result<Vec<LowestLevels>, String>)>,
}

/// Every level of two atoms, which leaves nothing for a smooth part.
struct LevelsOfABond {
    levels: Vec<SharpLevel>,
    /// The energy from the minimum up to which no level is missing.
    complete_to: f64,
}

impl LevelsOfABond {
    fn separate(&self, energy: f64, zero_point: f64) -> Separate {
        let complete = energy + zero_point <= self.complete_to;
        Separate {
            levels: Some(self.levels.clone()),
            smooth: complete.then_some(SmoothPart {
                cumulative_probability: 0.0,
                time_integral_factor: None,
                ln_error: None,
            }),
            too_close: None,
            warning: (!complete).then(|| {
                format!(
                    "lowest_levels has the levels of the bond up to {:.1} kcal/mol only, where it \
                     is still held on both sides",
                    (self.complete_to - zero_point) / KCAL_MOL
                )
            }),
        }
    }
}

/// The part of a row at one energy that has the lowest levels apart.
struct Separate {
    levels: Option<Vec<SharpLevel>>,
    smooth: Option<SmoothPart>,
    /// The distance to a lowest level that is too small for a path.
    too_close: Option<f64>,
    warning: Option<String>,
}

impl Separate {
    fn failed(reason: &str) -> Self {
        Self {
            levels: None,
            smooth: None,
            too_close: None,
            warning: Some(format!(
                "the lowest level is not known apart from N(E): {reason}"
            )),
        }
    }
}

impl<'a> SeparateLevels<'a> {
    fn at(
        &mut self,
        molecule: &'a Molecule,
        energy: f64,
        rotation: Rotation,
        coupling: f64,
        cost: &mut Cost,
    ) -> Separate {
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        if let Some(bond) = self.of_bond(molecule, rotation, coupling, cost) {
            return bond.separate(energy, zero_point);
        }
        self.prepare(molecule, coupling);
        let found = self.find(molecule, energy, rotation);
        self.pay(cost);
        found.unwrap_or_else(|reason| Separate::failed(&reason))
    }

    fn prepare(&mut self, molecule: &'a Molecule, coupling: f64) {
        if self.nodes.is_empty() {
            let kinds = molecule.crossings.kinds.iter();
            self.nodes = kinds
                .map(|kind| cold_paths(molecule, kind, coupling).map_err(|error| error.to_string()))
                .collect();
        }
    }

    /// Moves what the thermal paths have cost since the last time to `cost`.
    fn pay(&self, cost: &mut Cost) {
        for nodes in self.nodes.iter().flatten() {
            let paid = nodes.1.take();
            cost.paths += paid.paths;
            cost.gradients += paid.gradients;
            cost.hessians += paid.hessians;
        }
    }

    /// Every level of two atoms. `None` for other molecules, with the whole rotation, and where
    /// the wave functions along the bond do not give the levels that carry the rate.
    fn of_bond(
        &mut self,
        molecule: &'a Molecule,
        rotation: Rotation,
        coupling: f64,
        cost: &mut Cost,
    ) -> Option<&LevelsOfABond> {
        if molecule.modes() != 1 || rotation == Rotation::Whole {
            return None;
        }
        let known = self.bonds.iter().position(|(own, _)| *own == rotation);
        let index = known.unwrap_or_else(|| {
            let found = self.levels_of_bond(molecule, rotation, coupling, cost);
            self.bonds.push((rotation, found));
            self.bonds.len() - 1
        });
        self.bonds[index].1.as_ref()
    }

    fn levels_of_bond(
        &mut self,
        molecule: &'a Molecule,
        rotation: Rotation,
        coupling: f64,
        cost: &mut Cost,
    ) -> Option<LevelsOfABond> {
        let square = match rotation {
            Rotation::Without => 0.0,
            Rotation::Momentum(momentum) => square_of(momentum),
            Rotation::Whole => return None,
        };
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let count = molecule.crossings.kinds[0].count as f64;
        let HeldBond { bond, .. } = self.exact_bond(molecule, cost)?;
        let levels = bond.level_rates(square)?;
        if levels.iter().any(|own| own.product == Product::Failed) {
            return None;
        }
        let levels = levels.into_iter().map(|own| {
            let weight = 2.0 * PI * own.rate();
            SharpLevel {
                energy_kcal_mol: (own.level.energy - zero_point) / KCAL_MOL,
                weight_kcal_mol: count * coupling * coupling * weight / KCAL_MOL,
                energy_error_kcal_mol: None,
                ln_weight_error: None,
                time_integral_factor: Some(1.0),
            }
        });
        Some(LevelsOfABond {
            levels: levels.collect(),
            complete_to: bond.highest(),
        })
    }

    /// Both states of two atoms along the bond. The samples are the same for all rows.
    fn exact_bond(&mut self, molecule: &'a Molecule, cost: &mut Cost) -> Option<&HeldBond> {
        let (highest, fastest) = (self.highest, self.fastest);
        let bond = self.bond.get_or_insert_with(|| {
            let [kind] = &molecule.crossings.kinds[..] else {
                return None;
            };
            if molecule.modes() != 1 {
                return None;
            }
            let rotation = match fastest {
                0 => Rotation::Without,
                momentum => Rotation::Momentum(momentum),
            };
            let channel = Channel::new(molecule, kind, rotation).ok()?;
            let listed = channel.bond_crossing() + LISTED_KELVIN * KB_HARTREE;
            channel.exact_bond(listed.max(highest), cost)
        });
        bond.as_ref()
    }

    /// The levels from cold thermal paths, for each kind of crossing.
    fn apart(&mut self, rotation: Rotation) -> Result<&mut Vec<LowestLevels>, String> {
        let known = self
            .by_rotation
            .iter()
            .position(|(own, _)| *own == rotation);
        let index = known.unwrap_or_else(|| {
            let of_nodes = |nodes: &mut Result<ColdPaths<'a>, String>| {
                let (nodes, _) = nodes.as_mut().map_err(|reason| reason.clone())?;
                LowestLevels::separate(nodes, rotation)
            };
            let levels = self.nodes.iter_mut().map(of_nodes).collect();
            self.by_rotation.push((rotation, levels));
            self.by_rotation.len() - 1
        });
        let levels = self.by_rotation[index].1.as_mut();
        levels.map_err(|reason| reason.clone())
    }

    fn find(
        &mut self,
        molecule: &Molecule,
        energy: f64,
        rotation: Rotation,
    ) -> Result<Separate, String> {
        self.apart(rotation)?;
        let own = self
            .by_rotation
            .iter_mut()
            .find(|(own, _)| *own == rotation);
        let Some((_, Ok(channels))) = own else {
            return Err("the levels are not known".to_string());
        };
        let counts = molecule
            .crossings
            .kinds
            .iter()
            .map(|kind| molecule.crossings.ways(kind));
        let mut levels = Vec::new();
        let mut parts = Ok(CountedPart::default());
        let mut whole_time = true;
        let mut too_close = None;
        let mut warnings = Vec::new();
        for ((channel, count), nodes) in channels.iter_mut().zip(counts).zip(&mut self.nodes) {
            let (nodes, _) = nodes.as_mut().map_err(|reason| reason.clone())?;
            levels.extend(channel.sharp(count));
            whole_time &= channel.has_whole_time();
            too_close = too_close.or(channel.too_close(energy));
            let own = channel.smooth_part(nodes, energy);
            parts = parts.and_then(|parts: CountedPart| own.map(|own| parts.plus(count, own)));
            let far = |misfit: &Misfit| misfit.log_ratio.abs() > ln_certified(DOUBTFUL_SUM);
            warnings.extend(channel.misfit.filter(far).map(|misfit| {
                format!(
                    "at {:.0} K the lowest levels and N(E) without them add up to {:.2} times the \
                     thermal rate, because the instanton is not a sum over separate levels there",
                    misfit.kelvin,
                    exp_certified(misfit.log_ratio)
                )
            }));
        }
        let smooth = match parts {
            Ok(part) => {
                let any = whole_time && part.leading > 0.0;
                Some(SmoothPart {
                    cumulative_probability: part.leading,
                    time_integral_factor: any.then(|| part.whole / part.leading),
                    ln_error: any
                        .then(|| part.error / part.leading)
                        .filter(|error| error.is_finite()),
                })
            }
            Err(reason) => {
                warnings.push(format!(
                    "N(E) without the lowest levels has no number: {reason}"
                ));
                None
            }
        };
        Ok(Separate {
            levels: Some(levels),
            smooth,
            too_close,
            warning: joined(warnings),
        })
    }
}

/// The lowest of these frequencies above [`NO_VIBRATION`].
fn softest_vibration(frequencies: impl Iterator<Item = f64>) -> f64 {
    frequencies
        .filter(|frequency| *frequency > NO_VIBRATION)
        .fold(f64::INFINITY, f64::min)
}

fn cold_paths<'a>(
    molecule: &'a Molecule,
    kind: &'a EquivalentCrossings,
    coupling: f64,
) -> Result<ColdPaths<'a>, SiError> {
    let channel = Channel {
        for_levels: true,
        ..Channel::new(molecule, kind, Rotation::Without)?
    };
    channel.shift_paths(Shifted::Always);
    let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
    let mut searched = Cost::default();
    let ([softest, resting], level) = channel.softest_vibrations(zero_point, &mut searched);
    let cost = Rc::new(Cell::new(searched));
    let paid = Rc::clone(&cost);
    let nodes = ThermalNodes::new(softest, move |beta| {
        let path = instanton(&channel, beta, coupling)?;
        let mut sum = paid.get();
        sum.paths += 1;
        sum.gradients += path.calls.gradients;
        sum.hessians += path.calls.hessians;
        paid.set(sum);
        let linear = path.dtn.rigid_modes == 5;
        let turning = |rotor: Result<Rotor, SiError>| {
            rotor
                .and_then(|rotor| rotor.log_partition(Rotation::Whole))
                .map_or(f64::NAN, |log| log(beta))
        };
        Ok(ThermalNode {
            log: channel.log_internal_flux(&path, beta) + beta * zero_point,
            log_factor: channel.log_time_factor(&path, beta, coupling),
            error: path.error.total().unwrap_or(f64::INFINITY),
            noise: molecule.deviation_by_path(&path).unwrap_or(0.0),
            moments: path.dtn.moments_path,
            linear,
            change_of_shape: turning(Rotor::of_moments(path.dtn.moments_path, linear))
                - turning(Rotor::of_atoms(path.orbit.hop(), &channel.masses)),
        })
    });
    let nodes = nodes
        .starting_from(resting)
        .with_floor(level - zero_point)
        .with_noise_of_zero(molecule.deviation_of_the_lowest_level()?.unwrap_or(0.0));
    Ok((nodes, cost))
}

/// The crossing points of one kind with their golden-rule path.
pub(super) struct Crossed<'a> {
    pub channel: Channel<'a>,
    pub path: LobattoGoldenRate,
    /// `ln k` of all of them, in atomic units.
    pub log_rate: f64,
    /// `ln(k Q)` of one of them with the partition function `Q` of the vibrations of the
    /// reactant, without the turn of the molecule as a rigid body.
    pub log_internal: f64,
    /// `ln` of the instanton over the exact rate on the harmonic surfaces.
    pub log_ratio_to_exact: Option<f64>,
    /// Whether the error is not known, for a harmonic bend that is too wide or a lower well.
    pub is_open: bool,
}

/// The crossing points of one kind.
pub(super) struct Channel<'a> {
    molecule: &'a Molecule,
    kind: &'a EquivalentCrossings,
    /// Of the coordinates of the crossing point, in atomic units.
    masses: Vec<f64>,
    split: RigidSplit,
    /// The bends at the minimum of the reactant and in the crossing.
    bends: [Option<BendPlane>; 2],
    /// Their moments of inertia about the long axis, where they are not linear.
    moments: [Option<f64>; 2],
    /// The bends of both states at a straight crossing point.
    angles: Option<[AngleForces; 2]>,
    /// Share of the reactant in the energy of the crossing.
    share: f64,
    /// The seam of two states from files that are bent at both structures.
    seam: Option<FlatSeam>,
    /// Whether both have a factor in a rate at one energy.
    needed: bool,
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
    /// The last search that went to the second crossing of the quadratic surfaces.
    strayed: RefCell<Option<Strayed>>,
    /// Whether a search ends when there is no path next to its first start.
    only_near: Cell<bool>,
    /// The last temperature, as `beta`, at which a search went to a second crossing.
    went_away: Cell<Option<f64>>,
    /// Whether a search has met the path of another crossing.
    met_another: Cell<bool>,
    /// Whether every path is the one next to the path before.
    on_one_path: Cell<bool>,
    /// The last `beta` that such a path did not reach.
    beyond: Cell<Option<f64>>,
    row: Cell<Option<RowCalls>>,
    /// Hessians of the engines along the last path, and at the crossing point before it.
    nearby: RefCell<NearbyHessians>,
    /// Paths that have unstable fluctuations.
    refused: RefCell<RefusedPaths>,
    /// Why the last temperature without an instanton has none.
    without_path: RefCell<Option<String>>,
    /// The last temperature, as `beta`, whose first path was not the lowest one.
    second: RefCell<Option<(f64, SecondPath)>>,
    /// The inverse temperature and the action of each path that [`Self::path`] gave, with what the
    /// second search said about it. The rate can come from a coarser mesh than the last one.
    judged: RefCell<Vec<(f64, f64, Option<SecondPath>)>>,
    shifted: Cell<Shifted>,
    /// Whether its paths are only for the lowest levels.
    for_levels: bool,
    /// Shift of the product by `beta`, see [`Self::product_shift`].
    shifts: RefCell<Vec<(f64, Option<f64>)>>,
    /// Calls of the engines for these shifts.
    searched: Cell<Cost>,
}

/// Whether the lowest level of the product is on the other side of that of the reactant than its
/// minimum, which is at `product`, when `shift` is between their zero-point energies.
fn changes_order(product: f64, shift: f64) -> bool {
    product * (product + shift) < 0.0
}

/// Paths that have the shift of [`Channel::product_shift`]. A rate at an energy comes from paths
/// at many temperatures, and must have no step between them.
#[derive(Clone, Copy, Debug)]
enum Shifted {
    WhereNeeded,
    Always,
    Never,
}

/// What came of a path that is not the lowest one.
#[derive(Clone)]
enum SecondPath {
    /// The rate has the path of a second search. The actions are those of both. It `is_lowest` when
    /// no molecule at rest has a lower action.
    Taken {
        first: f64,
        action: f64,
        is_lowest: bool,
    },
    /// The second search ended at the first path again.
    Same,
    /// No path gives the rate.
    Missing(SiError),
    /// The product rests by this energy above the minimum of the reactant.
    Above(f64),
}

/// Whether two searches at one temperature ended at the same path. Both numbers are the same for a
/// molecule that is turned.
fn is_same_path(one: &LobattoGoldenRate, other: &LobattoGoldenRate) -> bool {
    let [one, other] = [one, other].map(|path| &path.orbit);
    let share = (one.tau() - other.tau()).abs() / one.tau();
    share < SAME_TIMES && (one.action() - other.action()).abs() < SAME_ACTION
}

/// A molecule at rest that has a lower action than a path in the same times on both surfaces.
struct LowerRest {
    action: f64,
    /// Lowest energy of the product on the way with [`Channel::product_shift`], or 0 where it comes
    /// down to the minimum of the reactant.
    energy: f64,
    /// Where the product has this energy.
    turning: Vec<f64>,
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

/// How far a search goes for a path of the engines.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Effort {
    /// Only a few steps to the path next to the start.
    Near,
    /// Any path that a search from the start finds with few Hessians.
    FewHessians,
    /// Both, and then a search with a Hessian at every node.
    Everything,
}

/// A path from the minimum of the reactant, with the Hessians along it.
struct RestingPath {
    path: LobattoGoldenRate,
    nearby: NearbyHessians,
}

/// Points of a path, in the coordinates of its surfaces.
#[derive(Clone)]
struct Start {
    /// Part of the thermal time on the reactant.
    share: f64,
    hop: Vec<f64>,
    turning: [Vec<f64>; 2],
    /// The whole path, where it is one of this temperature.
    path: Option<Rc<LobattoGoldenOrbit>>,
}

/// Whether the second derivative by the time has the hop held, for a path with this part of the
/// time on the reactant. The states can curve down together along the normal of the seam, and a
/// path is a minimum there only together with its times. In the inverted regime only a path next
/// to a barrier has a value in this form.
fn holds_hop(share: f64) -> bool {
    is_normal(share)
}

/// Largest change of a distance between two atoms from `x` to `y`. It has no rotation.
fn largest_stretch(x: &[f64], y: &[f64]) -> f64 {
    let apart =
        |x: &[f64], i: usize, j: usize| distance(&x[3 * i..3 * i + 3], &x[3 * j..3 * j + 3]);
    let pairs = (0..x.len() / 3).flat_map(|i| (0..i).map(move |j| (i, j)));
    pairs
        .map(|(i, j)| (apart(x, i, j) - apart(y, i, j)).abs())
        .fold(0.0, f64::max)
}

/// Whether two paths of the times `betas` are at the same crossing. The product of the second one is
/// higher by `rise`.
///
/// The hop then moves little. The derivatives of the action by the energy of the product and by the
/// whole time are the time on the product and the energy. Both change in one direction, so the
/// action changes by a value between those of the two paths. A path at another crossing has another
/// action.
fn same_crossing([first, second]: [&LobattoGoldenOrbit; 2], betas: [f64; 2], rise: f64) -> bool {
    let gain = |orbit: &LobattoGoldenOrbit, beta: f64| {
        rise * (beta - orbit.tau()) + orbit.energy() * (betas[1] - betas[0])
    };
    let gains = [gain(first, betas[0]), gain(second, betas[1])];
    let least = gains[0].min(gains[1]) - ACTION_ERROR;
    let most = gains[0].max(gains[1]) + ACTION_ERROR;
    largest_stretch(first.hop(), second.hop()) < SAME_CROSSING
        && (least..=most).contains(&(second.action() - first.action()))
}

/// The refusal of a rate whose path is not known with the product higher by `shift`.
fn without_rise(shift: f64, why: &SiError) -> SiError {
    SiError::runtime(format!(
        "the lowest levels of the two states are in another order than their minima, so the path in \
         the order of the minima does not give the rate, and at its crossing there is none with the \
         product moved by {:.2} kcal/mol, the difference of the zero-point energies: {why}",
        shift / KCAL_MOL
    ))
}

/// Whether a search has ended without a path. A path that was found and has no rate, or an
/// engine that fails, is another error.
fn no_path(error: &SiError) -> bool {
    matches!(
        error,
        SiError::Golden(
            GoldenRefusal::StationaryTau { .. }
                | GoldenRefusal::HoppingPoint { .. }
                | GoldenRefusal::NonMaximumCurvature { .. }
        )
    )
}

fn is_of_other_crossing(error: &SiError) -> bool {
    matches!(error, SiError::Runtime(reason) if reason == OTHER_CROSSING)
}

/// A search at `beta` that went to a second crossing.
#[derive(Clone)]
struct Strayed {
    beta: f64,
    /// The path at a higher temperature from which the way to `beta` starts.
    warm: (f64, Start),
    /// Where the way ended on the last mesh.
    end: Option<f64>,
}

/// A refusal of the kind of a path with its meaning.
fn named(error: SiError) -> SiError {
    match error {
        SiError::Golden(GoldenRefusal::OrbitIndex { even, odd }) => SiError::runtime(format!(
            "{error}: the stationary path that was found is not an instanton, because {} of its \
             fluctuations lower the action at a fixed time",
            even + odd
        )),
        _ => error,
    }
}

/// Why the error of a rate does not hold for three atoms with hydrogen or deuterium.
fn light_atoms(shape: &str) -> String {
    format!(
        "the molecule is {shape} and has three atoms, one of them hydrogen or deuterium. The error \
         does not have all that such light atoms change, and the exact rate can lie outside it"
    )
}

impl Start {
    fn of_harmonic(correlation: &Correlation, path: &QuadraticPath) -> Self {
        let turning = |state: usize| {
            let [point, _] = correlation.along(path, state, 1.0);
            point
        };
        Self {
            share: 1.0 - path.time / correlation.beta(),
            hop: path.hop.clone(),
            turning: [turning(0), turning(1)],
            path: None,
        }
    }

    fn of_path(path: &LobattoGoldenRate, beta: f64) -> Self {
        let orbit = &path.orbit;
        Self {
            share: orbit.tau() / beta,
            hop: orbit.hop().to_vec(),
            turning: [orbit.turning_reactant(), orbit.turning_product()].map(<[f64]>::to_vec),
            path: Some(Rc::new(orbit.clone())),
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
            [
                (1.0 - INVERTED_SHARE).min(self.share),
                INVERTED_SHARE.max(self.share),
            ]
        };
        Self {
            share: share.clamp(least, most),
            hop: shift(&self.hop, &old.hop, &new.hop),
            turning: [0, 1].map(|k| shift(&self.turning[k], &old.turning[k], &new.turning[k])),
            path: None,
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

/// The bends of a state at a straight geometry. `None` where it is bent or has two atoms.
fn angle_forces(x: &[f64], state: &State, masses: &[f64]) -> Result<Option<AngleForces>, SiError> {
    match RigidSplit::new(x, masses, true)?.modes {
        5 => AngleForces::new(x, &state.gradient, &state.hessian),
        _ => Ok(None),
    }
}

fn plane_of_minimum(
    x: &[f64],
    hessian: &[f64],
    masses: &[f64],
) -> Result<Option<BendPlane>, SiError> {
    let split = RigidSplit::new(x, masses, true)?;
    BendPlane::new(x, masses, &split, &mass_weighted(hessian, masses)?, None)
}

/// The plane of the bends of the two states at the crossing point `x`, and the share of the
/// reactant in its energy.
fn plane_of_crossing(
    x: &[f64],
    crossed: &[State; 2],
    masses: &[f64],
) -> Result<(Option<BendPlane>, f64), SiError> {
    let split = RigidSplit::new(x, masses, true)?;
    let slopes = [0, 1].map(|k| per_root_mass(&crossed[k].gradient, masses));
    let normal: Vec<f64> = slopes[0]
        .iter()
        .zip(&slopes[1])
        .map(|(r, p)| r - p)
        .collect();
    let share = -exact_dot_f64(&slopes[1], &normal) / exact_dot_f64(&normal, &normal);
    let hessians = [
        mass_weighted(&crossed[0].hessian, masses)?,
        mass_weighted(&crossed[1].hessian, masses)?,
    ];
    let seam = &hessians[0] * share + &hessians[1] * (1.0 - share);
    let states = States {
        hessians: hessians.each_ref(),
        normal: &normal,
        share,
    };
    let plane = BendPlane::new(x, masses, &split, &seam, Some(&states))?;
    Ok((plane, share))
}

impl<'a> Channel<'a> {
    fn new(
        molecule: &'a Molecule,
        kind: &'a EquivalentCrossings,
        rotation: Rotation,
    ) -> Result<Self, SiError> {
        let masses = coordinate_masses(&kind.masses);
        let seam = molecule.flat_seam(&masses)?;
        let split = RigidSplit::new(&molecule.crossing, &masses, true)?;
        let vibrations = masses.len() - split.modes;
        let one_is_straight = vibrations != molecule.modes();
        if one_is_straight && matches!(rotation, Rotation::Momentum(_)) {
            return Err(SiError::value(
                "one of the crossing point and the reactant minimum is linear, and the turn about \
                 its axis is a part of its bends. So their states have no angular momentum of \
                 their own, and there is no rate at one angular momentum. Leave it out for the \
                 rate with all of them",
            ));
        }
        let (crossing, share) = plane_of_crossing(&molecule.crossing, &molecule.crossed, &masses)?;
        let [reactant, product] = &molecule.crossed;
        let angles = angle_forces(&molecule.crossing, reactant, &masses)?
            .zip(angle_forces(&molecule.crossing, product, &masses)?)
            .map(|(reactant, product)| [reactant, product]);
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
        let own_masses = coordinate_masses(&molecule.masses_amu);
        let own_split = RigidSplit::new(&molecule.minimum, &own_masses, true)?;
        let moments = [
            moment_about_axis(&molecule.minimum, &own_masses, &own_split)?,
            moment_about_axis(&molecule.crossing, &masses, &split)?,
        ];
        let frame = Frame::new(&molecule.crossing, &masses, split.modes)?;
        Ok(Self {
            molecule,
            kind,
            masses,
            split,
            bends: [molecule.bends, crossing],
            moments,
            angles,
            share,
            seam,
            needed: false,
            frame,
            internal,
            rotation,
            last: RefCell::new(None),
            strayed: RefCell::new(None),
            only_near: Cell::new(false),
            went_away: Cell::new(None),
            met_another: Cell::new(false),
            on_one_path: Cell::new(false),
            beyond: Cell::new(None),
            row: Cell::new(None),
            nearby: RefCell::new(molecule.crossed.each_ref().map(|state| {
                vec![PlacedHessian {
                    fraction: 0.0,
                    hessian: state.hessian.clone(),
                }]
            })),
            refused: RefCell::default(),
            without_path: RefCell::default(),
            second: RefCell::new(None),
            judged: RefCell::default(),
            shifted: Cell::new(Shifted::WhereNeeded),
            for_levels: false,
            shifts: RefCell::default(),
            searched: Cell::default(),
        })
    }

    /// [`log_extra_turn`] of the crossing point and the reactant minimum.
    fn log_extra_turn(&self) -> f64 {
        let vibrations = self.molecule.modes();
        log_extra_turn(self.split.modes, self.masses.len() - vibrations).unwrap_or(f64::NAN)
    }

    fn planes(&self) -> [Option<&BendPlane>; 2] {
        self.bends.each_ref().map(Option::as_ref)
    }

    /// What the bends at the minimum and in the crossing change in the rate at `beta`, close to
    /// a line. See [`NearLine::new`].
    fn near_line(&self, beta: f64, may_follow: bool) -> Result<NearLine, SiError> {
        self.near_line_at([beta; 2], needed(self.planes(), beta), may_follow)
    }

    fn near_line_at(
        &self,
        betas: [f64; 2],
        needed: bool,
        may_follow: bool,
    ) -> Result<NearLine, SiError> {
        if let Rotation::Momentum(_) = self.rotation {
            return Ok(NearLine::default());
        }
        // Only a crossing on a line can have an integral over its bend.
        let may_follow = may_follow && self.moments[1].is_none();
        let unknown = |k: usize| self.bends[k].is_none() && !(k == 1 && may_follow);
        if self.log_extra_turn() != 0.0 && (0..2).any(unknown) {
            return Err(SiError::value(
                "one of the crossing point and the reactant minimum is linear, and the energy of \
                 the crossing point falls along its bend. Its second derivatives do not tell how \
                 far it is from a straight line",
            ));
        }
        NearLine::new(self.planes(), needed, betas, may_follow)
    }

    /// How the factor of `near_line` in a rate at these inverse temperatures changes with the
    /// bends at the minimum and in the crossing. `None` where the rate has no such factor.
    fn bend_slopes(
        &self,
        near_line: &NearLine,
        needed: bool,
        betas: [f64; 2],
        may_follow: bool,
    ) -> Result<Option<[BendSlopes; 2]>, SiError> {
        if near_line.is_empty() || near_line.over_all_angles {
            return Ok(None);
        }
        let may_follow = may_follow && self.moments[1].is_none();
        let factor = |planes: [Option<&BendPlane>; 2]| {
            NearLine::new(planes, needed, betas, may_follow).map(|found| found.ln_factor())
        };
        let [reactant, crossing] = self.planes();
        Ok(Some([
            BendSlopes::new(reactant, |own| factor([Some(own), crossing]))?,
            BendSlopes::new(crossing, |own| factor([reactant, Some(own)]))?,
        ]))
    }

    /// Standard deviation of the logarithm of a rate by the noise of the bends in the crossing,
    /// beside that of the path. The bends at the minimum have the Hessian of its vibrations and
    /// change together with them.
    fn deviation_by_bends(&self, bends: Option<&[BendSlopes; 2]>) -> Result<f64, SiError> {
        let Some([_, crossing]) = bends else {
            return Ok(0.0);
        };
        let found = self
            .molecule
            .deviation_by_crossing(&self.masses, crossing)?;
        Ok(found.unwrap_or(0.0))
    }

    /// `near_line` with the error of the bend of the crossing along `path`, and with the bends
    /// that are too wide. The reactant has the inverse temperature `of_reactant`.
    fn along_path(
        &self,
        near_line: NearLine,
        path: &LobattoGoldenRate,
        [of_reactant, beta]: [f64; 2],
    ) -> Result<NearLine, SiError> {
        let on_reactant = path.orbit.tau();
        let times = [on_reactant, beta - on_reactant];
        let mut near_line = near_line.along_path(self.planes()[1], times);
        if near_line.over_all_angles {
            near_line = near_line.moved_by_path(self.integral_along_path(path, beta)?);
        }
        let reactant = self.molecule.reactant_bend(of_reactant)?;
        Ok(near_line.with_bends([reactant, self.bend_of_crossing(times)?]))
    }

    /// What `path` changes in the integral over the bend of a straight crossing point, and what it
    /// leaves open.
    fn integral_along_path(
        &self,
        path: &LobattoGoldenRate,
        beta: f64,
    ) -> Result<[f64; 2], SiError> {
        let engines = self.molecule.engines.as_ref().ok_or_else(no_engine)?;
        // A path that leaves the line has other bends.
        let is_straight = path.dtn.rigid_modes == 5;
        match engines.bends[1].get().filter(|_| is_straight) {
            Some(Ok(way)) => way.borrow().along_path(beta, &mut |bend| {
                path.change_by_hessians(&mut |_, x| bend(x))
            }),
            _ => Ok([0.0; 2]),
        }
    }

    /// The softest bend of a straight crossing point after these times on the reactant and the
    /// product.
    fn bend_of_crossing(&self, times: [f64; 2]) -> Result<Option<Bend>, SiError> {
        match &self.angles {
            Some(angles) => AngleForces::softest(angles, &times),
            None => Ok(None),
        }
    }

    /// The same without a path, in the lowest crossing.
    fn bend_in_crossing(&self, beta: f64) -> Result<Option<Bend>, SiError> {
        self.bend_of_crossing([self.share, 1.0 - self.share].map(|share| beta * share))
    }

    /// Refuses a classical rate whose harmonic bend at the crossing is wider than the sphere.
    fn require_classical_bend(&self, near_line: NearLine, beta: f64) -> Result<(), SiError> {
        near_line
            .with_bends([None, self.bend_in_crossing(beta)?])
            .require_bends(&self.molecule.elements)
    }

    /// Whether the turn about the long axis is a bend in one of the two structures, and an energy
    /// has no rotation that contains it.
    fn turns_alone(&self) -> bool {
        let in_a_bend = (self.planes().into_iter().flatten()).any(BendPlane::turns_in_its_bend);
        self.rotation == Rotation::Without && (in_a_bend || self.log_extra_turn() != 0.0)
    }

    /// Whether [`Self::log_bends`] can be more than zero.
    fn has_bends(&self) -> bool {
        !matches!(self.rotation, Rotation::Momentum(_)) && (self.needed || self.turns_alone())
    }

    /// Logarithm of what the partition function of the reactant (0) or of the crossing (1) has
    /// for its bends, beside the harmonic vibrations and the part of the rotation that an energy
    /// contains.
    fn log_bends(&self, place: usize, beta: f64) -> f64 {
        if !self.has_bends() {
            return 0.0;
        }
        self.log_bends_with(self.planes(), place, self.turns_alone(), self.needed, beta)
    }

    /// The bends of the reactant and of the crossing of these two states at the crossing point. Where
    /// they have none there, it is that of the crossing of the outer states.
    fn with_planes_between<T>(
        &self,
        states: &[State; 2],
        of: impl FnOnce([Option<&BendPlane>; 2]) -> T,
    ) -> T {
        let own = plane_of_crossing(&self.molecule.crossing, states, &self.masses);
        let crossing = own.ok().and_then(|(crossing, _)| crossing);
        let [reactant, other] = self.planes();
        of([reactant, crossing.as_ref().or(other)])
    }

    /// Logarithm of what the crossing of these two states has for its bends and the turn about the
    /// axis over the reactant, for a rate from the vibrations alone. Zero for two bent structures far
    /// from a line.
    fn log_bends_between(&self, states: &[State; 2], beta: f64) -> f64 {
        self.with_planes_between(states, |planes| self.log_bends_over(planes, beta))
    }

    /// The same for the vibrations of one state at the crossing point.
    fn log_bends_of(&self, state: &State, beta: f64) -> Result<f64, SiError> {
        let hessian = mass_weighted(&state.hessian, &self.masses)?;
        let x = &self.molecule.crossing;
        let own = BendPlane::new(x, &self.masses, &self.split, &hessian, None)?;
        let [reactant, other] = self.planes();
        Ok(self.log_bends_over([reactant, own.as_ref().or(other)], beta))
    }

    /// Whether the second derivatives leave the bends of this crossing too open for a rate. See
    /// [`NearLine::new`].
    fn has_open_bends_between(&self, states: &[State; 2], beta: f64) -> bool {
        self.with_planes_between(states, |planes| {
            NearLine::new(planes, needed(planes, beta), [beta; 2], false).is_err()
        })
    }

    fn log_bends_over(&self, planes: [Option<&BendPlane>; 2], beta: f64) -> f64 {
        let needed = needed(planes, beta);
        let turns = self.turns_alone();
        let of = |place| self.log_bends_with(planes, place, turns, needed, beta);
        of(1) - of(0)
    }

    fn log_bends_with(
        &self,
        planes: [Option<&BendPlane>; 2],
        place: usize,
        turns: bool,
        needed: bool,
        beta: f64,
    ) -> f64 {
        let turn = self.moments[place].filter(|_| turns);
        let bend = planes[place].filter(|_| needed);
        turn.map_or(0.0, |moment| log_turn(moment, beta))
            + bend.map_or(0.0, |own| own.ln_factor(planes[1 - place], beta))
    }

    /// Logarithm of the partition function of the turns along a path, over that of the reactant.
    /// The path has these shares of the time at its places. It leaves out the turn about the long
    /// axis where the bends have it.
    fn log_turns_over_reactant(&self, path: &[(f64, Vec<f64>)]) -> Result<f64, SiError> {
        let masses = coordinate_masses(&self.molecule.masses_amu);
        let reactant = principal_moments(&self.molecule.minimum, &masses)?;
        let mut inverse = [0.0; 3];
        for (share, x) in path {
            for (own, moment) in inverse.iter_mut().zip(principal_moments(x, &self.masses)?) {
                *own += share / moment;
            }
        }
        let straight = self.moments.iter().any(Option::is_none);
        let first = usize::from(self.turns_alone() || straight);
        let ratios = inverse.iter().zip(&reactant).skip(first);
        Ok(-0.5
            * ratios
                .map(|(own, whole)| ln_certified(own * whole))
                .sum::<f64>())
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
        let product = engines.product_well(&self.molecule.crossing, &self.masses, linear, cost);
        let product = product
            .filter(|well| well.is_reached)
            .and_then(|well| level(well.coordinates.clone(), well.energy, &well.hessian));
        (None, product)
    }

    /// The softest vibration of both states, that of the state in which the path rests in the
    /// cold, and the lowest level of that state. `zero_point` is the energy of the lowest level at
    /// the minimum of the reactant.
    ///
    /// The path rests in the state whose lowest level is higher, and only the time there grows with
    /// `beta`. The time in the other state stays that of the hop. A soft vibration of that state
    /// separates no levels of the rate, unless both lowest levels are so close that the hop takes as
    /// long as this vibration.
    fn softest_vibrations(&self, zero_point: f64, cost: &mut Cost) -> ([f64; 2], f64) {
        let (reactant, product) = self.lowest_levels(cost);
        let own = reactant.unwrap_or(zero_point);
        let higher = product.map(|(_, level)| level).filter(|level| *level > own);
        let product_is_higher = higher.is_some();
        let [reactant, product] = self
            .internal
            .each_ref()
            .map(|surface| softest_vibration(surface.frequencies().into_iter().flatten()));
        let minimum = softest_vibration(self.molecule.frequencies.iter().copied());
        let reactant = reactant.min(minimum);
        let softest = reactant.min(product);
        // An engine can have a product minimum without having one next to the crossing point.
        let resting = Some(if product_is_higher { product } else { reactant });
        let resting = resting.filter(|one| one.is_finite());
        ([softest, resting.unwrap_or(softest)], higher.unwrap_or(own))
    }

    /// The states of the quadratic surface of the reactant at the crossing point, at an energy
    /// above the lowest level that it has there. `None` for a surface without a minimum.
    fn reactant_states(&self, above: f64) -> Result<Option<AtEnergy>, NoResult> {
        let Some(frequencies) = self.internal[0].frequencies() else {
            return Ok(None);
        };
        let rotor = Rotor::of_atoms(&self.molecule.crossing, &self.masses)?;
        reactant_states(&frequencies, &rotor, self.rotation, above).map(Some)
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

    /// Place of a geometry in the mass-weighted internal coordinates of the crossing point, with
    /// the molecule turned onto it. `None` where its atoms are close to a line.
    pub fn coordinates(&self, x: &[f64]) -> Option<Vec<f64>> {
        let (_, moved) = self.frame.onto(x)?;
        let weighted: Vec<f64> = moved
            .iter()
            .zip(&self.masses)
            .map(|(moved, mass)| moved * mass.sqrt())
            .collect();
        Some(self.along_internal(&weighted))
    }

    fn along_internal(&self, vector: &[f64]) -> Vec<f64> {
        let columns = self.split.internal.columns().into_iter();
        columns
            .map(|column| exact_dot_f64(&column.to_vec(), vector))
            .collect()
    }

    /// A gradient at `x` in these coordinates.
    pub fn reduced_slope(&self, x: &[f64], gradient: &[f64]) -> Option<Vec<f64>> {
        let (rotation, _) = self.frame.onto(x)?;
        let gradient = turned_vector(&rotation, gradient);
        Some(self.along_internal(&per_root_mass(&gradient, &self.masses)))
    }

    /// A state at `x` in these coordinates, with the place that `x` has there.
    pub fn reduced(&self, x: &[f64], state: &State) -> Option<(Vec<f64>, Local)> {
        let (rotation, _) = self.frame.onto(x)?;
        let hessian = turned_hessian(&rotation, &state.hessian, x.len());
        let weighted = mass_weighted(&hessian, &self.masses).ok()?;
        Some((
            self.coordinates(x)?,
            Local {
                energy: state.energy,
                gradient: self.reduced_slope(x, &state.gradient)?,
                hessian: row_major(&self.split.reduce(&weighted)),
            },
        ))
    }

    /// The minimum of the reactant on its surface around the crossing point.
    pub fn quadratic_minimum(&self) -> Option<Vec<f64>> {
        self.internal[0].bottom().map(|(place, _)| place)
    }

    /// Displacement of the atoms from the crossing point in Cartesian coordinates.
    fn displacement(&self, internal: &[f64]) -> Vec<f64> {
        let rows = self.split.internal.rows().into_iter();
        rows.zip(&self.masses)
            .map(|(row, mass)| exact_dot_f64(&row.to_vec(), internal) / mass.sqrt())
            .collect()
    }

    pub fn geometry(&self, internal: &[f64]) -> Vec<f64> {
        let moved = self.displacement(internal);
        let atoms = self.molecule.crossing.iter().zip(&moved);
        atoms.map(|(x, step)| x + step).collect()
    }

    /// The squared distance that the atoms move as a row-major form of the internal coordinates.
    pub fn metric(&self) -> Vec<f64> {
        let n = self.split.internal.ncols();
        let moved: Vec<Vec<f64>> = (0..n)
            .map(|k| {
                let mut unit = vec![0.0; n];
                unit[k] = 1.0;
                self.displacement(&unit)
            })
            .collect();
        let row = |a: &Vec<f64>| {
            moved
                .iter()
                .map(|b| exact_dot_f64(a, b))
                .collect::<Vec<_>>()
        };
        moved.iter().flat_map(row).collect()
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

    /// Mass-weighted length of the bond of two atoms, the square root of the moment of inertia.
    fn bond_length(&self, distance: f64) -> f64 {
        self.length_of(&self.geometry(&[distance]))
    }

    fn length_of(&self, x: &[f64]) -> f64 {
        let bond = blue_norm2(&[x[3] - x[0], x[4] - x[1], x[5] - x[2]]);
        self.reduced_mass().sqrt() * bond
    }

    /// Of two atoms.
    fn reduced_mass(&self) -> f64 {
        let [first, second] = [self.masses[0], self.masses[3]];
        first * second / (first + second)
    }

    /// Energy of two atoms at the crossing, where they turn with the angular momentum of the row.
    fn bond_crossing(&self) -> f64 {
        let turning = match self.rotation {
            Rotation::Momentum(momentum) => {
                let momentum = f64::from(momentum);
                0.5 * momentum * (momentum + 1.0) / self.bond_length(0.0).powi(2)
            }
            Rotation::Without | Rotation::Whole => 0.0,
        };
        self.molecule.crossed[0].energy + turning
    }

    /// `N(E)` of two atoms for a coupling of one. `loose` is what the place of the minimum leaves
    /// of its logarithm.
    fn overlap(
        &self,
        energy: f64,
        loose: f64,
        cost: &mut Cost,
    ) -> Result<Option<Overlap>, SiError> {
        let molecule = self.molecule;
        let calls = || molecule.engines.as_ref().map_or(0, Engines::calls);
        let before = calls();
        let mut states = self.along_bond();
        let lowest = if self.rotation == Rotation::Whole {
            0.0
        } else {
            energy
        };
        let quantum = molecule.frequencies[0];
        let bond = self.bond_states(&mut states, quantum, energy, lowest);
        let held = self.product_turns(energy).is_some_and(|[place, outward]| {
            states(place)
                .is_none_or(|[_, [value, slope]]| value >= energy || slope * outward >= 0.0)
        });
        cost.gradients += (calls() - before) as usize;
        let Some(bond) = bond else {
            return Ok(None);
        };
        let known = if loose.is_finite() { loose } else { 0.0 };
        let on = |bond: &BondStates, energy: f64| match self.rotation {
            Rotation::Without => bond.probability(energy, 0.0, known),
            Rotation::Momentum(momentum) => {
                let momentum = f64::from(momentum);
                bond.probability(energy, momentum * (momentum + 1.0), known)
            }
            Rotation::Whole => bond.turning_probability(energy, known),
        };
        let at = |energy: f64| on(&bond, energy);
        let Some(found) = at(energy) else {
            return Ok(None);
        };
        // The energy counts from the lowest level, and the noise moves the minimum and this level.
        let change = |shift: f64| {
            let changes = [-shift, shift].map(|shift| {
                let moved = shift.is_finite().then(|| at(energy + shift)).flatten();
                moved.map_or(f64::INFINITY, |moved| (moved.log - found.log).abs())
            });
            changes[0].max(changes[1])
        };
        let noise = molecule.deviation_of_the_lowest_level()?.map(|deviation| {
            let of_level = change(bar_from_samples(DIRECTIONS, &[deviation]));
            let of_samples =
                noise_bar(&[self.deviation_by_samples(&bond, &found, |b| on(b, energy))]);
            blue_norm2(&[of_level, of_samples])
        });
        let remainder = found.error - known;
        let parts = [remainder, loose, change(molecule.zero_point_noise())];
        let error = parts.iter().sum::<f64>() + noise.unwrap_or(0.0);
        Ok(Some(Overlap {
            found: Probability { error, ..found },
            held,
            noise,
            remainder,
        }))
    }

    /// Standard deviation of `ln N(E)` of `bond` by the noise of the energies and slopes along it.
    fn deviation_by_samples(
        &self,
        bond: &BondStates,
        found: &Probability,
        of: impl Fn(&BondStates) -> Option<Probability>,
    ) -> f64 {
        let engines = self.molecule.engines.as_ref();
        let Some(Ok(Some(noise))) = engines.map(|engines| &engines.noise) else {
            return 0.0;
        };
        let size = noise.of_a_force() * blue_norm2(&self.displacement(&[1.0]));
        let (energies, mut signs) = (self.molecule.energy_noise(), Signs::new(4));
        let mut draw = || of(&bond.with_noise(energies, size, &mut signs));
        let changes: Option<Vec<f64>> = (0..DRAWS).map(|_| Some(draw()?.log - found.log)).collect();
        changes.map_or(f64::INFINITY, |changes| deviation_of(Ok(changes), 1.0))
    }

    /// Energy and slope of both states of two atoms at a distance from the crossing.
    fn along_bond(&self) -> impl FnMut(f64) -> Option<[[f64; 2]; 2]> + '_ {
        let along = self.displacement(&[1.0]);
        move |distance| {
            let Some(engines) = &self.molecule.engines else {
                return Some([0, 1].map(|state| self.internal[state].along(distance)));
            };
            let geometry = self.geometry(&[distance]);
            let at = |state: usize| -> Option<[f64; 2]> {
                let (value, slope) = engines.states[state].borrow_mut().one(&geometry).ok()?;
                Some([value - engines.zero, exact_dot_f64(&slope, &along)])
            };
            Some([at(0)?, at(1)?])
        }
    }

    /// The coupling as [`Self::along_bond`] has the states. `None` when it is one number.
    fn coupling_along_bond(&self) -> Option<impl Fn(f64) -> Option<[f64; 2]> + '_> {
        let reader = self.molecule.engines.as_ref()?.coupling.as_ref()?;
        let along = self.displacement(&[1.0]);
        Some(move |distance| {
            let geometry = self.geometry(&[distance]);
            let found = reader.energy_and_gradient(Part::Coupling, &geometry);
            let (value, slope) = found.ok()?;
            Some([value, exact_dot_f64(&slope, &along)])
        })
    }

    fn bond_states(
        &self,
        states: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>,
        quantum: f64,
        energy: f64,
        lowest: f64,
    ) -> Option<BondStates> {
        BondStates::new(states, quantum, energy, lowest, self.bond_turning())
    }

    /// Mass-weighted length of the bond at the crossing, and its change with the distance.
    fn bond_turning(&self) -> [f64; 2] {
        let [here, there] = [0.0, 1.0].map(|distance| self.bond_length(distance));
        [here, if there > here { 1.0 } else { -1.0 }]
    }

    /// Quantum of the reactant that its lowest function sees, from the slopes at the ends of this
    /// function. A narrow dip or bump at the minimum has another curvature there, which would give
    /// the samples a wrong distance.
    fn bond_quantum(&self, states: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>) -> f64 {
        let harmonic = self.molecule.frequencies[0];
        let [crossing, outward] = self.bond_turning();
        let rest = outward * (self.length_of(&self.molecule.minimum) - crossing);
        let mut quantum = harmonic;
        for step in 0..QUANTUM_STEPS {
            let away = quantum.sqrt().recip();
            let ends = [-away, away].map(|side| states(rest + side));
            let [Some(inner), Some(outer)] = ends else {
                return harmonic;
            };
            let curvature = (outer[0][1] - inner[0][1]) / (2.0 * away);
            if !(curvature > 0.0 && curvature.is_finite()) {
                return harmonic;
            }
            let ratio = curvature / (quantum * quantum);
            if (SAME_QUANTUM.recip()..SAME_QUANTUM).contains(&ratio) {
                return quantum;
            }
            // Half of the way after the first step, because the next width has another curvature.
            quantum *= ratio.powf(if step == 0 { 0.5 } else { 0.25 });
        }
        quantum
    }

    /// Both states of two atoms for the levels up to `highest`, or for fewer where the bond
    /// breaks before. They are the same for any angular momentum.
    fn exact_bond(&self, highest: f64, cost: &mut Cost) -> Option<HeldBond> {
        let calls = || self.molecule.engines.as_ref().map_or(0, Engines::calls);
        let before = calls();
        let mut states = self.along_bond();
        // The samples for every energy are at the same places.
        let mut known = HashMap::new();
        let mut states =
            |distance: f64| *(known.entry(distance.to_bits())).or_insert_with(|| states(distance));
        let engines = self.molecule.engines.as_ref();
        let slope_noise = match engines.map(|engines| &engines.noise) {
            Some(Ok(Some(noise))) => noise.of_a_force() * blue_norm2(&self.displacement(&[1.0])),
            _ => 0.0,
        };
        let held = self.held_on(&mut states, highest).map(|mut bond| {
            bond.sample_for_rates(&mut states);
            HeldBond { bond, slope_noise }
        });
        cost.gradients += (calls() - before) as usize;
        held.filter(|held| held.bond.product_limit().is_none_or(f64::is_finite))
    }

    /// The same on `states`.
    fn held_on(
        &self,
        states: &mut dyn FnMut(f64) -> Option<[[f64; 2]; 2]>,
        highest: f64,
    ) -> Option<BondStates> {
        let quantum = self.bond_quantum(states);
        let lowest = 0.5 * quantum;
        let mut bond = self.bond_states(states, quantum, highest, lowest);
        if bond.is_none() {
            let (mut held, mut broken) = (lowest, highest);
            for _ in 0..BREAKING_STEPS {
                let middle = 0.5 * (held + broken);
                match self.bond_states(states, quantum, middle, lowest) {
                    Some(found) => {
                        bond = Some(found);
                        held = middle;
                    }
                    None => broken = middle,
                }
            }
        }
        bond
    }

    /// Where the harmonic product turns a bond back, and the direction there. `None` where it
    /// falls apart.
    fn product_turns(&self, energy: f64) -> Option<[f64; 2]> {
        let product = &self.internal[1];
        let (slope, curvature) = (product.gradient[0], product.hessian[0]);
        if curvature <= 0.0 {
            return None;
        }
        let outward = -slope.signum();
        let square = slope * slope - 2.0 * curvature * (product.energy - energy);
        Some([
            (outward * square.max(0.0).sqrt() - slope) / curvature,
            outward,
        ])
    }

    /// `beta` of the path of two lines along the normal. The vibrations in the seam keep
    /// their zero-point energy.
    fn start_beta(&self, surface_energy: f64) -> Result<f64, SiError> {
        let (normal, slopes) = self.normal();
        if slopes[0] * slopes[1] > 0.0 {
            return Err(SiError::value(
                "a molecule in the inverted regime has no rate at a fixed energy, only at a \
                 temperature: both surfaces rise in the same direction at the crossing point",
            ));
        }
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

    /// Zero-point energy of the product minus that of the reactant, where the lowest levels of the
    /// two states are in another order than their minima. With engines both are those of the
    /// engines: the quadratic surfaces belong to the crossing point, and their minima can have
    /// another order or be missing.
    fn zero_point_shift(&self) -> Option<f64> {
        let Some(engines) = &self.molecule.engines else {
            return self.quadratic_shift();
        };
        if !is_normal(start_share(self.normal().1)) {
            return None;
        }
        let mut searched = self.searched.get();
        let (_, level) = self.lowest_levels(&mut searched);
        self.searched.set(searched);
        let well = engines.product.get()?.as_ref()?.energy;
        let shift = level?.1 - well - 0.5 * exact_sum_f64(&self.molecule.frequencies);
        changes_order(well, shift).then_some(shift)
    }

    /// The two orders of the engines where they are opposite, with the least error of the rate of
    /// `path`: `largest`, or less where the shift between the two paths is small.
    fn opposite_orders(
        &self,
        path: &LobattoGoldenRate,
        beta: f64,
        largest: f64,
    ) -> Option<OppositeOrders> {
        let engines = self.molecule.engines.as_ref()?;
        let shift = self.zero_point_shift()?;
        let minimum = engines.product.get()?.as_ref()?.energy;
        let of_states = self.internal.iter().filter_map(Quadratic::frequencies);
        let highest = of_states
            .flatten()
            .chain(self.molecule.frequencies.iter().copied())
            .fold(0.0, f64::max);
        let times = [beta, path.orbit.tau()];
        let error = largest.min(between_paths(shift, times, path.tau_curvature, highest));
        (error >= SMALLEST_CHOICE).then_some(OppositeOrders {
            minimum,
            level: minimum + shift,
            error,
        })
    }

    /// [`Self::zero_point_shift`] of the quadratic surfaces.
    fn quadratic_shift(&self) -> Option<f64> {
        if !is_normal(start_share(self.normal().1)) {
            return None;
        }
        let states = self.internal.each_ref().map(|surface| {
            let zero_point = 0.5 * exact_sum_f64(&surface.frequencies()?);
            Some([surface.bottom()?.1, zero_point])
        });
        let [Some(reactant), Some(product)] = states else {
            return None;
        };
        let shift = product[1] - reactant[1];
        changes_order(product[0] - reactant[0], shift).then_some(shift)
    }

    /// The path of the quadratic surfaces with the product higher by `shift`.
    fn raised_path(
        surfaces: [(f64, &[f64], &[f64]); 2],
        shift: f64,
        beta: f64,
    ) -> Result<QuadraticPath, SiError> {
        let [reactant, (energy, gradient, hessian)] = surfaces;
        let product = (energy + shift, gradient, hessian);
        Correlation::new([reactant, product], beta)?.convergent_path()
    }

    /// Energy that the product gets for the path at `beta`, and that its rate does not contain.
    ///
    /// In the cold the rate comes from the state whose lowest level is higher. The path of
    /// stationary action rests in the state whose minimum is higher, because the zero-point energy
    /// is in its prefactor and not in its action. When these are two states, steepest descent is on
    /// a line of the time far from the one where the correlation function is smallest, and the rate
    /// is too large without limit. With the zero-point energies in the surfaces the path rests in
    /// the right state.
    ///
    /// Both lines have the same integral. At a high temperature the path without the shift is as
    /// good, so it stays until its rate is too large by [`LARGEST_EXCESS`]. With engines this is
    /// not known without both paths. `exp(beta |E_product - E_reactant|)` with the lowest levels `E`
    /// is about the largest excess, so the path has the shift from where this is the limit.
    fn product_shift(&self, beta: f64) -> Option<f64> {
        let known = |shifts: &Vec<(f64, Option<f64>)>| {
            let mut shifts = shifts.iter();
            shifts.find(|(own, _)| *own == beta).map(|(_, own)| *own)
        };
        if let Some(shift) = known(&self.shifts.borrow()) {
            return shift;
        }
        let shift = match self.shifted.get() {
            Shifted::Never => None,
            Shifted::Always => {
                (self.zero_point_shift()).filter(|_| !self.is_without_integral(beta))
            }
            Shifted::WhereNeeded => self.needed_shift(beta),
        };
        self.shifts.borrow_mut().push((beta, shift));
        shift
    }

    fn needed_shift(&self, beta: f64) -> Option<f64> {
        let shift = self.zero_point_shift()?;
        // The shift is for the line of the integral over the time.
        if self.is_without_integral(beta) {
            return None;
        }
        let Some(engines) = &self.molecule.engines else {
            return self.needed_by_quadratic(shift, beta);
        };
        let between = (engines.product.get()?.as_ref()?.energy + shift).abs();
        (beta * between > ln_certified(LARGEST_EXCESS)).then_some(shift)
    }

    /// `shift` where the path of the quadratic surfaces without it has a rate that is too large.
    fn needed_by_quadratic(&self, shift: f64, beta: f64) -> Option<f64> {
        let correlation = self.correlation(beta).ok()?;
        let log = |path: QuadraticPath| correlation.log_leading(path.time);
        let without = log(self.stationary_path(&correlation).ok()?)?;
        let excess = without - log(Self::raised_path(self.surfaces(), shift, beta).ok()?)?;
        (excess > ln_certified(LARGEST_EXCESS)).then_some(shift)
    }

    /// Changes which paths have the shift, and forgets those that are known.
    fn shift_paths(&self, shifted: Shifted) {
        self.shifted.set(shifted);
        self.shifts.borrow_mut().clear();
        *self.last.borrow_mut() = None;
        *self.second.borrow_mut() = None;
        self.judged.borrow_mut().clear();
        *self.refused.borrow_mut() = RefusedPaths::default();
    }

    /// A hop at the crossing point and the turning points of the free fall from there.
    fn free_fall(&self, beta: f64) -> Start {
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
            path: None,
        }
    }

    /// A molecule at rest that shows that `path` does not give the rate, on the way from its hop
    /// through its turning point on the product. The second number is that of the energies which
    /// this took.
    ///
    /// The correlation function is a sum over all closed paths with the same times on the two
    /// surfaces, and the times can be changed together without a change of the rate. A path gives
    /// the rate when it has the lowest action at its own times or at others next to them.
    ///
    /// The product counts as no lower than `floor` above the minimum of the reactant.
    fn lower_at_rest(
        &self,
        path: &LobattoGoldenRate,
        beta: f64,
        floor: f64,
    ) -> (Option<LowerRest>, usize) {
        let orbit = &path.orbit;
        let Some(engines) = &self.molecule.engines else {
            return (None, 0);
        };
        // The path is compared on the surfaces where it is stationary.
        let shift = self.product_shift(beta).unwrap_or(0.0);
        let tau = orbit.tau();
        let action = orbit.action() + shift * (beta - tau);
        if !is_normal(tau / beta) {
            return (None, 0);
        }
        let mut calls = 0;
        // A state without an energy so far away says nothing about the path.
        let mut energy = |state: usize, x: &[f64]| -> Option<f64> {
            calls += 1;
            let (energy, _) = engines.states[state].borrow_mut().one(x).ok()?;
            Some(energy - engines.zero + if state == 1 { shift } else { 0.0 })
        };
        let (hop, turning) = (orbit.hop(), orbit.turning_product());
        let place = |far: f64| -> Vec<f64> {
            let atoms = hop.iter().zip(turning);
            atoms.map(|(hop, x)| hop + far * (x - hop)).collect()
        };
        let mut known = vec![(1.0, orbit.energy())];
        for far in (1..=REST_PLACES).map(|k| 2f64.powi(k)) {
            let x = place(far);
            if distance(&x, hop) > REST_REACH {
                break;
            }
            known.extend(energy(1, &x).map(|product| (far, product.max(floor + shift))));
        }
        let resting = |[reactant, product]: [f64; 2], tau: f64| {
            exact_dot_f64(&[tau, beta - tau], &[reactant, product])
        };
        // The reactant is nowhere below its minimum, so most paths do not need its energy.
        let enough = action - LOST_ACTION;
        let low = |(_, product): &(f64, f64)| resting([0.0, *product], tau) < enough;
        if !known[1..].iter().any(low) {
            return (None, calls);
        }
        let mut at_rest = Vec::new();
        for (far, product) in &known[1..] {
            at_rest.extend(energy(0, &place(*far)).map(|reactant| [reactant, *product]));
        }
        let lowest = |tau: f64| {
            let actions = at_rest.iter().map(|energies| resting(*energies, tau));
            actions.fold(f64::INFINITY, f64::min)
        };
        let least = |change: f64| {
            let path = action - 0.5 * path.tau_curvature.abs() * change * change;
            path.min(lowest(tau + change))
        };
        // The smallest of a parabola and of straight lines has one largest value.
        let (mut from, mut to) = (-tau, beta - tau);
        for _ in 0..200 {
            let third = (to - from) / 3.0;
            if least(from + third) < least(to - third) {
                from += third;
            } else {
                to -= third;
            }
        }
        let loss = action - least(0.5 * (from + to));
        if loss < LOST_ACTION {
            return (None, calls);
        }
        let lowest = lowest(tau);
        let bottom = known.iter().map(|(_, energy)| *energy);
        let bottom = bottom.fold(f64::INFINITY, f64::min).max(0.0);
        let first = known.iter().position(|(_, energy)| *energy <= bottom);
        let first = first.unwrap_or(0);
        let far = match first.checked_sub(1) {
            Some(before) => {
                let [(near, above), (far, below)] = [known[before], known[first]];
                near + (far - near) * (above - bottom) / (above - below)
            }
            None => known[first].0,
        };
        let rest = LowerRest {
            action: lowest,
            energy: bottom,
            turning: place(far),
        };
        (Some(rest), calls)
    }

    /// Where the product comes down to the minimum of the reactant on the way of the free fall.
    fn fallen(&self, beta: f64) -> Option<Vec<f64>> {
        /// Part of the way at the first place.
        const FIRST: f64 = 0.125;
        /// Secants between the last two places.
        const SECANTS: usize = 3;
        let engines = self.molecule.engines.as_ref()?;
        let fall = self.placed(self.free_fall(beta));
        if !is_normal(fall.share) {
            return None;
        }
        let energy = |x: &[f64]| -> Option<f64> {
            let (energy, _) = engines.states[1].borrow_mut().one(x).ok()?;
            Some(energy - engines.zero)
        };
        let crossing = &self.molecule.crossing;
        let place = |far: f64| -> Vec<f64> {
            let atoms = crossing.iter().zip(&fall.turning[1]);
            atoms.map(|(hop, x)| hop + far * (x - hop)).collect()
        };
        let mut above = (0.0, self.internal[1].energy);
        let mut far = FIRST;
        let mut below = loop {
            let x = place(far);
            if distance(&x, crossing) > REST_REACH {
                return None;
            }
            let own = (far, energy(&x)?);
            if own.1 <= 0.0 {
                break own;
            }
            above = own;
            far *= 2.0;
        };
        let zero =
            |[(near, high), (far, low)]: [(f64, f64); 2]| near + (far - near) * high / (high - low);
        for _ in 0..SECANTS {
            let middle = zero([above, below]);
            let own = (middle, energy(&place(middle))?);
            if own.1 > 0.0 {
                above = own;
            } else {
                below = own;
            }
        }
        Some(place(zero([above, below])))
    }

    /// The path that a search from the minimum of the reactant finds with few Hessians, for a
    /// product that comes down to it.
    ///
    /// In the cold a path rests at the minimum for most of its time. A search from the crossing
    /// point can take hundreds of steps to get there, or fail. With a higher product only
    /// [`Self::risen_path`] stays at the crossing, so there is none.
    fn resting_path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Option<RestingPath> {
        if self.rise(beta).is_some() {
            return None;
        }
        let (start, nearby) = self.start_at_rest(&self.fallen(beta)?, beta)?;
        let before = self.nearby.replace(nearby);
        let starts = [start.clone(), start];
        let found = self.search(starts, beta, coupling, options, Effort::FewHessians);
        let nearby = self.nearby.replace(before);
        if found.is_err() {
            // The searches that follow count without this one.
            self.refused.borrow_mut().begin();
        }
        let path = found.ok()?;
        Some(RestingPath { path, nearby })
    }

    /// The path next to that of the quadratic surfaces, if it can have an action close to the one
    /// of `resting` and is another path. A few steps lead there or nowhere.
    fn path_beside(
        &self,
        resting: &LobattoGoldenRate,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Option<LobattoGoldenRate> {
        let correlation = self.correlation(beta).ok()?;
        let path = self.harmonic_path(&correlation).ok()?;
        let share = 1.0 - path.time / beta;
        let is_next_to_it = (share - resting.orbit.tau() / beta).abs() < CLOSE_TIMES;
        let far = FAR_ACTION * resting.orbit.action().max(CLOSE_ACTIONS);
        if is_next_to_it || correlation.action(&path) > far {
            return None;
        }
        let starts = self.first_starts(beta);
        let found = self.search(starts, beta, coupling, options, Effort::Near);
        found.ok().filter(|path| !is_same_path(resting, path))
    }

    /// Takes the path from the minimum of the reactant as the last one.
    fn keep_resting(&self, resting: RestingPath, beta: f64) -> LobattoGoldenRate {
        *self.nearby.borrow_mut() = resting.nearby;
        *self.last.borrow_mut() = Some((beta, Start::of_path(&resting.path, beta)));
        resting.path
    }

    /// A start from the minimum of the reactant, where it rests, through the crossing point to the
    /// turning point on the product, with the Hessians that are known on the way.
    fn start_at_rest(&self, turning: &[f64], beta: f64) -> Option<(Start, NearbyHessians)> {
        /// Largest part of the time that the start has on the product.
        const LONGER: f64 = 0.5;
        let Molecule {
            crossing,
            crossed,
            minimum,
            reactant,
            ..
        } = self.molecule;
        // With other numbers of equal atoms the way would take them through each other.
        let masses = &self.kind.masses;
        let image = (self.molecule).nearer_minimum(crossing, masses, &mut Cost::default());
        let (minimum, hessian) = match &image {
            Some(image) => (image.of(minimum), image.of_hessian(&reactant.hessian)),
            None => (minimum.clone(), reactant.hessian.clone()),
        };
        let (rotation, left) = self.frame.onto(&minimum)?;
        let hessian = turned_hessian(&rotation, &hessian, minimum.len());
        let minimum = crossing.iter().zip(left).map(|(c, x)| c + x).collect();
        let steps = turning.iter().zip(crossing).zip(&self.masses);
        let steps: Vec<f64> = steps.map(|((x, c), m)| m.sqrt() * (x - c)).collect();
        // There and back with half the speed that the energy has at the crossing point.
        let time = 4.0 * blue_norm2(&steps) / (2.0 * self.internal[1].energy).sqrt();
        let share = 1.0 - (time / beta).min(LONGER);
        let start = Start {
            share,
            hop: crossing.clone(),
            turning: [minimum, turning.to_vec()],
            path: None,
        };
        let at = |fraction: f64, hessian: Vec<f64>| PlacedHessian { fraction, hessian };
        let [first, product] = crossed
            .each_ref()
            .map(|state| at(0.0, state.hessian.clone()));
        let nearby = [vec![first, at(1.0, hessian)], vec![product]];
        (share > 0.0).then_some((start, nearby))
    }

    /// `path`, or the path of a second search where a molecule at rest shows that it is not the one
    /// of the rate. `resting` is that of a search from the minimum that was made before.
    fn lowest_path(
        &self,
        mut path: LobattoGoldenRate,
        resting: Option<RestingPath>,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let keep = |second: SecondPath| *self.second.borrow_mut() = Some((beta, second));
        // A finer mesh can end at another path than the one before it.
        if self.second(beta).is_some() {
            *self.second.borrow_mut() = None;
        }
        let (rest, calls) = self.lower_at_rest(&path, beta, f64::NEG_INFINITY);
        path.calls.gradients += calls;
        let Some(rest) = rest else {
            return Ok(path);
        };
        // Only levels above the product have a rate, and no path knows where they are.
        let height = rest.energy - self.product_shift(beta).unwrap_or(0.0);
        if rest.energy > 0.0 && height > 0.0 {
            keep(SecondPath::Above(height));
            return Ok(path);
        }
        let first = path.orbit.action();
        match self.second_path(&path, resting, &rest, beta, coupling, options) {
            Ok((mut second, found)) => {
                keep(found);
                second.calls += path.calls;
                Ok(second)
            }
            Err(why) => {
                let error = SiError::runtime(format!(
                    "the search found a path with an action of {first:.2}, and a molecule at rest \
                     in the product has {:.2} in the same times, so this path does not give the \
                     rate. {why}",
                    rest.action
                ));
                keep(SecondPath::Missing(error.clone()));
                *self.last.borrow_mut() = None;
                Err(error)
            }
        }
    }

    /// `resting` or the path from [`Self::start_at_rest`], if it is `first` again or no molecule at
    /// rest is below it too.
    ///
    /// A molecule at rest has another energy on each surface, so it is no path of a rate itself.
    /// Its low action only asks for a search from there, and `first` stays when that ends at it.
    fn second_path(
        &self,
        first: &LobattoGoldenRate,
        resting: Option<RestingPath>,
        rest: &LowerRest,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<(LobattoGoldenRate, SecondPath), String> {
        let mut path = if let Some(resting) = resting {
            self.keep_resting(resting, beta)
        } else {
            let start = self.start_at_rest(&rest.turning, beta);
            let (start, nearby) = start.ok_or("There is no start for another path")?;
            *self.nearby.borrow_mut() = nearby;
            let starts = [start.clone(), start];
            let path = self
                .search(starts, beta, coupling, options, Effort::FewHessians)
                .map_err(|error| format!("A second search found no path: {error}"))?;
            *self.last.borrow_mut() = Some((beta, Start::of_path(&path, beta)));
            path
        };
        if is_same_path(first, &path) {
            return Ok((path, SecondPath::Same));
        }
        // A level of the reactant needs the product only up to its own energy. Farther down a
        // molecule at rest can have any low action.
        let [mut is_lowest, mut is_lowest_of_levels] = [true; 2];
        for (floor, passes) in [
            (f64::NEG_INFINITY, &mut is_lowest),
            (0.0, &mut is_lowest_of_levels),
        ] {
            let (lower, calls) = self.lower_at_rest(&path, beta, floor);
            path.calls.gradients += calls;
            *passes = lower.is_none();
            if *passes {
                break;
            }
        }
        let action = path.orbit.action();
        if !is_lowest_of_levels {
            return Err(format!(
                "The path of a second search has an action of {action:.2} and does not give it \
                 either"
            ));
        }
        let first = first.orbit.action();
        let found = SecondPath::Taken {
            first,
            action,
            is_lowest,
        };
        Ok((path, found))
    }

    fn surfaces(&self) -> [(f64, &[f64], &[f64]); 2] {
        self.internal.each_ref().map(|surface| {
            let Quadratic {
                energy,
                gradient,
                hessian,
            } = surface;
            (*energy, &gradient[..], &hessian[..])
        })
    }

    fn correlation(&self, beta: f64) -> Result<Correlation, SiError> {
        Correlation::new(self.surfaces(), beta)
    }

    /// The path of a rate on the quadratic surfaces, in the coordinates of these.
    fn harmonic_path(&self, correlation: &Correlation) -> Result<QuadraticPath, SiError> {
        let beta = correlation.beta();
        match self.product_shift(beta) {
            Some(shift) => Self::raised_path(self.surfaces(), shift, beta),
            None => self.stationary_path(correlation),
        }
    }

    /// The path on which the quadratic surfaces are compared with their integral over the time. Next
    /// to engines these are another molecule, whose levels can have another order. A rate at an
    /// energy has this path at every temperature, for a comparison without a step.
    fn compared_path(&self, correlation: &Correlation) -> Result<QuadraticPath, SiError> {
        if self.molecule.engines.is_none() {
            return self.harmonic_path(correlation);
        }
        let beta = correlation.beta();
        let shift = self.quadratic_shift();
        let shift = match self.shifted.get() {
            Shifted::WhereNeeded => shift.and_then(|shift| self.needed_by_quadratic(shift, beta)),
            Shifted::Always | Shifted::Never => shift,
        };
        match shift {
            Some(shift) => Self::raised_path(self.surfaces(), shift, beta),
            None => self.stationary_path(correlation),
        }
    }

    /// The path without [`Self::product_shift`].
    fn stationary_path(&self, correlation: &Correlation) -> Result<QuadraticPath, SiError> {
        match self.own_path(correlation) {
            OwnPath::OfIntegral => correlation.path(self.start_on_product()),
            OwnPath::Separate(path) => Ok(path),
            OwnPath::Ended(coldest) => Err(SiError::runtime(format!(
                "the harmonic surfaces have an instanton of the crossing point only above {:.0} K",
                1.0 / (KB_HARTREE * coldest)
            ))),
        }
    }

    /// Part of the time on the product at a high temperature.
    fn start_on_product(&self) -> f64 {
        let [reactant, product] = self.normal().1;
        1.0 - product / (product - reactant)
    }

    /// The same as a start of the engines, and whether it comes from the crossing point.
    fn harmonic_start(&self, beta: f64) -> Result<(Start, bool), SiError> {
        let correlation = self.correlation(beta)?;
        let path = self.harmonic_path(&correlation)?;
        let start = Start::of_harmonic(&correlation, &path);
        Ok((self.placed(start), path.followed))
    }

    /// A path in the internal coordinates of the crossing point as one in space.
    fn placed(&self, start: Start) -> Start {
        Start {
            share: start.share,
            hop: self.geometry(&start.hop),
            turning: start.turning.map(|point| self.geometry(&point)),
            path: None,
        }
    }

    /// Why quadratic surfaces have no instanton. Those of an engine are only a model of the
    /// molecule.
    fn missing_path(&self, beta: f64) -> Option<SiError> {
        if self.molecule.engines.is_some() {
            return None;
        }
        let correlation = self.correlation(beta);
        let path = correlation.and_then(|correlation| self.harmonic_path(&correlation));
        path.err()
    }

    /// The refusal of a row at an energy, whose paths have many temperatures. When one of these is a
    /// temperature without an instanton, the surfaces are the reason and not the numerics.
    fn refusal_at_energy(&self, error: SiError) -> NoResult {
        match self.without_path.take() {
            Some(reason) if error.to_string().contains(&reason) => NoResult::new("no-rate", reason),
            _ => error.into(),
        }
    }

    /// The exact `N(E)` of the harmonic surfaces over that of their instanton, for the averages with
    /// the [`WIDTHS`]. `energy` is that of the surfaces.
    fn log_exact_over_instanton(
        &self,
        flux: &Flux,
        energy: f64,
        coupling: f64,
    ) -> Result<Vec<Average>, String> {
        let beta = flux.at.beta;
        let text = |error: SiError| error.to_string();
        let correlation = self.correlation(beta).map_err(text)?;
        let time = self.compared_path(&correlation).map_err(text)?.time;
        let logs = self.harmonic_flux(&flux.at, &flux.path).map(|(log, _)| log);
        // The row itself is the instanton of the quadratic surfaces where these come from files. The
        // molecule turns on its path, which can move the row from the one of `logs` by several
        // tenths.
        let of_row = flux.at.log - 2.0 * ln_certified(coupling.abs());
        let own = || self.molecule.engines.is_none().then_some(of_row);
        // Where their path changes between two of the temperatures, the fit has a next order that is
        // far too large. Steepest descent has nothing left of the rate when it is below -1.
        let instanton = (flux.at.of(logs))
            .filter(|found| found.next_order > -1.0)
            .map(|found| found.log)
            .or_else(own)
            .ok_or("their instanton has no stationary temperature next to that of the row")?;
        let log_rotation = self.log_rotation(&flux.path, beta);
        let exact = if self.rotation == Rotation::Without {
            correlation.log_at_energy(time, energy, None)?
        } else {
            let linear = flux.path.dtn.rigid_modes == 5;
            let rotor = Rotor::of_moments(flux.path.dtn.moments_path, linear).map_err(text)?;
            let power = rotor.classical_power(self.rotation);
            let levels = rotor.decay(self.rotation, beta).map_err(text)?;
            let turning = |time: f64| {
                let (size, phase) = levels(time);
                let part = time / beta;
                (
                    ln_certified(size) - power * ln_certified(part.hypot(1.0)),
                    phase - power * part.atan(),
                )
            };
            correlation.log_at_energy(time, energy, Some(&turning))?
        };
        let over_instanton = |exact: Average| {
            exact.map(|log, _| Some(log + log_rotation - ln_certified(2.0 * PI) - instanton))
        };
        Ok(exact.into_iter().map(over_instanton).collect())
    }

    fn require_path(&self, beta: f64) -> Result<(), NoResult> {
        match self.missing_path(beta) {
            Some(error) => Err(NoResult::new("no-rate", error.to_string())),
            None => Ok(()),
        }
    }

    /// Starts of the first path of the engines at `beta`: one next to it, and one for a search.
    ///
    /// The product of an engine that curves down at the crossing point mostly flattens soon after.
    /// Its path then has far more time there than that of the quadratic surfaces, and a search
    /// from that one takes many Hessians or ends on another path. The free fall is closer. It has
    /// no time that is negative, so it is no start in the inverted regime.
    fn first_starts(&self, beta: f64) -> [Start; 2] {
        let fall = self.placed(self.free_fall(beta));
        match self.harmonic_start(beta) {
            Ok((start, _)) if is_normal(start_share(self.normal().1)) => [start, fall],
            Ok((start, _)) => [start.clone(), start],
            Err(_) => [fall.clone(), fall],
        }
    }

    /// The last path of the engines, moved to `beta` as the one on the quadratic surfaces moves.
    fn next_start(&self, beta: f64) -> Option<Start> {
        let (before, last) = self.last.borrow().clone()?;
        if before == beta {
            return Some(last);
        }
        Some(match [before, beta].map(|beta| self.harmonic_start(beta)) {
            [Ok((old, first)), Ok((new, second))] if first == second => last.moved(&old, &new),
            _ => Start { path: None, ..last },
        })
    }

    /// The path at `beta`, followed from another temperature, or the last `beta` that it reaches.
    /// Each step takes only the path next to the one before. The steps get shorter where there is
    /// none.
    fn followed(
        &self,
        from: f64,
        beta: f64,
        solve: &dyn Fn(Start, f64) -> Result<LobattoGoldenRate, SiError>,
    ) -> Result<LobattoGoldenRate, f64> {
        self.only_near.set(true);
        let mut reached = from;
        let mut step = COOLING;
        let mut found = Err(reached);
        while found.is_err() && step > SMALLEST_COOLING {
            let next = beta.clamp(reached / step, reached * step);
            match self.next_start(next).map(|start| solve(start, next)) {
                Some(Ok(path)) if next == beta => found = Ok(path),
                Some(Ok(_)) => {
                    reached = next;
                    found = Err(reached);
                }
                _ => step = step.sqrt(),
            }
        }
        self.only_near.set(false);
        found
    }

    /// The path at the `beta` of `strayed`, followed from a higher temperature.
    fn cooled(
        &self,
        strayed: Strayed,
        solve: &dyn Fn(Start, f64) -> Result<LobattoGoldenRate, SiError>,
    ) -> Result<LobattoGoldenRate, SiError> {
        let Strayed { beta, warm, end } = strayed.clone();
        *self.last.borrow_mut() = Some(warm.clone());
        let (from, start) = warm;
        // The warm path is one of another mesh.
        self.only_near.set(true);
        let _ = solve(start, from);
        self.followed(from, beta, solve).map_err(|reached| {
            let refusal = SiError::runtime(format!(
                "{OTHER_CROSSING}. Followed from higher temperatures, the path of this crossing \
                 point was found down to about {:.1} K and not below",
                1.0 / (KB_HARTREE * reached)
            ));
            let same_end = |end: f64| (end / reached).max(reached / end) < SMALLEST_COOLING;
            if end.is_some_and(same_end) {
                self.refused.borrow_mut().keep(beta, &refusal);
            }
            let end = Some(reached);
            *self.strayed.borrow_mut() = Some(Strayed { end, ..strayed });
            refusal
        })
    }

    /// Calls `with` with the path of `start`, or with that of the quadratic surfaces moved to
    /// `start`, which the path of a rate is next to. `None` where the start is of the other regime.
    ///
    /// The path of a coarser mesh is a few steps from the one of this mesh. From its ends alone a
    /// search can take hundreds, because the action of a cold path hardly depends on its times.
    fn guided<T>(&self, start: &Start, beta: f64, with: impl FnOnce(&Guide<'_>) -> T) -> Option<T> {
        let known = start
            .path
            .as_ref()
            .filter(|_| self.molecule.engines.is_some());
        if let Some(path) = known {
            let at = |state: usize, part: f64| path.at(state, part);
            // The degree of its elements is the only thing that can be refused.
            at(0, 0.0).ok()?;
            return Some(with(&|state: usize, part: f64| {
                at(state, part).unwrap_or_default()
            }));
        }
        let correlation = self.correlation(beta).ok()?;
        let path = self.harmonic_path(&correlation).ok()?;
        let harmonic = self.placed(Start::of_harmonic(&correlation, &path));
        if is_normal(harmonic.share) != is_normal(start.share) {
            return None;
        }
        Some(with(&|state: usize, part: f64| {
            let [point, slope] = correlation.along(&path, state, part);
            let [mut point, mut slope] = [self.geometry(&point), self.displacement(&slope)];
            for k in 0..point.len() {
                let hop = start.hop[k] - harmonic.hop[k];
                let turning = start.turning[state][k] - harmonic.turning[state][k];
                point[k] += (1.0 - part) * hop + part * turning;
                slope[k] += turning - hop;
            }
            [point, slope]
        }))
    }

    /// Logarithm of the flux on the quadratic surfaces at every temperature of `at`, and what the
    /// whole integral over the time adds to it. The rotation is that of `path`,
    /// and the bends are those of the flux.
    fn harmonic_flux(
        &self,
        at: &AtEnergy,
        path: &LobattoGoldenRate,
    ) -> [(f64, f64); INTERVALS + 1] {
        at.betas().map(|beta| {
            let logs = || {
                let correlation = self.correlation(beta).ok()?;
                let time = self.compared_path(&correlation).ok()?.time;
                Some((
                    correlation.log_leading(time)?,
                    correlation.log_integral(time),
                ))
            };
            let (leading, whole) = logs().unwrap_or((f64::NAN, None));
            let factor = whole.map_or(f64::NAN, |whole| whole - leading);
            let turned = self.log_rotation(path, beta) + self.log_bends(1, beta);
            (leading + turned, factor)
        })
    }

    /// The path next to the first start, or the one that a search finds from the second.
    ///
    /// For the first one all variables change together. This takes few steps and also finds a path
    /// that is a minimum in the time, which the search along the time leaves.
    ///
    /// The effort is that of a search with engines. One with [`Effort::FewHessians`] looks for
    /// another path than the one next to `near`.
    fn search(
        &self,
        starts: [Start; 2],
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
        effort: Effort,
    ) -> Result<LobattoGoldenRate, SiError> {
        let shift = self.product_shift(beta).unwrap_or(0.0);
        let found = self.search_raised(shift, starts, beta, coupling, options, effort)?;
        Ok(found.with_lower_product(shift))
    }

    /// [`Self::search`] with the product higher by `shift`.
    fn search_raised(
        &self,
        shift: f64,
        [near, start]: [Start; 2],
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
        effort: Effort,
    ) -> Result<LobattoGoldenRate, SiError> {
        let normal = is_normal(near.share);
        let close = LobattoGoldenOptions {
            hop_held: holds_hop(near.share),
            max_iterations: options.max_iterations.min(NEAR_ITERATIONS),
            ..options.clone()
        };
        let close_seed = near.clone().seed(beta);
        let strayed = |path: &LobattoGoldenRate| {
            let strayed = !self.on_one_path.get() && self.is_at_second_crossing(path, &near, beta);
            self.met_another.set(self.met_another.get() || strayed);
            strayed
        };
        let same = |found: Result<LobattoGoldenRate, SiError>| {
            let found = found.ok()?;
            (is_normal(found.orbit.tau() / beta) == normal && !strayed(&found)).then_some(found)
        };
        let inverted = !is_normal(start.share);
        let options = LobattoGoldenOptions {
            hop_held: holds_hop(start.share),
            ..options.clone()
        };
        let from_start = LobattoGoldenOptions {
            near_seed: inverted,
            ..options.clone()
        };
        let seed = start.seed(beta);
        let masses = self.masses.clone();
        let found = if let Some(engines) = &self.molecule.engines {
            let most = self.most_calls(beta);
            let [reactant, product] = [(0, 0.0), (1, shift)].map(|(state, raised)| EngineSide {
                engine: &engines.states[state],
                zero: engines.zero - raised,
                most: most.map_or(u64::MAX, |most| most[state]),
            });
            let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
            if let Some(field) = engines.coupling.clone() {
                pair = pair.with_coupling_field(move |hop| field.energy(Part::Coupling, hop));
            }
            let mut solve = |seed: &LobattoGoldenSeed,
                             guide: Option<&Guide<'_>>,
                             options: &LobattoGoldenOptions| {
                lobatto_golden_rule_sparse_rate(
                    &mut pair,
                    seed,
                    options,
                    &PATH_HESSIANS,
                    &mut self.nearby.borrow_mut(),
                    GRADIENT_ERROR,
                    &mut self.refused.borrow_mut(),
                    effort == Effort::Everything,
                    guide,
                )
            };
            if effort != Effort::FewHessians {
                let close =
                    self.guided(&near, beta, |guide| solve(&close_seed, Some(guide), &close));
                if let Some(found) = close.and_then(same) {
                    return Ok(found);
                }
            }
            if self.only_near.get() {
                return Err(SiError::runtime(OTHER_CROSSING));
            }
            if effort == Effort::Near {
                return Err(SiError::runtime("there is no path next to the start"));
            }
            let found = solve(&seed, None, &from_start);
            match &found {
                Err(error) if inverted && no_path(error) => solve(&seed, None, &options),
                // The harmonic path can be where the engine has no result.
                Err(SiError::Runtime(_)) if inverted => {
                    let fall = self.placed(self.free_fall(beta)).seed(beta);
                    solve(&fall, None, &from_start)
                }
                _ => found,
            }
        } else {
            let [reactant, mut product] = [0, 1].map(|state| self.turning(state));
            product.energy += shift;
            let mut pair = DiabaticPair::new(reactant, product, coupling, 1.0, masses, beta)?;
            let mut solve = |seed: &LobattoGoldenSeed,
                             guide: Option<&Guide<'_>>,
                             options: &LobattoGoldenOptions| {
                let mut refused = self.refused.borrow_mut();
                lobatto_golden_rule_recorded_rate(&mut pair, seed, guide, options, &mut refused)
            };
            let close = self.guided(&near, beta, |guide| solve(&close_seed, Some(guide), &close));
            if let Some(found) = close.and_then(same) {
                return Ok(found);
            }
            if self.only_near.get() {
                return Err(SiError::runtime(OTHER_CROSSING));
            }
            self.frame.was_lost();
            let mut found = solve(&seed, None, &from_start);
            if inverted && self.is_without_integral(beta) {
                // With the hop held its unstable direction counts as that of the time.
                let has_one_more = |error: &SiError| {
                    matches!(
                        error,
                        SiError::Golden(GoldenRefusal::OrbitIndex { even: 1, odd: 0 })
                    )
                };
                if found.as_ref().is_err_and(has_one_more) {
                    let held = LobattoGoldenOptions {
                        hop_held: true,
                        known_instanton: true,
                        ..from_start
                    };
                    found = solve(&seed, None, &held);
                }
            } else if inverted && found.as_ref().is_err_and(no_path) {
                found = solve(&seed, None, &options);
            }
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
        };
        if found.as_ref().is_ok_and(strayed) {
            return Err(SiError::runtime(OTHER_CROSSING));
        }
        found.map_err(named)
    }

    /// Calls of each engine after which no search for the path of a row goes on, or `None` where
    /// there is no limit. Only a row that had a path and whose quadratic surfaces have a second
    /// crossing has one. Where the path ends, a finer mesh loses it and starts a long search that
    /// goes there. A raised product moves the path away from the one of these surfaces without a
    /// second crossing, and has a check of its own.
    fn most_calls(&self, beta: f64) -> Option<[u64; 2]> {
        let most = self.row.get()?.most?;
        if self.rise(beta).is_some() {
            return None;
        }
        self.second_crossing(beta).map(|_| most)
    }

    /// Counts the calls of a row from here, or gives them their limit when it `has_path`.
    fn count_calls(&self, beta: f64, has_path: bool) {
        let Some(engines) = &self.molecule.engines else {
            return;
        };
        let calls = engines
            .states
            .each_ref()
            .map(|state| state.borrow().calls());
        let known = self.row.get().filter(|row| row.beta == beta);
        let mut row = known.unwrap_or(RowCalls {
            beta,
            before: calls,
            most: None,
        });
        if has_path && row.most.is_none() {
            let least = CALLS_OF_ROW * self.masses.len() as u64;
            row.most = Some([0, 1].map(|k| calls[k] + least.max(calls[k] - row.before[k])));
        }
        self.row.set(Some(row));
    }

    /// The refusal of a row whose searches have made all calls that [`Self::most_calls`] allows. No
    /// finer mesh goes on then.
    fn out_of_calls(&self, beta: f64) -> Option<SiError> {
        let engines = self.molecule.engines.as_ref()?;
        let most = self.most_calls(beta)?;
        let before = self.row.get()?.before;
        let of_row = (engines.states.iter().zip(most).zip(before))
            .filter(|((state, most), _)| state.borrow().calls() >= *most)
            .map(|((_, most), before)| most - before)
            .next()?;
        let refusal = SiError::runtime(format!(
            "the harmonic surfaces have a second crossing, and a finer mesh lost the path of this \
             crossing point. The search did not find it again within {of_row} calls of an engine"
        ));
        self.refused.borrow_mut().keep(beta, &refusal);
        Some(refusal)
    }

    /// The shift of the product at `beta` that the path of engines has.
    fn rise(&self, beta: f64) -> Option<f64> {
        self.molecule.engines.as_ref()?;
        self.product_shift(beta)
    }

    /// Sets the shift of the paths at `beta`.
    fn set_shift(&self, beta: f64, shift: Option<f64>) {
        let mut shifts = self.shifts.borrow_mut();
        shifts.retain(|(own, _)| *own != beta);
        shifts.push((beta, shift));
    }

    /// The path of the engines at `betas[1]` with the product higher by `lifts[1]`, from `path` at
    /// `betas[0]` with `lifts[0]`, if it is at the same crossing.
    fn next_path(
        &self,
        path: &LobattoGoldenRate,
        start: Start,
        betas: [f64; 2],
        lifts: [f64; 2],
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let starts = [start.clone(), start];
        let mut found = self.search_raised(
            lifts[1],
            starts,
            betas[1],
            coupling,
            options,
            Effort::Everything,
        )?;
        if !same_crossing([&path.orbit, &found.orbit], betas, lifts[1] - lifts[0]) {
            return Err(SiError::runtime(ANOTHER_CROSSING));
        }
        found.calls += path.calls;
        Ok(found)
    }

    /// The path of the engines with the product higher by `shift`, from the one without the shift.
    /// Its action and rate have the higher product.
    ///
    /// The quadratic surfaces do not lead to it. With the shift their path is often at another
    /// crossing, and a search from there ends at another crossing of the engines too. The path
    /// without the shift starts at the crossing point, and a small step of the shift moves it
    /// little, so the steps are halved until each path is at the crossing of the one before it.
    fn risen_path(
        &self,
        shift: f64,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        self.set_shift(beta, None);
        let first = self.search(
            self.first_starts(beta),
            beta,
            coupling,
            options,
            Effort::Everything,
        );
        let risen = first.and_then(|mut path| {
            let (mut lift, mut step) = (0.0, 1.0);
            while lift < 1.0 {
                let next = f64::min(lift + step, 1.0);
                let start = Start::of_path(&path, beta);
                let lifts = [lift, next].map(|part| part * shift);
                match self.next_path(&path, start, [beta; 2], lifts, coupling, options) {
                    Ok(found) => (path, lift) = (found, next),
                    Err(_) if step > SMALLEST_RISE => step *= 0.5,
                    Err(why) => return Err(without_rise(shift, &why)),
                }
            }
            Ok(path)
        });
        self.set_shift(beta, Some(shift));
        let risen = risen?;
        *self.last.borrow_mut() = Some((beta, Start::of_path(&risen, beta)));
        Ok(risen)
    }

    /// [`Self::risen_path`] from one at a higher temperature. All paths on the way have the shift.
    fn cooled_path(
        &self,
        shift: f64,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let risen = |step: i32| {
            let warm = beta / COOLING.powi(step);
            let path = self.risen_path(shift, warm, coupling, options);
            Some((warm, path.ok()?))
        };
        let warm = (1..=COOLING_STEPS).find_map(risen);
        let (mut own, mut path) = warm.ok_or_else(|| {
            SiError::runtime("the search found no path at a higher temperature either")
        })?;
        let mut step = 1.0;
        while own < beta {
            // The last step has to end at `beta` itself.
            let colder = own * COOLING.powf(step);
            let next = if colder > beta * (1.0 - 1e-9) {
                beta
            } else {
                colder
            };
            self.set_shift(next, Some(shift));
            let start = self.next_start(next);
            let start = start.unwrap_or_else(|| Start {
                path: None,
                ..Start::of_path(&path, own)
            });
            match self.next_path(&path, start, [own, next], [shift; 2], coupling, options) {
                Ok(found) => {
                    (path, own) = (found, next);
                    *self.last.borrow_mut() = Some((own, Start::of_path(&path, own)));
                }
                Err(_) if step > SMALLEST_RISE => step *= 0.5,
                Err(why) => return Err(why),
            }
        }
        Ok(path)
    }

    /// The inverse of the lowest temperature with a path where the way down to `beta` has ended.
    fn lost_at(&self, beta: f64) -> Option<f64> {
        let strayed = self.strayed.borrow();
        strayed.as_ref().filter(|own| own.beta == beta)?.end
    }

    /// The hop of the quadratic surfaces at a second crossing. `None` where the integral over the
    /// time has the path of the crossing point.
    fn second_crossing(&self, beta: f64) -> Option<Vec<f64>> {
        let second = self.correlation(beta).ok()?.convergent_path().ok()?;
        let hop = self.geometry(&second.hop);
        let is_same = |(own, _): (Start, bool)| distance(&own.hop, &hop) < SAME_CROSSING;
        let is_other = !self.harmonic_start(beta).is_ok_and(is_same);
        is_other.then_some(hop)
    }

    /// Whether the search has left `start` for the second crossing of the quadratic surfaces.
    fn is_at_second_crossing(&self, path: &LobattoGoldenRate, start: &Start, beta: f64) -> bool {
        let hop = path.orbit.hop();
        self.second_crossing(beta)
            .is_some_and(|second| distance(hop, &second) < 0.5 * distance(hop, &start.hop))
    }

    /// [`Self::search`], whose path is a start for the next one.
    fn solve(
        &self,
        starts: [Start; 2],
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        let found = self.search(starts, beta, coupling, options, Effort::Everything)?;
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
        // Three translations and two rotations.
        let linear = path.dtn.rigid_modes == 5;
        Rotor::of_moments(path.dtn.moments_path, linear)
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
        ];
        let points = points.concat();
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

    /// What the integral over the time belongs to when a singularity separates it from a path.
    fn other_crossing(&self, correlation: &Correlation) -> Option<Integral> {
        let QuadraticPath { hop, .. } = correlation.convergent_path().ok()?;
        let reactant = &self.internal[0];
        let there = self.has_crossing(&hop).ok().flatten();
        if there == Some(false) {
            return Some(Integral::OfQuadraticSurfacesOnly);
        }
        // The integral of a check ends with half a period of the slowest vibration, also where the
        // function has not died out by then.
        let log_integral = correlation.log_first_pass()?;
        let atoms = self.displacement(&hop);
        let distances = atoms.chunks(3).map(|step| exact_dot_f64(step, step).sqrt());
        Some(Integral::OfOtherCrossing(OtherCrossing {
            log_integral,
            energy: reactant.value(&hop) - reactant.energy,
            distance: distances.fold(0.0, f64::max),
            confirmed: there.is_some(),
        }))
    }

    /// Whether the molecule can cross again on the straight line to a crossing of the quadratic
    /// surfaces, by the engines or by the surfaces of the files in bonds and angles. It does not
    /// when the gap between its states keeps its sign and does not get small towards the end. A
    /// crossing beside the line is not seen. `None` where there are no such surfaces.
    fn has_crossing(&self, end: &[f64]) -> Result<Option<bool>, SiError> {
        let [reactant, product] = &self.internal;
        let on_the_way = (1..=GAPS).map(|k| {
            let part = k as f64 / GAPS as f64;
            end.iter().map(|step| part * step).collect()
        });
        let on_the_way: Vec<Vec<f64>> = on_the_way.collect();
        let quadratic = on_the_way
            .iter()
            .map(|x| (product.value(x) - reactant.value(x)).abs())
            .fold(0.0, f64::max);
        let places: Vec<Vec<f64>> = on_the_way.iter().map(|x| self.geometry(x)).collect();
        let gaps: Vec<f64> = match &self.molecule.engines {
            Some(engines) => {
                let energy = |state: usize, place: &[f64]| -> Result<f64, SiError> {
                    Ok(engines.states[state].borrow_mut().settled(place)?.0)
                };
                let gaps = places.iter().map(|x| Ok(energy(1, x)? - energy(0, x)?));
                gaps.collect::<Result<_, SiError>>()?
            }
            None => {
                let Molecule {
                    elements,
                    crossing,
                    crossed,
                    ..
                } = self.molecule;
                let energies =
                    valence::energies_at(elements, crossing, crossed, &self.masses, &places)?;
                let Some(energies) = energies else {
                    return Ok(None);
                };
                energies
                    .iter()
                    .map(|states| states[1] - states[0])
                    .collect()
            }
        };
        if !gaps.iter().all(|gap| gap.is_finite()) {
            return Ok(None);
        }
        let same_sign = gaps.windows(2).all(|pair| pair[0] * pair[1] > 0.0);
        Ok(Some(!(same_sign && gaps[GAPS - 1].abs() > 0.5 * quadratic)))
    }

    /// Whether the product bends down at the crossing point without a force along any of the bends,
    /// and the molecule holds together further out.
    ///
    /// The force is tested here and not by [`without_free_bends`], which may also leave out bends
    /// with a force when the product itself is asked. There is a force when the top along the
    /// vibration is more than half a quantum above the crossing.
    fn is_held_beyond_a_bend(&self, cost: &mut Cost) -> bool {
        let modes = self.internal[1].curvatures_and_slopes();
        let is_bent = modes.is_ok_and(|modes| {
            let (downward, upward): (Vec<_>, Vec<_>) = modes
                .into_iter()
                .partition(|[curvature, _]| *curvature < 0.0);
            let is_free = |[curvature, slope]: &[f64; 2]| slope.powi(2) <= (-curvature).powf(1.5);
            !downward.is_empty() && !upward.is_empty() && downward.iter().all(is_free)
        });
        let molecule = self.molecule;
        is_bent
            && molecule.engines.as_ref().is_some_and(|engines| {
                let masses = coordinate_masses(&molecule.masses_amu);
                engines.product_holds(&molecule.crossing, &masses, cost)
            })
    }

    /// The return with all vibrations, for a product that bends down only because a straight step
    /// also stretches its bonds. `None` where its energy falls along the bend itself.
    fn return_with_bends(&self, beta: f64) -> Option<f64> {
        let molecule = self.molecule;
        let hessians = curved_hessians(
            &molecule.elements,
            &molecule.crossing,
            &molecule.crossed,
            &self.masses,
        );
        let hessians = hessians.ok()??;
        let (curvatures, _) = linalg::eigh(&hessians[1], self.internal[1].gradient.len()).ok()?;
        if curvatures.iter().any(|curvature| *curvature < 0.0) {
            return None;
        }
        let surface = |state: usize| {
            let own = &self.internal[state];
            (own.energy, &own.gradient[..], &hessians[state][..])
        };
        let correlation = Correlation::new([surface(0), surface(1)], beta).ok()?;
        let correlation = correlation.with_more_times();
        // A reactant that bends down there has no levels, and its line comes from the path.
        correlation.returned_without_path().or_else(|| {
            let time = self.harmonic_path(&correlation).ok()?.time;
            correlation.behaviour(time)?.returned
        })
    }

    /// Whether the molecule can come back from a product that bends down at the crossing point.
    /// Its quadratic surface takes the molecule away for good along such a vibration, so only
    /// the other vibrations can show a return. `None` when nothing bends down, when the product
    /// falls apart, or when the other vibrations keep the molecule away.
    fn held(&self, beta: f64, cost: &mut Cost) -> Option<Held> {
        let held = without_free_bends(self.surfaces(), self.molecule.engines.is_some()).ok()??;
        let with_bends = self.return_with_bends(beta);
        if with_bends.is_some_and(|share| share <= DOUBTFUL_RETURN) {
            return None;
        }
        if let Some(engines) = &self.molecule.engines {
            let masses = coordinate_masses(&self.molecule.masses_amu);
            if !engines.product_holds(&self.molecule.crossing, &masses, cost) {
                return None;
            }
        }
        if with_bends.is_some() || held[0].1.is_empty() {
            return Some(Held {
                returned: with_bends,
            });
        }
        let held = held.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        let returned = Correlation::new(held, beta)
            .ok()
            .and_then(|correlation| correlation.returned_without_path());
        match returned {
            Some(share) if share <= DOUBTFUL_RETURN => None,
            // A file does not say whether it holds the molecule.
            None if self.molecule.engines.is_none() => None,
            _ => Some(Held { returned }),
        }
    }

    /// Whether the engine of the product takes the molecule apart from the crossing point.
    fn falls_apart(&self, cost: &mut Cost) -> bool {
        self.molecule.engines.as_ref().is_some_and(|engines| {
            let masses = coordinate_masses(&self.molecule.masses_amu);
            engines.product_falls_apart(&self.molecule.crossing, &masses, cost)
        })
    }

    /// The return of the molecule for a rate without a path: that of [`Self::held`], or the one that
    /// the quadratic surfaces have when both hold the molecule and the engine does not take it apart.
    fn comes_back(&self, beta: f64, cost: &mut Cost) -> Option<Held> {
        self.held(beta, cost).or_else(|| {
            let share = self.correlation(beta).ok()?.returned_without_path()?;
            (share > DOUBTFUL_RETURN && !self.falls_apart(cost)).then_some(Held {
                returned: Some(share),
            })
        })
    }

    /// The part of a thermal rate from energies where the reactant has no states.
    ///
    /// On quadratic surfaces the mean energy of the rate is `-d ln(kZ) / d beta` and its variance
    /// the second derivative, which cost no gradients. With both, a normal distribution gives
    /// the part below the lowest level. A surface that has a lowest level itself makes the rate
    /// too large by no more than its distance from the one of the minimum. Where a path next to
    /// this one is missing, the energy of this one decides.
    ///
    /// When the own lowest level is the higher one, the surface is too high at the minimum and right
    /// at the crossing point. To first order, the action has the mean of this over the path and its
    /// vibrations, see [`Self::way_to_the_bottom`].
    fn excess(&self, path: &LobattoGoldenRate, beta: f64, coupling: f64) -> Excess {
        if self.molecule.engines.is_some() {
            return Self::excess_of_path(path, beta);
        }
        let below = -path.orbit.energy();
        let lowest = 0.5 * exact_sum_f64(&self.molecule.frequencies);
        let (own, _) = self.lowest_levels(&mut Cost::default());
        let depth = own.map_or(f64::INFINITY, |level| beta * (lowest - level));
        if depth <= 0.0 && self.molecule.has_stiff_bends() {
            return Excess::Small(0.0);
        }
        if depth <= 0.0 {
            let way = self.way_to_the_bottom(beta);
            return Excess::Missing(-depth * way.map_or(1.0, |way| way.min(1.0)));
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
        let shift = self.product_shift(beta);
        let log = |step: f64| {
            let beta = beta * (1.0 + step);
            self.shifts.borrow_mut().push((beta, shift));
            // The path at `beta` is a start too, but not a good one where it changes fast.
            let closed = self.harmonic_start(beta).map(|(start, _)| start);
            let mut starts = closed.into_iter().chain([start.clone()]);
            let path = starts.find_map(|start| {
                let starts = [start.clone(), start];
                self.search(starts, beta, coupling, &options, Effort::Everything)
                    .ok()
            })?;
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

    /// How far a rate goes from the crossing point to the minimum of its quadratic reactant surface,
    /// as a share `s` of this way and in the mean over the whole time. `None` where it is not known.
    ///
    /// This is the largest mean of `|s|` with the mean of `s^2` over the time on the reactant. A
    /// reactant that is higher by `c s^2` changes `ln k` by `-c` times the integral of this over
    /// the time, on the path and in all vibrations around it.
    fn way_to_the_bottom(&self, beta: f64) -> Option<f64> {
        let (bottom, _) = self.internal[0].bottom()?;
        let whole = exact_dot_f64(&bottom, &bottom);
        let [(energy, gradient, hessian), product] = self.surfaces();
        let shift = self.product_shift(beta);
        let changed = |height: f64| {
            let n = bottom.len();
            let more =
                |cell: usize| 2.0 * height * bottom[cell / n] * bottom[cell % n] / whole.powi(2);
            let hessian: Vec<f64> = (hessian.iter().enumerate())
                .map(|(cell, curvature)| curvature + more(cell))
                .collect();
            let surfaces = [(energy, gradient, &hessian[..]), product];
            let correlation = Correlation::new(surfaces, beta).ok()?;
            let path = match shift {
                Some(shift) => Self::raised_path(surfaces, shift, beta),
                None => self.stationary_path(&correlation),
            };
            let time = path.ok()?.time;
            Some((time, correlation.log_leading(time)?))
        };
        let step = ACTION_STEP / beta;
        let ((_, higher), (_, lower)) = (changed(step)?, changed(-step)?);
        let square = (lower - higher) / (2.0 * ACTION_STEP);
        let (time, _) = changed(0.0)?;
        Some((square * (beta - time) / beta).sqrt()).filter(|way| way.is_finite())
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

    /// See [`Check::second`].
    fn second(&self, beta: f64) -> Option<SecondPath> {
        let second = self.second.borrow();
        let (known, second) = second.as_ref()?;
        (*known == beta).then(|| second.clone())
    }

    /// What the second search said about this path, and not about that of another mesh.
    fn second_of(&self, path: &LobattoGoldenRate, beta: f64) -> Option<SecondPath> {
        let judged = self.judged.borrow();
        let own = (judged.iter().rev())
            .find(|(known, action, _)| *known == beta && *action == path.orbit.action());
        own.map_or_else(|| self.second(beta), |(_, _, second)| second.clone())
    }

    /// See [`Check::elsewhere`]. In the inverted regime a path never comes from the crossing point,
    /// and the path of an engine is not the one of the quadratic surfaces.
    fn elsewhere(&self, path: &LobattoGoldenRate, beta: f64) -> Option<f64> {
        let normal = is_normal(start_share(self.normal().1));
        let shifted = self.product_shift(beta).is_some();
        if self.molecule.engines.is_some()
            || !normal
            || shifted
            || self.harmonic_start(beta).ok()?.1
        {
            return None;
        }
        Some(distance(path.orbit.hop(), &self.molecule.crossing))
    }

    /// What the harmonic surfaces of the crossing point say about the rate.
    fn miss(&self, check: &Check) -> Option<Miss> {
        if !self.can_miss() {
            return None;
        }
        check.quadratic.as_ref().ok().map(QuadraticCheck::miss)
    }

    /// Whether [`super::miss`] knows what the instanton leaves out. Not for two atoms, and not
    /// when only one of the two structures is linear, because the harmonic surface of the other
    /// one then has another number of bends.
    fn can_miss(&self) -> bool {
        let [reactant, crossing] = self.moments.map(|moment| moment.is_some());
        self.molecule.elements.len() >= 3 && reactant == crossing
    }

    /// Logarithm of the instanton over the integral over the time on the same surfaces for atoms so
    /// heavy that nothing tunnels. All of it comes from a crossing that is not flat, where the
    /// energy grows faster along the bends than their second derivatives say. An integral over the
    /// bends has this from the engines.
    fn log_ratio_of_heavy_atoms(&self, beta: f64) -> Option<f64> {
        let surfaces = self.surfaces().map(|(energy, gradient, hessian)| {
            let slopes: Vec<f64> = gradient.iter().map(|g| g / HEAVIER.sqrt()).collect();
            let curvatures: Vec<f64> = hessian.iter().map(|h| h / HEAVIER).collect();
            (energy, slopes, curvatures)
        });
        let surfaces = surfaces
            .each_ref()
            .map(|(energy, slopes, curvatures)| (*energy, &slopes[..], &curvatures[..]));
        let correlation = Correlation::new(surfaces, beta).ok()?;
        let time = self.stationary_path(&correlation).ok()?.time;
        let integral = (correlation.behaviour(time))
            .and_then(|behaviour| behaviour.log_integral)
            .or_else(|| correlation.log_first_pass())?;
        let ratio = correlation.log_leading(time)? - integral;
        ratio.is_finite().then_some(ratio)
    }

    /// Compares the instanton with the integral over the real time on the quadratic surfaces.
    ///
    /// The path of the rate turns with the molecule, and the correlation function does not. So
    /// both the integral and its leading order come from this function and never from the path
    /// of the rate.
    fn check(&self, path: &LobattoGoldenRate, beta: f64, cost: &mut Cost) -> Check {
        let searched = self.searched.take();
        cost.gradients += searched.gradients;
        cost.hessians += searched.hessians;
        let held = self.held(beta, cost);
        let quadratic = match held {
            Some(_) => Err(SiError::runtime(
                "the harmonic surfaces have a second path along a bend that the product holds",
            )),
            None => self.quadratic_check(beta, cost),
        };
        Check {
            held,
            quadratic,
            image: self.farthest_image(path),
            elsewhere: self.elsewhere(path, beta),
            second: self.second_of(path, beta),
        }
    }

    fn quadratic_check(&self, beta: f64, cost: &mut Cost) -> Result<QuadraticCheck, SiError> {
        let correlation = self.correlation(beta)?;
        let time = self.compared_path(&correlation)?.time;
        let behaviour = correlation.behaviour(time);
        let returned = behaviour.and_then(|behaviour| behaviour.returned);
        let with_bends = return_only_in_straight_steps(returned, || {
            self.return_with_bends(beta)
                .filter(|_| correlation.bends_down(1))
        });
        let doubtful = |share: Option<f64>| share.is_some_and(|share| share > DOUBTFUL_RETURN);
        let open = behaviour.filter(|own| doubtful(returned) || own.log_integral.is_none());
        let returned = with_bends.or(returned);
        Ok(QuadraticCheck {
            log_first_pass: open.and_then(|_| correlation.log_first_pass()),
            returned,
            falls_apart: doubtful(returned) && self.falls_apart(cost),
            integral: match behaviour {
                Some(behaviour) => {
                    Integral::OfPath(behaviour.log_integral.filter(|_| with_bends.is_none()))
                }
                None => self
                    .other_crossing(&correlation)
                    .unwrap_or(Integral::Unknown),
            },
            log_leading: correlation.log_leading(time),
            reactant_bends_down: correlation.bends_down(0),
        })
    }
}

impl ThermalPaths for Channel<'_> {
    fn options(&self, beta: f64) -> LobattoGoldenOptions {
        let exact = LobattoGoldenOptions {
            free_cartesian: true,
            reactant_check: ReactantCheck::NoReactant,
            ..LobattoGoldenOptions::default()
        };
        let Some(engines) = &self.molecule.engines else {
            return exact;
        };
        // A finer mesh only gets shorter elements, and the error of the gradient at a node is
        // proportional to the length of its element, so this holds on every mesh.
        let nodes = (exact.elements_reactant + exact.elements_product) as f64;
        LobattoGoldenOptions {
            extra_quad_nodes: 0,
            newton_tolerance: (GRADIENT_ERROR * beta / nodes).max(ENGINE_TOLERANCE),
            newton_goal: Some(PATH_GOAL),
            min_split: 1e-4,
            keep_hessians: matches!(engines.noise, Ok(Some(_)))
                || self.angles.is_some() && self.molecule.elements.len() == 3,
            ..exact
        }
    }

    fn path(
        &self,
        beta: f64,
        coupling: f64,
        options: &LobattoGoldenOptions,
    ) -> Result<LobattoGoldenRate, SiError> {
        if let Some(refusal) = self.refused.borrow().settled(beta) {
            return Err(refusal);
        }
        if let Some(refusal) = self.missing_path(beta) {
            self.without_path.replace(Some(refusal.to_string()));
            return Err(refusal);
        }
        self.refused.borrow_mut().begin();
        self.count_calls(beta, false);
        // A finer mesh does not change which path is the right one.
        if let Some(SecondPath::Missing(error)) = self.second(beta) {
            return Err(error);
        }
        let same = |last: &Option<(f64, Start)>| matches!(last, Some((known, _)) if *known == beta);
        let mut checked = same(&self.last.borrow());
        let last = self.next_start(beta);
        let solve = |starts: [Start; 2], beta: f64| self.solve(starts, beta, coupling, options);
        let rise = self.rise(beta);
        let again = |last: Start, beta: f64| {
            let hop = last.hop.clone();
            let found = solve([last.clone(), last], beta)?;
            if rise.is_none() || largest_stretch(&hop, found.orbit.hop()) < SAME_CROSSING {
                return Ok(found);
            }
            Err(SiError::runtime(ANOTHER_CROSSING))
        };
        let first = || match rise {
            Some(shift) => {
                let risen = self.risen_path(shift, beta, coupling, options)?;
                Ok(risen.with_lower_product(shift))
            }
            None => solve(self.first_starts(beta), beta),
        };
        let alone = last.is_none();
        // Few elements lose the path on the way down, and what they have last is no start for more
        // of them.
        let strayed = self.strayed.borrow().clone();
        let strayed = strayed.filter(|strayed| strayed.beta == beta);
        let follows = strayed.is_some();
        let next = last.filter(|_| checked || !follows);
        let from_start = || match strayed {
            Some(strayed) => self.cooled(strayed, &again),
            None => first(),
        };
        let one_path = self.on_one_path.get() && next.is_some();
        checked |= one_path;
        let mut resting = None;
        let mut found = match next {
            Some(_) if one_path => {
                let from = self.last.borrow().as_ref().map_or(beta, |(from, _)| *from);
                self.followed(from, beta, &again).map_err(|_| {
                    self.beyond.set(Some(beta));
                    SiError::runtime(OTHER_CROSSING)
                })
            }
            Some(last) => again(last, beta).or_else(|_| {
                *self.last.borrow_mut() = None;
                checked = false;
                from_start()
            }),
            // Only the path of the crossing point counts here, or the one from a warm path.
            None if follows || self.on_one_path.get() => from_start(),
            None => match self.resting_path(beta, coupling, options) {
                None => from_start(),
                Some(mut own) => {
                    let beside = self.path_beside(&own.path, beta, coupling, options);
                    Ok(if let Some(mut path) = beside {
                        path.calls += std::mem::take(&mut own.path.calls);
                        *self.last.borrow_mut() = Some((beta, Start::of_path(&path, beta)));
                        resting = Some(own);
                        path
                    } else {
                        self.keep_resting(own, beta)
                    })
                }
            },
        };
        if let Err(refusal) = &found {
            if self.refused.borrow_mut().settle(beta, refusal) {
                return found;
            }
        }
        // A first path that is hard to find from the crossing point is close to one at a
        // higher temperature.
        let went_away = found.as_ref().is_err_and(is_of_other_crossing) && !follows && !one_path;
        if went_away {
            self.went_away.set(Some(beta));
        }
        if let (true, Err(refusal), Some(shift)) = (alone, &found, rise) {
            let known = self.shifts.borrow().clone();
            let cooled = self.cooled_path(shift, beta, coupling, options);
            *self.shifts.borrow_mut() = known;
            if cooled.is_err() {
                *self.last.borrow_mut() = None;
            }
            // The first refusal is that of this temperature.
            found = cooled
                .map(|path| path.with_lower_product(shift))
                .map_err(|_| refusal.clone());
        } else if (alone || went_away) && found.is_err() {
            let hotter = |step: i32| beta / COOLING.powi(step);
            let warm = (1..=COOLING_STEPS)
                .find(|step| solve(self.first_starts(hotter(*step)), hotter(*step)).is_ok());
            let path = self.last.borrow().clone();
            if let Some(warm) = path.filter(|_| went_away && warm.is_some()) {
                let end = None;
                found = self.cooled(Strayed { beta, warm, end }, &again);
            } else {
                for step in (0..warm.unwrap_or(0)).rev() {
                    let Some(last) = self.next_start(hotter(step)) else {
                        break;
                    };
                    found = again(last, hotter(step));
                    if found.is_err() {
                        break;
                    }
                }
            }
        }
        let mut found = found.map_err(|why| self.out_of_calls(beta).unwrap_or(why))?;
        if !checked {
            found = self.lowest_path(found, resting, beta, coupling, options)?;
        }
        self.require_symmetry(&found)?;
        self.count_calls(beta, true);
        let judged = (beta, found.orbit.action(), self.second(beta));
        self.judged.borrow_mut().push(judged);
        Ok(found)
    }

    fn is_settled(&self, beta: f64) -> bool {
        self.refused.borrow().settled(beta).is_some() || self.missing_path(beta).is_some()
    }

    fn met(&self, beta: f64) -> Option<&'static str> {
        (self.went_away.get() == Some(beta)).then_some(OTHER_CROSSING)
    }

    fn keeps_to_one_path(&self, keeps: bool) -> bool {
        let two = self.met_another.get();
        if two {
            self.on_one_path.set(keeps);
            self.strayed.replace(None);
            self.last.replace(None);
        }
        two
    }

    fn beyond_the_end(&self) -> Option<f64> {
        self.beyond.take()
    }

    fn gives_up(&self) -> bool {
        self.for_levels
    }

    fn log_internal_flux(&self, path: &LobattoGoldenRate, beta: f64) -> f64 {
        path.log_rate_times_zr - self.log_rigid(path, beta)
            + self.log_rotation(path, beta)
            + self.log_bends(1, beta)
    }

    fn noise(&self, path: &LobattoGoldenRate) -> Option<f64> {
        let noise = self.molecule.deviation_by_path(path);
        noise.filter(|noise| noise.is_finite())
    }

    fn log_time_factor(&self, _: &LobattoGoldenRate, beta: f64, _: f64) -> Option<f64> {
        let correlation = self.correlation(beta).ok()?;
        let time = self.compared_path(&correlation).ok()?.time;
        Some(correlation.log_integral(time)? - correlation.log_leading(time)?)
    }
}

#[cfg(test)]
mod tests {
    use super::super::correlation::WINDOWS;
    use super::super::fixed_energy::thermal_density;
    use super::super::{csv_cells, fixed_energy, input_range::require_warm, instanton, Model};
    use super::*;
    use crate::pes::noise_place;
    use crate::crossed_lines::airy;
    use crate::dft::BOHR_PER_ANGSTROM;
    use crate::laplace_inversion::{inverse_laplace_at, ThermalLog};
    use crate::nonadiabatic_lobatto::{lobatto_golden_rule_guided_rate, lobatto_golden_rule_rate};
    use crate::spin_boson::log_vibrational_partition;
    use crate::workflow::EngineEval;

    pub(super) const LIGHT: f64 = 1.007_825_03;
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

    fn warns_of_a_return(warning: &str) -> bool {
        ["comes back", "can come back"]
            .iter()
            .any(|part| warning.contains(part))
    }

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

    /// A product that also bends down between its second and third bond, without a force at the
    /// crossing point. `tilt` makes it fall on one side, and `wall` holds it on both.
    fn bent_product(bond: Bond, tilt: f64, wall: f64) -> EngineEval {
        Box::new(move |x: &[f64]| {
            let (mut energy, mut gradient) = product_springs(x, Some(bond));
            let apart = |j: usize| [0, 1, 2].map(|k| x[3 * j + k] - x[k]);
            let bonds = [apart(2), apart(3)];
            let lengths = bonds.map(|bond| blue_norm2(&bond));
            let change = lengths[0] - lengths[1];
            energy += -0.08 * change.powi(2) + tilt * change.powi(3) + wall * change.powi(4);
            let slope = -0.16 * change + 3.0 * tilt * change.powi(2) + 4.0 * wall * change.powi(3);
            for (j, sign) in [(0, 1.0), (1, -1.0)] {
                for k in 0..3 {
                    let part = sign * slope * bonds[j][k] / lengths[j];
                    gradient[3 * (j + 2) + k] += part;
                    gradient[k] -= part;
                }
            }
            Ok((energy, gradient))
        })
    }

    pub(super) fn pyramid(hydrogen: [f64; 3], engines: bool) -> Molecule {
        pyramid_of(&[&[14.003_074], &hydrogen[..]].concat(), engines)
    }

    fn pyramid_of(masses: &[f64], engines: bool) -> Molecule {
        let [minimum, reactant, product] = ["minimum", "reactant", "product"].map(shipped);
        let engine = |product: bool| {
            let surface: EngineEval = Box::new(move |x: &[f64]| Ok(springs(x, product)));
            RefCell::new(RgpotGate::new(surface))
        };
        let engines = engines.then(|| Engines::new([engine(false), engine(true)], 0.0, 0));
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
        Molecule::new(masses, at_minimum, at_crossing, engines).unwrap()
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

    /// The search starts at the shipped crossing point with every atom moved a little.
    #[test]
    fn engines_go_to_the_lowest_crossing_next_to_the_file() {
        let engines = [false, true].map(|product| {
            let surface: EngineEval = Box::new(move |x: &[f64]| Ok(springs(x, product)));
            RefCell::new(RgpotGate::new(surface))
        });
        let masses = coordinate_masses(&[14.003_074, LIGHT, LIGHT, LIGHT]);
        let shipped = shipped("reactant");
        let search = |x: &[f64]| lowest_crossing(&engines, &shipped.elements, x, &masses).unwrap();
        let (none, lowest, states) = search(&shipped.coordinates_bohr);
        assert!(none.is_none());
        assert_eq!(lowest, shipped.coordinates_bohr);
        let mut loose = shipped.coordinates_bohr.clone();
        for (i, value) in loose.iter_mut().enumerate() {
            *value += 0.02 * (7.0 * i as f64).sin();
        }
        let (point, x, found) = search(&loose);
        let point = point.unwrap();
        assert!(valence::slope_left(&found, &masses) <= LOWEST_CROSSING);
        assert!((found[0].energy - found[1].energy).abs() < 1e-8);
        assert!((found[0].energy - states[0].energy).abs() < 1e-7);
        assert!(point.forces > 0 && (0.001..0.05).contains(&point.moved_angstrom));
        let apart = |x: &[f64], j: usize| blue_norm2(&[0, 1, 2].map(|k| x[3 * j + k] - x[k]));
        assert!((1..4).all(|j| (apart(&x, j) - apart(&lowest, j)).abs() < 1e-3));

        // Beside the seam, where no slope along it is left but the energies differ.
        let normal: Vec<f64> = (states[0].gradient.iter().zip(&states[1].gradient))
            .map(|(a, b)| b - a)
            .collect();
        let mut beside = lowest.clone();
        let step = 0.01 / blue_norm2(&normal);
        beside
            .iter_mut()
            .zip(&normal)
            .for_each(|(x, n)| *x += step * n);
        let mut slope = f64::INFINITY;
        for _ in 0..2000 {
            let at = |i: usize| State::of_engine(&engines[i], &beside).unwrap();
            let given = [at(0), at(1)];
            slope = valence::slope_left(&given, &masses);
            assert!((given[0].energy - given[1].energy).abs() > 1e-5);
            if slope <= LOWEST_CROSSING {
                break;
            }
            let share = valence::seam_share(&given, &masses);
            let force = (given[0].gradient.iter()).zip(&given[1].gradient);
            let force = force.map(|(a, b)| (1.0 - share) * a + share * b);
            beside.iter_mut().zip(force).for_each(|(x, f)| *x -= f);
        }
        assert!(slope <= LOWEST_CROSSING, "{slope:e}");
        let (point, _, found) = search(&beside);
        assert!((found[0].energy - found[1].energy).abs() < 1e-8);
        assert!((found[0].energy - states[0].energy).abs() < 1e-7);
        assert!(point.is_some());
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

    /// The turn onto the crossing point changes with the geometry, but the turned atoms are
    /// linear in the internal coordinates, so the projected Hessian is the second derivative.
    #[test]
    fn a_state_in_internal_coordinates_has_its_own_derivatives() {
        let molecule = pyramid([LIGHT, LIGHT, HEAVY], true);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let q: Vec<f64> = [31.0, -24.0, 18.0, 27.0, -15.0, 22.0].to_vec();
        let turn = [[0.36, 0.48, -0.8], [-0.8, 0.6, 0.0], [0.48, 0.64, 0.6]];
        let mut x = turned_vector(&turn, &channel.geometry(&q));
        x.iter_mut().for_each(|x| *x += 0.7);
        let farthest = distance(&channel.geometry(&q), &molecule.crossing);
        assert!(farthest > 0.5, "{farthest}");
        for state in [0, 1] {
            let there = molecule.second_order(state, &x).unwrap();
            let (place, own) = channel.reduced(&x, &there).unwrap();
            assert!(distance(&place, &q) < 1e-8, "{place:?}");
            let step = 0.05;
            for k in 0..q.len() {
                let [up, down] = [step, -step].map(|step| {
                    let mut moved = q.clone();
                    moved[k] += step;
                    let geometry = channel.geometry(&moved);
                    let (energy, gradient) = springs(&geometry, state == 1);
                    let slope = per_root_mass(&gradient, &channel.masses);
                    (energy, channel.along_internal(&slope))
                });
                let slope = (up.0 - down.0) / (2.0 * step);
                assert!((slope - own.gradient[k]).abs() < 1e-7, "{k} {slope}");
                for l in 0..q.len() {
                    let bend = (up.1[l] - down.1[l]) / (2.0 * step);
                    let own = own.hessian[k * q.len() + l];
                    assert!((bend - own).abs() < 1e-8, "{k} {l} {bend} {own}");
                }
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

    /// The pyramid with a state that curves down along its own force.
    pub(super) fn steep_pyramid(state: usize, curvature: f64) -> Molecule {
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

    /// The path between the surfaces of `internal`, which do not turn.
    fn flat_path(channel: &Channel<'_>, beta: f64, elements: usize) -> LobattoGoldenRate {
        let [reactant, product] = channel.internal.clone();
        let masses = vec![1.0; reactant.gradient.len()];
        let mut pair = DiabaticPair::new(reactant, product, 1.0, 1.0, masses, beta).unwrap();
        let correlation = channel.correlation(beta).unwrap();
        let path = channel.harmonic_path(&correlation).unwrap();
        let guide = |state: usize, part: f64| correlation.along(&path, state, part);
        let seed = Start::of_harmonic(&correlation, &path).seed(beta);
        let options = LobattoGoldenOptions {
            hop_held: holds_hop(seed.tau / beta),
            ..flat_options(elements)
        };
        lobatto_golden_rule_guided_rate(&mut pair, &seed, &guide, &options).unwrap()
    }

    fn flat_options(elements: usize) -> LobattoGoldenOptions {
        LobattoGoldenOptions {
            elements_reactant: elements,
            elements_product: elements,
            reactant_check: ReactantCheck::NoReactant,
            hop_held: true,
            ..LobattoGoldenOptions::default()
        }
    }

    /// The free fall leads the search to a wrong path here, or to none.
    #[test]
    fn a_product_that_curves_down_has_a_rate_far_below_the_crossing() {
        let molecule = steep_pyramid(1, 1.0);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        for temperature in [300.0, 200.0, 100.0, 60.0] {
            let beta = 1.0 / (KB_HARTREE * temperature);
            let correlation = channel.correlation(beta).unwrap();
            let start = channel.harmonic_path(&correlation).unwrap();
            let start = Start::of_harmonic(&correlation, &start);
            let path = Start::of_path(&flat_path(channel, beta, 2), beta);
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
        assert_eq!(row.status, "ok", "{:?}", row.warning);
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
            channel.harmonic_start(beta).is_ok_and(|(start, _)| {
                channel
                    .search(
                        [start.clone(), start],
                        beta,
                        1e-4,
                        &channel.options(beta),
                        Effort::Everything,
                    )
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
        with_level_below(pyramid([LIGHT; 3], false), depth)
    }

    /// The molecule with a crossing point at another energy, so that the lowest level of its
    /// quadratic reactant surface there is this far below that of the minimum.
    fn with_level_below(mut molecule: Molecule, depth: f64) -> Molecule {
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
            match excess(depth) {
                Excess::Small(log) => {
                    assert!((0.0..=depth + 1e-9).contains(&log), "{depth}: {log}");
                }
                // The level is above that of the minimum by the whole of this.
                Excess::Missing(log) => {
                    assert!((log + depth).abs() < 1e-9, "{depth}: {log}");
                }
                _ => panic!("{depth} is refused"),
            }
        }
        let Excess::BelowLevel(below) = excess(3.0) else {
            panic!("a level far below is not refused");
        };
        assert!((below / thermal - 3.0).abs() < 0.2, "{}", below / thermal);
    }

    /// The same bonds as files and as engines. The quadratic surface of the crossing point has its
    /// lowest level 1.6 kcal/mol too high, and the rate from files is too small in the cold.
    #[test]
    fn the_error_of_files_holds_the_rate_on_the_whole_surface() {
        for (temperature, status, least) in [
            (200.0, "approximate", 2.5),
            (300.0, "approximate", 1.2),
            (600.0, "approximate", 0.3),
            (1500.0, "ok", 0.05),
        ] {
            let [files, engines] = [false, true].map(|engines| {
                let bond: Bond = |step| pulled(step, -0.1, -0.12);
                pyramid_with([LIGHT; 3], bond, engines).thermal_row(temperature, 1e-4)
            });
            let below = engines.ln_rate.unwrap() - files.ln_rate.unwrap();
            let error = files.ln_rate_error.unwrap();
            assert!(
                (least..error).contains(&below),
                "{temperature}: {below} {error}"
            );
            assert_eq!(
                [files.status, engines.status],
                [status, "ok"],
                "{temperature}"
            );
        }
    }

    /// A surface that is too high only at the minimum changes a rate only where the path goes there.
    #[test]
    fn a_path_close_to_the_crossing_does_not_see_a_minimum_that_is_too_high() {
        let part = |temperature: f64| {
            let thermal = KB_HARTREE * temperature;
            let molecule = shifted_pyramid(-thermal);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let path = instanton(channel, 1.0 / thermal, 1e-4).unwrap();
            let Excess::Missing(log) = channel.excess(&path, 1.0 / thermal, 1e-4) else {
                panic!("{temperature}: the level is not too high");
            };
            log
        };
        let parts = [40.0, 300.0, 1000.0].map(part);
        assert!((parts[0] - 1.0).abs() < 1e-9, "{parts:?}");
        assert!(parts.is_sorted_by(|a, b| a >= b), "{parts:?}");
        assert!(parts[2] < 0.3, "{parts:?}");
    }

    /// The bend of a linear molecule is wrong at its crossing point in files. Two atoms have no bend,
    /// and engines have the real one.
    #[test]
    fn only_a_linear_molecule_from_files_has_stiff_bends() {
        for linear_reactant in [true, false] {
            assert!(!one_is_linear(linear_reactant).has_stiff_bends());
        }
        let mut both = one_is_linear(true);
        both.crossing = one_is_linear(false).crossing;
        assert!(both.has_stiff_bends());
        both.engines = pyramid([LIGHT; 3], true).engines;
        assert!(!both.has_stiff_bends());

        let mut bond = two_atoms(1000.0 * INVERSE_CM, 3.5, 2.0, 0.0);
        bond.engines = None;
        assert!(bond.is_linear() && !bond.has_stiff_bends());
    }

    /// The mean square of the way has a part of the path and a part of the vibrations around it. With
    /// 100 times the mass at a tenth of the temperature the path is the same, and the vibrations
    /// around it have a tenth of their mean square.
    #[test]
    fn the_way_to_the_bottom_has_the_vibrations_around_the_path() {
        let squares = |times: f64| {
            let beta = times.sqrt() / (KB_HARTREE * 300.0);
            let masses = [14.003_074, LIGHT, LIGHT, LIGHT].map(|mass| mass * times);
            let molecule = pyramid_of(&masses, false);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let (bottom, _) = channel.internal[0].bottom().unwrap();
            let whole = exact_dot_f64(&bottom, &bottom);
            let bottom = channel.displacement(&bottom);
            let path = instanton(channel, beta, 1e-4).unwrap();
            let share = |x: &[f64]| {
                let moved = x.iter().zip(&molecule.crossing).zip(&bottom);
                let parts = moved.zip(&channel.masses);
                let parts = parts.map(|(((x, start), step), mass)| mass * step * (x - start));
                parts.sum::<f64>() / whole
            };
            let points = path.orbit.path(0);
            let time = 0.5 * path.orbit.tau();
            let mean = points.windows(2).map(|ends| {
                let squares = [0, 1].map(|end| share(&ends[end].1).powi(2));
                (ends[1].0 - ends[0].0).abs() * 0.5 * (squares[0] + squares[1]) / time
            });
            let on_reactant = path.orbit.tau() / beta;
            let all = (channel.way_to_the_bottom(beta).unwrap() / on_reactant).powi(2);
            [mean.sum::<f64>(), all]
        };
        let [[path, light], [_, heavy], [_, heaviest]] = [1.0, 1e2, 1e4].map(squares);
        let ratio = (light - heavy) / (heavy - heaviest);
        assert!(
            light > heavy && (ratio / 10.0 - 1.0).abs() < 1e-3,
            "{ratio}"
        );
        // The sum over the points of the path leaves out both ends.
        let without = heaviest - (heavy - heaviest) / 99.0;
        assert!((path / without - 1.0).abs() < 0.03, "{path} {without}");
    }

    /// Only one of the two reactant surfaces has states between the two lowest levels. The error has
    /// the whole of it where the rate is too large, and otherwise what the path and its vibrations
    /// see of it. The row is `ok` only while it is small.
    #[test]
    fn states_of_only_one_reactant_surface_are_in_the_error() {
        let temperature = 200.0;
        let row = |depth: f64| {
            let molecule = pyramid_with([LIGHT; 3], |step| pulled(step, -0.1, -0.12), false);
            with_level_below(molecule, depth * KB_HARTREE * temperature)
                .thermal_row(temperature, 1e-4)
        };
        let same = row(0.0).ln_rate_error.unwrap();
        for (depth, part, text) in [(0.25, 0.25, "too large"), (-0.25, 0.22, "times too small")] {
            let row = row(depth);
            let more = row.ln_rate_error.unwrap() - same;
            assert!((more - part).abs() < 0.02, "{depth}: {more}");
            assert_eq!(row.status, "ok", "{depth}: {:?}", row.warning);
            let warning = row.warning.unwrap();
            assert!(warning.contains(text), "{depth}: {warning}");
        }
        for depth in [0.4, -0.4, -3.0] {
            let row = row(depth);
            let error = row.ln_rate_error.unwrap();
            assert!(error > 0.8 * depth.abs(), "{depth}: {error}");
            assert_eq!(row.status, "approximate", "{depth}");
        }
        let small = row(-0.05);
        let warning = small.warning.unwrap_or_default();
        assert_eq!(small.status, "ok", "{warning}");
        assert!(!warning.contains("too small"), "{warning}");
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
        assert!(row.refusal.is_none(), "{:?}", row.refusal);
        // The spring of the bond holds the molecule behind the place where it bends down.
        assert_eq!(row.status, "approximate");
        assert!(row.warning.unwrap().contains("can come back"));
        // A search from the closed path of the quadratic surfaces takes 263 000 calls.
        assert!(
            molecule.engine_calls().unwrap() < 40_000,
            "{:?}",
            molecule.engine_calls()
        );
    }

    #[test]
    fn the_closed_path_has_the_rate_of_the_free_fall_where_both_have_one() {
        let molecule = pyramid([LIGHT; 3], false);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let path = flat_path(channel, beta, 2);
        let correlation = channel.correlation(beta).unwrap();
        let action = correlation.action(&channel.harmonic_path(&correlation).unwrap());
        assert!((action - path.orbit.action()).abs() < 1e-8, "{action}");
        let closed = path.log_rate;
        let [reactant, product] = channel.internal.clone();
        let masses = vec![1.0; reactant.gradient.len()];
        let mut pair = DiabaticPair::new(reactant, product, 1.0, 1.0, masses, beta).unwrap();
        let start = channel.free_fall(beta).seed(beta);
        let options = flat_options(2);
        let fallen = lobatto_golden_rule_rate(&mut pair, &start, &options);
        let fallen = fallen.unwrap().log_rate;
        assert!((closed - fallen).abs() < 1e-10, "{closed} and {fallen}");
    }

    /// A search from the free fall ends on no path at a curvature of 1.3 and on a wrong one at
    /// 1.6. With engines the check still has to know the path.
    #[test]
    fn the_check_of_an_engine_takes_the_path_of_the_crossing_where_the_free_fall_misses_it() {
        let beta = 1.0 / (KB_HARTREE * 300.0);
        for curvature in [0.3, 1.3, 1.6] {
            let molecule = steep_pyramid(1, curvature);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let expected = flat_path(channel, beta, 5);
            let correlation = channel.correlation(beta).unwrap();
            let time = channel.harmonic_path(&correlation).unwrap().time;
            let off = correlation.log_leading(time).unwrap() - expected.log_rate_times_zr;
            assert!(off.abs() < 1e-8, "{curvature}: {off}");
            let off = (time - beta + expected.orbit.tau()) / beta;
            assert!(off.abs() < 1e-6, "{curvature}: {off}");
        }
    }

    /// The product falls when two hydrogens part, and the crossing point is a saddle of the seam.
    #[test]
    fn a_path_from_another_place_has_a_warning() {
        let mut molecule = pyramid([LIGHT; 3], false);
        let apart = [0, 1, 2].map(|k| molecule.crossing[6 + k] - molecule.crossing[9 + k]);
        let length = blue_norm2(&apart);
        let mut along = [0.0; 12];
        for k in 0..3 {
            along[6 + k] = apart[k] / length;
            along[9 + k] = -apart[k] / length;
        }
        for (row, a) in molecule.crossed[1].hessian.chunks_mut(12).zip(&along) {
            for (value, b) in row.iter_mut().zip(&along) {
                *value -= 0.6 * a * b;
            }
        }
        let row = molecule.thermal_row(2_000.0, 1e-4);
        assert_ne!(row.status, "refused", "{:?}", row.refusal);
        let warning = row.warning.unwrap();
        assert!(
            warning.contains("no path leads from the crossing point"),
            "{warning}"
        );
    }

    /// How a warning has the ratio to a second crossing that is in this error at a temperature.
    fn ratio_of_an_error(error: f64) -> String {
        let of_path = Miss {
            log_ratio: None,
            of_first_pass: true,
        };
        format!(
            "10^{:.1} times",
            (error - of_path.log_error()) / 10.0_f64.ln()
        )
    }

    /// The product falls so steeply at a curvature of 1.6 that it meets the reactant again close
    /// to its minimum. The integral over the time belongs to that crossing and is ten times as
    /// large. The rate of the crossing in the file hardly changes. At a curvature of 1.3 no
    /// singularity separates the integral from the path, and it is more than twice the rate,
    /// which the error holds.
    /// With the second crossing the error has the distance to it.
    #[test]
    fn a_rate_stays_at_its_crossing_where_the_surfaces_cross_again() {
        let [once, twice] = [1.3, 1.6].map(|curvature| {
            with_level_below(steep_pyramid(1, curvature), 0.0).thermal_row(300.0, 1e-4)
        });
        let [first, second] = [&once, &twice].map(|row| row.ln_rate.unwrap());
        assert!((first - second).abs() < 0.01, "{first} {second}");

        let warning = once.warning.unwrap();
        assert_eq!(once.status, "approximate", "{warning}");
        let missing = -ln_certified(once.harmonic_ratio_to_exact.unwrap());
        let error = once.ln_rate_error.unwrap();
        assert!(
            missing > valence::LARGEST_ERROR && error > missing,
            "{missing} {error}"
        );
        assert!(!warning.contains("second crossing"), "{warning}");

        let warning = twice.warning.unwrap();
        assert_eq!(twice.status, "approximate", "{warning}");
        assert!(warning.contains("have a second crossing"), "{warning}");
        let printed = ratio_of_an_error(twice.ln_rate_error.unwrap());
        assert!(warning.contains(&printed), "{printed}: {warning}");
    }

    /// The ratio of the row is 0.70 at a curvature of 1.24 and 0.62 at 1.26. At 1.3 the harmonic
    /// surfaces of a heavy atom in the bond that breaks cross again, and the error of the
    /// row has the distance to that crossing.
    #[test]
    fn a_second_crossing_near_the_path_is_in_the_warning() {
        for (curvature, second) in [(1.24, false), (1.26, false), (1.3, true)] {
            let mut molecule = pyramid([LIGHT, HEAVY, HEAVY], false);
            let along = molecule.crossed[1].gradient.clone();
            curve_down(&mut molecule.crossed[1], &along, curvature);
            let row = molecule.thermal_row(300.0, 1e-4);
            let warning = row.warning.unwrap();
            assert_eq!(row.status, "approximate", "{curvature}: {warning}");
            assert_eq!(warning.contains("second crossing"), second, "{warning}");
        }
    }

    /// Where one kind of crossing does not know its miss, each counts with its own error.
    #[test]
    fn a_rate_far_from_its_integral_is_approximate() {
        let molecule = pyramid([LIGHT, HEAVY, HEAVY], false);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let (below, above) = (0.99 * valence::LARGEST_ERROR, 1.01 * valence::LARGEST_ERROR);
        for (log_ratio, own, row, far) in [
            (Some(0.1), below, below, false),
            (Some(0.1), above, below, false),
            (Some(0.1), below, above, true),
            (None, below, below, false),
            (None, above, below, true),
        ] {
            let kinds = [(log_ratio, own), (Some(0.1), below)];
            let solved = channels
                .iter()
                .zip(kinds)
                .map(|(channel, (log_ratio, own))| {
                    Ok(Solved {
                        error: Some(own),
                        miss: Some(Miss {
                            log_ratio,
                            of_first_pass: false,
                        }),
                        ..solved_with_rate_one(channel, beta)
                    })
                });
            let solved = Ok(solved.collect::<Vec<_>>());
            assert_eq!(misses(&solved, Some(row)), far, "{log_ratio:?} {own} {row}");
        }
    }

    /// The pull of the bonds of a straight molecule turns its bend down at the crossing point. In OCS
    /// with heavy atoms the instanton was 1.55 times the integral, and 1.56 times the rate on the
    /// surfaces of the engine.
    #[test]
    fn a_reactant_that_bends_down_keeps_what_the_instanton_misses() {
        let check = |whole: Option<f64>, first: Option<f64>| QuadraticCheck {
            returned: None,
            falls_apart: false,
            integral: Integral::OfPath(whole),
            log_first_pass: first,
            log_leading: Some(0.44),
            reactant_bends_down: true,
        };
        for own in [check(Some(0.0), None), check(None, Some(0.0))] {
            assert_eq!(own.log_ratio_to_exact(), None);
            assert!((own.miss().log_error() - 0.51).abs() < 1e-12);
        }
        assert_eq!(check(None, None).miss().log_ratio, None);
    }

    #[test]
    fn a_return_of_straight_steps_only_is_none() {
        let share = |straight, curved| return_only_in_straight_steps(straight, || curved);
        assert_eq!(share(Some(0.4), Some(0.01)), Some(0.01));
        assert_eq!(share(Some(0.4), Some(0.3)), None);
        assert_eq!(share(Some(0.4), None), None);
        assert_eq!(share(Some(0.04), Some(0.01)), None);
        assert_eq!(share(None, Some(0.01)), None);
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
        for (moment, expected) in path.dtn.moments_path.iter().zip([6.4781, 6.5282, 9.5911]) {
            let moment = moment / AMU_TO_AU;
            assert!((moment - expected).abs() < 2e-3, "{moment} {expected}");
        }
        let off = path.dtn.log_det_g_rigid_path - path.dtn.log_det_g_rigid_hop;
        assert!((0.5 * off + 0.085).abs() < 1e-3, "{off}");
        // The mass of the path is that of the hop, so only the turns differ.
        let turning = |rotor: Rotor| rotor.log_partition(Rotation::Whole).unwrap()(beta);
        let whole = turning(Rotor::of_moments(path.dtn.moments_path, false).unwrap());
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
            let correlation = channel.correlation(1.0 / (KB_HARTREE * kelvin)).unwrap();
            let time = channel.harmonic_path(&correlation).unwrap().time;
            let integral = correlation.log_integral(time).unwrap();
            (integral - correlation.log_leading(time).unwrap()).exp()
        };
        let warm = factor(40.0);
        for kelvin in [20.0, 15.0, 10.0] {
            let cold = factor(kelvin);
            assert!((cold - warm).abs() < 0.02, "{kelvin}: {cold} and {warm}");
        }
    }

    /// The rates of a search a thousand times tighter. The tolerance alone left the path so far
    /// along a soft direction that the rate was off by twice its error, and fell as the
    /// temperature rose.
    #[test]
    fn a_cold_rate_of_an_engine_does_not_depend_on_where_its_search_ends() {
        let molecule = pyramid([LIGHT; 3], true);
        for (kelvin, ln_rate) in [(30.0, 18.803_490), (31.0, 18.803_820)] {
            let row = molecule.thermal_row(kelvin, 10.0 * INVERSE_CM);
            let gap = (row.ln_rate.unwrap() - ln_rate).abs();
            assert!(gap < 1e-3, "{kelvin}: {gap:e}");
        }
    }

    /// Both quadratic surfaces curve down here, too much for a path as long as the thermal
    /// time. Those of the engines do not, and the product falls apart.
    #[test]
    fn a_rate_of_an_engine_without_a_check_says_so() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let open = bent_product(|step| pulled(step, 0.3, -0.12), 0.0, 0.0);
        molecule.engines.as_mut().unwrap().states[1] = RefCell::new(RgpotGate::new(open));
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
        let hessian = [-1e-4, 0.0, 0.0, 1e-4];
        let surfaces = [[1e-3, 0.0], [-1e-3, 0.0]];
        let surfaces = surfaces
            .each_ref()
            .map(|slope| (0.0, &slope[..], &hessian[..]));
        let correlation = Correlation::new(surfaces, 2.1 * PI / 1e-2).unwrap();
        assert!(correlation.path(0.5).is_err());
    }

    #[test]
    fn an_inverted_molecule_has_no_rate_at_a_fixed_energy() {
        for engines in [false, true] {
            let row = inverted_pyramid(engines).energy_row(8.0, None, 1e-4);
            assert_eq!(row.status, "refused");
            assert!(row.rate_per_s.is_none() && row.ln_error.is_none());
            let reason = row.refusal.unwrap().reason;
            assert!(reason.contains("inverted regime"), "{reason}");
        }
    }

    /// An inverted path can have more time on a surface than any start has.
    #[test]
    fn a_long_inverted_time_moves_with_the_harmonic_path() {
        let start = |share: f64| Start {
            share,
            hop: vec![0.0],
            turning: [vec![0.0], vec![0.0]],
            path: None,
        };
        let moved = |last: f64, old: f64, new: f64| {
            let found = start(last).moved(&start(old), &start(new));
            found.share
        };
        assert_eq!(moved(3.0, 2.5, 2.5), 3.0);
        assert_eq!(moved(-2.0, -1.5, -1.25), -1.75);
        assert_eq!(moved(1.5, 1.5, 3.0), INVERTED_SHARE);
    }

    /// The product rises only a little more steeply than the reactant, so a path needs a long
    /// negative time. A stiff vibration of the product in the seam makes the trace diverge
    /// before. It turns the other two hydrogens against each other, so nothing pulls along it.
    fn without_instanton() -> [State; 2] {
        let mut molecule = pyramid_with([LIGHT; 3], |step| pulled(step, 0.3, 0.15), false);
        let along = opposite_stretch(&molecule.crossing);
        bend(&mut molecule.crossed[1], &along, 2.0);
        molecule.crossed
    }

    /// One of the two bonds that stay gets longer and the other one shorter.
    fn opposite_stretch(crossing: &[f64]) -> [f64; 12] {
        let mut along = [0.0; 12];
        for (atom, sign) in [(2, 1.0), (3, -1.0)] {
            let bond = [0, 1, 2].map(|k| crossing[3 * atom + k] - crossing[k]);
            for k in 0..3 {
                along[3 * atom + k] = sign * bond[k] / blue_norm2(&bond);
            }
        }
        along
    }

    /// Adds `constant` to the curvature of a state along a direction.
    fn bend(state: &mut State, along: &[f64; 12], constant: f64) {
        for (row, a) in state.hessian.chunks_mut(12).zip(along) {
            for (value, b) in row.iter_mut().zip(along) {
                *value += constant * a * b;
            }
        }
    }

    #[test]
    fn a_molecule_without_an_instanton_has_a_refusal_with_the_cause() {
        let mut molecule = pyramid([LIGHT; 3], false);
        molecule.crossed = without_instanton();
        let refusal = molecule.thermal_row(300.0, 1e-4).refusal.unwrap();
        assert_eq!(refusal.kind, "no-rate");
        assert!(
            refusal.reason.contains("have no instanton"),
            "{}",
            refusal.reason
        );
        // The paths of the lowest level end there too.
        let warning = molecule.energy_row(5.0, None, 1e-4).warning.unwrap();
        assert!(warning.contains("have no instanton"), "{warning}");
    }

    /// Slopes of opposite sign, where both states bend down across them.
    #[test]
    fn a_molecule_without_an_instanton_is_refused_at_an_energy_too() {
        let mut molecule = pyramid([LIGHT; 3], false);
        let along = opposite_stretch(&molecule.crossing);
        for state in &mut molecule.crossed {
            bend(state, &along, -2.0);
        }
        let row = molecule.energy_row(5.0, None, 1e-4);
        for refusal in [molecule.thermal_row(300.0, 1e-4).refusal, row.refusal] {
            let refusal = refusal.expect("a refusal");
            assert_eq!(refusal.kind, "no-rate", "{}", refusal.reason);
            assert!(
                refusal.reason.contains("have no instanton"),
                "{}",
                refusal.reason
            );
        }
    }

    /// The search for an energy goes through many temperatures, and only some of them can be without
    /// an instanton.
    #[test]
    fn a_temperature_without_an_instanton_refuses_the_energy_with_that_reason() {
        let mut molecule = pyramid([LIGHT; 3], false);
        molecule.crossed = without_instanton();
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let refused = channel.path(beta, 1e-4, &channel.options(beta));
        let refused = refused.err().unwrap().to_string();
        let other = channel.refusal_at_energy(SiError::runtime("another reason"));
        assert_eq!(other.refusal().kind, "numerical-refusal");
        let again = channel.path(beta, 1e-4, &channel.options(beta));
        assert_eq!(again.err().unwrap().to_string(), refused);
        let found = channel.refusal_at_energy(SiError::runtime(format!("at 300 K: {refused}")));
        let found = found.refusal();
        assert_eq!((found.kind.as_str(), found.reason), ("no-rate", refused));
    }

    /// The engines have a path, and the quadratic surfaces that it is compared with have none.
    #[test]
    fn a_rate_that_was_not_compared_has_a_warning() {
        let mut molecule = pyramid([LIGHT; 3], true);
        molecule.crossed = without_instanton();
        let row = molecule.thermal_row(300.0, 1e-4);
        assert_eq!(row.status, "ok", "{:?}", row.refusal);
        assert_eq!(row.harmonic_ratio_to_exact, None);
        let warning = row.warning.unwrap();
        assert!(warning.contains("is not checked"), "{warning}");
        assert!(warning.contains("have no instanton"), "{warning}");
    }

    /// Both slopes have one sign, and the path has a negative time on the product. The springs
    /// have a second crossing, whose path is refused, and a search from the reactant minimum ends
    /// there at 4000 K and above.
    #[test]
    fn an_inverted_molecule_has_a_rate() {
        let mut last = f64::INFINITY;
        for (temperature, largest) in [
            (1_000.0, 0.7),
            (2_000.0, 0.35),
            (4_000.0, 0.15),
            (12_000.0, 0.05),
        ] {
            let [a, b] = [false, true].map(|engines| {
                let row = inverted_pyramid(engines).thermal_row(temperature, 1e-4);
                assert_ne!(row.status, "refused", "{:?}", row.refusal);
                assert!(row.product_time_fraction.unwrap() < 0.0);
                let warning = row.warning.unwrap_or_default();
                assert!(!warning.contains("singularity"), "{warning}");
                // The path of the quadratic surfaces is known, and that of the engines is close.
                let steps = row.newton_steps.unwrap();
                assert!(
                    steps <= if engines { 25 } else { 9 },
                    "{temperature}: {steps}"
                );
                // The line of the engines confirms the path, so its wells are not unchecked.
                let on_line = row.channels.unwrap()[0].instanton_over_exact_on_line;
                assert_eq!(on_line.is_some(), engines, "{warning}");
                assert!(on_line.map_or(true, |ratio| (ratio - 1.0).abs() < 0.12));
                let unchecked = warning.contains("was not checked with the engine");
                assert!(!unchecked, "{warning}");
                assert!(!engines || row.status == "approximate", "{}", row.status);
                row.ln_rate.unwrap()
            });
            let gap = (a - b).abs();
            assert!(gap < largest && gap < last, "{temperature}: {gap:e}");
            last = gap;
        }
        // Engines with the energy of the files have their rate.
        let engines = turning_engines(inverted_pyramid(true));
        let [a, b] = [&inverted_pyramid(false), &engines].map(|molecule| {
            let row = molecule.thermal_row(1_000.0, 1e-4);
            assert_ne!(row.status, "refused", "{:?}", row.refusal);
            row.ln_rate.unwrap()
        });
        assert!((a - b).abs() < 1e-3, "{a} and {b}");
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
        // The engine's molecule can go through the plane of the three light atoms at this energy.
        assert_eq!(
            quadratic.reactant_states_per_kcal_mol,
            engine.reactant_states_per_kcal_mol
        );
        assert_eq!((engine.status, engine.ln_error), ("approximate", None));
        assert!(engine.warning.unwrap().contains("another well"));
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

    #[test]
    fn an_energy_close_to_the_lowest_level_needs_the_paths_of_that_level_only() {
        let molecule = pyramid([LIGHT; 3], false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let (reactant, _) = channels[0].lowest_levels(&mut Cost::default());
        let level = (reactant.unwrap() - zero_point) / KCAL_MOL;
        for (above, rotates) in [(0.02, false), (0.3, false), (0.01, true)] {
            let molecule = pyramid([LIGHT; 3], false).rotating(rotates);
            let rows = molecule.energy_rows([(level + above, None); 2], 1e-4);
            assert!(rows[0].thermal_paths > 0 && rows[0].without_lowest_levels.is_some());
            let row = &rows[1];
            let refusal = row.refusal.clone().unwrap();
            assert_eq!(refusal.kind, "no-rate");
            let place = format!("too low for a path: it is {above:.3} kcal/mol above");
            assert!(refusal.reason.contains(&place), "{}", refusal.reason);
            assert_eq!(row.thermal_paths, 0);
        }
        let molecule = pyramid([LIGHT; 3], true);
        let engine = molecule.energy_rows([(0.1, None); 2], 1e-4).remove(1);
        let reason = engine.refusal.unwrap().reason;
        assert!(reason.contains("0.100 kcal/mol above"), "{reason}");
        assert_eq!((engine.thermal_paths, engine.gradients), (0, 0));
    }

    /// The search starts where the reactant has this energy, which is far colder than the path of
    /// two lines.
    #[test]
    fn a_turning_molecule_has_a_rate_close_to_its_lowest_level() {
        let molecule = pyramid([LIGHT; 3], false).rotating(true);
        // The first row has the paths of the lowest level.
        let row = molecule
            .energy_rows([(1.63, None), (1.7, None)], 1e-4)
            .remove(1);
        assert_ne!(row.status, "refused", "{:?}", row.refusal);
        assert!(row.stationary_temperature_k.unwrap() < 60.0);
        assert!(row.thermal_paths <= 30, "{}", row.thermal_paths);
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
        let mut instantons = 0;
        for (level, exact) in (1..).zip(exact) {
            let row = molecule.energy_row(level as f64 * omega / KCAL_MOL, None, 1e-3 * omega);
            assert_eq!(row.status, "ok", "{row:?}");
            let exact = exact * 1e-6 * omega / AU_TIME_S;
            let distance = (exact / row.rate_per_s.unwrap()).ln();
            let error = row.ln_error.unwrap();
            assert!(distance.abs() < error, "{level}: {distance} {error}");
            assert!(level == 1 || error < 0.08, "{level}: {error}");
            // One vibration has fewer levels than a smooth density needs, until the average is
            // wider than its quantum.
            let scatter = row.level_scatter.unwrap();
            assert_eq!(scatter > 0.1, level < 5, "{level}: {scatter}");
            let warning = row.warning.unwrap_or_default();
            // The overlap along the bond is that of the level itself. It is more certain than the
            // instanton for the lowest levels and next to the crossing.
            let overlap = row.bond_overlap.is_some();
            assert_eq!(
                warning.contains("separate levels at this"),
                level < 5 && !overlap,
                "{warning}"
            );
            // The moment of inertia is that of the whole path. With that of the hop, where the
            // bond is longest, 0.006 to 0.033 are left.
            // Far enough from the lowest level and the crossing, the integral over the time is
            // most of the distance.
            if (2..5).contains(&level) && !overlap {
                let left = distance - row.time_integral_factor.unwrap().ln();
                assert!(left.abs() < 4e-3, "{level}: {left}");
                instantons += 1;
            }
        }
        assert!(instantons > 0);
    }

    /// Above the crossing the bond passes it on the way out and on the way back. The exact rates
    /// are those of `a_level_has_its_exact_rate` in `bond`.
    #[test]
    fn a_bond_above_its_crossing_has_the_interference() {
        let omega = 2000.0 * INVERSE_CM;
        let molecule = two_atoms(omega, 2.2, 1.2, 0.0);
        let row = |quanta: f64| molecule.energy_row(quanta * omega / KCAL_MOL, None, 1e-3 * omega);
        let mut misses = Vec::new();
        for (level, exact) in (2..).zip([1.105_4, 1.314_9, 1.065_1, 0.143_9, -0.077_2]) {
            let row = row(f64::from(level));
            let miss = |found: f64| (found - exact - 1e-6_f64.ln()).abs();
            let error = row.ln_error.unwrap();
            assert!(
                miss(row.ln_cumulative_probability.unwrap()) < error,
                "{row:?}"
            );
            assert!(error < 0.2, "{error}");
            let overlap = row.bond_overlap.unwrap();
            assert!(overlap.interpolated_between_levels.is_none());
            misses.push(miss(overlap.ln_instanton_probability.unwrap()));
            assert_eq!((row.time_integral_factor, row.next_order), (None, None));
            assert_eq!(row.status, "ok", "{:?}", row.warning);
        }
        assert!(misses.into_iter().fold(0.0, f64::max) > 0.3);

        // Below the crossing the instanton of engines is 0.013 too low here, so the row takes the
        // overlap. The exact value is from an independent program.
        let mut molecule = two_atoms(omega, 3.4, 1.8, 0.0);
        let state = |molecule: &Molecule, state: usize| {
            let rest = [molecule.minimum[5], molecule.crossing[5]][state];
            let State {
                energy,
                gradient,
                hessian,
            } = &molecule.crossed[state];
            let (energy, slope, curvature) =
                [(0.0, 0.0, hessian[35]), (*energy, gradient[5], 0.0)][state];
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let apart = [0, 1, 2].map(|k| x[3 + k] - x[k]);
                let length = blue_norm2(&apart);
                let step = length - rest;
                let pull = apart.map(|part| (curvature * step + slope) * part / length);
                let gradient = [pull.map(|part| -part), pull].concat();
                Ok((energy + (0.5 * curvature * step + slope) * step, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        molecule.engines = Some(Engines::new(
            [state(&molecule, 0), state(&molecule, 1)],
            0.0,
            0,
        ));
        let below = molecule.energy_row(3.0 * omega / KCAL_MOL, None, 1e-3 * omega);
        let miss = (below.ln_cumulative_probability.unwrap() + 20.112_37).abs();
        assert!(miss < 2e-3 && miss < below.ln_error.unwrap(), "{below:?}");

        // A product that rises again far away brings the bond back, and one that falls does not.
        for (curvature, returns) in [(0.0, false), (0.05, true)] {
            let molecule = two_atoms(omega, 2.2, 1.2, curvature);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let found = channel.overlap(3.5 * omega, 0.0, &mut Cost::default());
            assert_eq!(found.unwrap().unwrap().held, returns);
        }

        let between = row(3.4);
        let levels = between.bond_overlap.as_ref().unwrap();
        let [low, high] = levels.interpolated_between_levels.as_ref().unwrap();
        assert_eq!(
            (
                low.vibrational_quantum_number,
                high.vibrational_quantum_number
            ),
            (3, 4)
        );
        assert!((low.energy_kcal_mol - 3.0 * omega / KCAL_MOL).abs() < 1e-3);
        let warning = between.warning.unwrap();
        assert!(warning.contains("between the levels 3 and 4"), "{warning}");
    }

    /// The harmonic product at the crossing holds the bond and the real one does not. The overlap has
    /// the real one, so nothing comes back.
    #[test]
    fn a_bond_whose_product_rises_only_next_to_the_crossing_does_not_come_back() {
        let omega = 2000.0 * INVERSE_CM;
        let mut open = two_atoms(omega, 2.2, 1.2, 0.05);
        let [rest, crossing] = [open.minimum[5], open.crossing[5]];
        let [stiffness, rise] = [0, 1].map(|state| open.crossed[state].hessian[35]);
        let (slope, energy) = (open.crossed[1].gradient[5], open.crossed[1].energy);
        let engine = |curve: Box<dyn Fn(f64) -> [f64; 2] + Send>| {
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let apart = [0, 1, 2].map(|k| x[3 + k] - x[k]);
                let length = blue_norm2(&apart);
                let [value, force] = curve(length);
                let pull = apart.map(|part| force * part / length);
                Ok((value, [pull.map(|part| -part), pull].concat()))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let bound = engine(Box::new(move |length| {
            let step = length - rest;
            [0.5 * stiffness * step * step, stiffness * step]
        }));
        let reach = 0.1;
        let falling = engine(Box::new(move |length| {
            let step = length - crossing;
            let bump = rise * reach * reach * (-0.5 * (step / reach).powi(2)).exp();
            [
                energy + slope * step + rise * reach * reach - bump,
                slope + bump * step / reach.powi(2),
            ]
        }));
        open.engines = Some(Engines::new([bound, falling], 0.0, 0));
        let row = open.energy_row(4.0 * omega / KCAL_MOL, None, 1e-3 * omega);
        assert!(row.bond_overlap.is_some());
        assert!(row.ln_error.is_some(), "{row:?}");
        assert_eq!(row.status, "ok", "{:?}", row.warning);
    }

    /// The program that adds the calls of a row sees those for the curves along the bond.
    #[test]
    fn the_curves_along_a_bond_are_in_the_calls_of_the_row() {
        let omega = 2000.0 * INVERSE_CM;
        let mut molecule = two_atoms(omega, 2.2, 1.2, 0.0);
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let rest = molecule.minimum[5];
        let (stiffness, product) = (molecule.crossed[0].hessian[35], &molecule.crossed[1]);
        let engine = |curvature: f64, slope: f64, energy: f64, from: f64| {
            let count = std::sync::Arc::clone(&asked);
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let apart = [0, 1, 2].map(|k| x[3 + k] - x[k]);
                let length = blue_norm2(&apart);
                let step = length - from;
                let force = curvature * step + slope;
                let pull = apart.map(|part| force * part / length);
                let gradient = [pull.map(|part| -part), pull].concat();
                Ok((energy + (0.5 * curvature * step + slope) * step, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let crossing = molecule.crossing[5];
        let states = [
            engine(stiffness, 0.0, 0.0, rest),
            engine(0.0, product.gradient[5], product.energy, crossing),
        ];
        molecule.engines = Some(Engines::new(states, 0.0, 0));
        let calls = || asked.swap(0, std::sync::atomic::Ordering::Relaxed);
        let energy = 3.0 * omega / KCAL_MOL;
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let mut cost = Cost::default();
        let at = energy * KCAL_MOL + 0.5 * omega;
        assert!(channel.overlap(at, 0.0, &mut cost).unwrap().is_some());
        let curves = calls();
        assert!(curves > 100, "{curves}");
        assert_eq!(cost.gradients as u64, curves);

        let row = molecule.energy_row(energy, None, 1e-3 * omega);
        assert_eq!(row.engine_calls, Some(calls()));
        let exact = 1.314_9 + 1e-6_f64.ln();
        let miss = (row.ln_cumulative_probability.unwrap() - exact).abs();
        assert!(miss < row.ln_error.unwrap(), "{miss}");

        let unmeasured = Err(SiError::runtime("the engine gave no forces"));
        molecule.engines.as_mut().unwrap().noise = unmeasured;
        let blind = molecule.energy_row(energy, None, 1e-3 * omega);
        assert_eq!((blind.status, blind.ln_error), ("approximate", None));
        assert!(blind.bond_overlap.is_some());
        assert_eq!(
            blind.ln_cumulative_probability,
            row.ln_cumulative_probability
        );
    }

    /// The product has a slope against that of the reactant and curves down in another direction,
    /// so that the path leaves the crossing point and ends up with a negative time. The exact
    /// rates are from an independent program. They are the inverse Laplace transform of the
    /// correlation function in both energies, over the density of states.
    #[test]
    fn slopes_of_opposite_sign_with_an_inverted_path_have_rates_at_fixed_energies() {
        let mut molecule = pyramid([4.0; 3], false);
        let mut along = [0.0; 12];
        for (atom, sign) in [(1, 1.0), (2, -1.0), (3, -1.0)] {
            let bond = [0, 1, 2].map(|k| molecule.crossing[3 * atom + k] - molecule.crossing[k]);
            for k in 0..3 {
                along[3 * atom + k] = sign * bond[k] / blue_norm2(&bond);
            }
        }
        let [reactant, product] = &mut molecule.crossed;
        product.gradient = reactant.gradient.iter().map(|slope| -0.1 * slope).collect();
        product.hessian.clone_from(&reactant.hessian);
        bend(product, &along, -3.0);
        for (energy, exact) in [(10.0, 1.8521e10), (20.0, 1.8932e10)] {
            let row = molecule.energy_row(energy, None, 1e-4);
            assert_ne!(row.status, "refused", "{:?}", row.refusal);
            assert!(row.product_time_fraction.unwrap() < -0.02);
            // The exact rate does not have the turning of the molecule on the way, which makes the
            // path longer.
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let beta = 1.0 / (KB_HARTREE * row.stationary_temperature_k.unwrap());
            let path = instanton(channel, beta, 1.0).unwrap();
            let turned = channel.log_internal_flux(&path, beta);
            let turning = flat_path(channel, beta, 4).log_rate_times_zr - turned;
            assert!((0.0..0.03).contains(&turning), "{energy}: {turning}");
            let distance = (exact / row.rate_per_s.unwrap()).ln() - turning;
            // The product vibrates back to the crossing. The exact rate has the first pass only, so
            // the row states no error.
            assert!(row.correlation_return.unwrap() > DOUBTFUL_RETURN);
            assert_eq!((row.status, row.ln_error), ("approximate", None));
            assert!(distance > 0.3, "{turning} {row:?}");
            let left = distance - row.time_integral_factor.unwrap().ln();
            assert!(left.abs() < 0.005, "{energy}: {left}");
        }
    }

    /// `ratios_to_exact` compares the rate of the row, so it has the density of this rate. The exact
    /// `N(E)` belongs to the levels of the reactant in the same window and with the same weight, which
    /// are added here one by one.
    #[test]
    fn the_ratio_to_the_exact_rate_has_the_density_of_the_row() {
        let coupling = 1e-4;
        let molecule = pyramid_with([LIGHT; 3], |step| pulled(step, -0.3, -0.12), false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        for energy_kcal in [8.0, 12.0] {
            let energy = energy_kcal * KCAL_MOL;
            let row = molecule.energy_row(energy_kcal, None, coupling);
            let own = row.reactant_states_per_kcal_mol.unwrap() / KCAL_MOL;
            let ratios = row.energy_average.unwrap().ratios_to_exact;
            assert_eq!(ratios.len(), WIDTHS.len());
            let surface_energy = energy + zero_point;
            let start = channel.start_beta(surface_energy).unwrap();
            let cost = &mut Cost::default();
            let flux = flux(channel, surface_energy, start, coupling, cost).unwrap();
            let beta = flux.at.beta;
            let over_instanton = channel.log_exact_over_instanton(&flux, surface_energy, coupling);
            let over_instanton = over_instanton.unwrap();
            for ((ratio, over_instanton), width) in ratios.iter().zip(over_instanton).zip(WIDTHS) {
                let longest = beta / width;
                let mut levels = vec![0.0];
                for omega in &molecule.frequencies {
                    let ladder = |level: f64| (0..).map(move |n| level + n as f64 * omega);
                    let top = energy + 9.0 / longest;
                    levels = (levels.into_iter())
                        .flat_map(|level| ladder(level).take_while(|level| *level < top))
                        .collect();
                }
                let in_window = |level: &f64| {
                    let above = level - energy;
                    let square = (longest * above).powi(2);
                    let window = (1.5 - 0.5 * square) * (-0.5 * square).exp();
                    window * (-beta * above).exp() * longest / (2.0 * PI).sqrt()
                };
                let density: f64 = levels.iter().map(in_window).sum();
                let expected = (density / own).ln() - over_instanton.own().unwrap();
                let distance = ratio.unwrap().ln() - expected;
                assert!(distance.abs() < 1e-3, "{energy_kcal} {width}: {distance}");
            }
        }
    }

    /// With several vibrations the density of a row comes from steepest descent, as its `N(E)`. One
    /// vibration has the exact density of its levels.
    #[test]
    fn the_density_of_a_row_is_of_the_kind_of_its_probability() {
        // This product falls apart. A molecule that comes back has no error.
        let molecule = pyramid_with([LIGHT; 3], |step| pulled(step, -0.3, -0.12), false);
        assert!(molecule.modes() > 1);
        let energy = 12.0;
        let row = molecule.energy_row(energy, None, 1e-4);
        let density = thermal_density(molecule.modes(), energy * KCAL_MOL, &|beta| {
            log_vibrational_partition(&molecule.frequencies, beta)
        })
        .unwrap();
        let found = (row.reactant_states_per_kcal_mol.unwrap() / KCAL_MOL).ln();
        assert!((found - density.log).abs() < 1e-9, "{found} {density:?}");
        assert_eq!(row.reactant_next_order, Some(density.next_order));
        assert!(row.ln_error.unwrap() > density.remainder);

        let omega = 2000.0 * INVERSE_CM;
        let row = two_atoms(omega, 3.5, 2.0, -0.3).energy_row(2.0 * omega / KCAL_MOL, None, 1e-4);
        let quanta = row.reactant_states_per_kcal_mol.unwrap() * omega / KCAL_MOL;
        assert!((quanta - 1.0).abs() < 1e-9, "{quanta}");
        assert_eq!(row.reactant_next_order, None);
    }

    /// A Morse bond with engines has the distance of its real levels, which falls with the energy.
    /// Its product only pushes, but curves up at the crossing point like a well.
    #[test]
    fn a_bond_with_engines_has_the_density_of_its_real_levels() {
        let (deep, wide, rest, bond) = (0.17_f64, 1.2_f64, 1.83_f64, 2.2_f64);
        let masses = [15.994_914_62, 1.007_825_03];
        let reduced = masses[0] * masses[1] / (masses[0] + masses[1]) * AMU_TO_AU;
        let omega = wide * (2.0 * deep / reduced).sqrt();
        // Energy, slope and curvature of the two states at a length.
        let at = move |r: f64, product: bool| {
            let morse = |r: f64| {
                let part = (-wide * (r - rest)).exp();
                let slope = 2.0 * deep * wide * part * (1.0 - part);
                let curvature = 2.0 * deep * wide * wide * part * (2.0 * part - 1.0);
                [deep * (1.0 - part).powi(2), slope, curvature]
            };
            if product {
                let falls = 0.3 / r;
                [
                    morse(bond)[0] + falls - 0.3 / bond,
                    -falls / r,
                    2.0 * falls / (r * r),
                ]
            } else {
                morse(r)
            }
        };
        let molecule = bond_with_engines(masses, [rest, bond], at);
        for energy in [5.0, 19.49] {
            let row = molecule.energy_row(energy, None, 1e-4);
            let bottom = energy * KCAL_MOL + 0.5 * omega;
            let spacing = omega * (1.0 - bottom / deep).sqrt() / KCAL_MOL;
            let found = row.reactant_states_per_kcal_mol.unwrap();
            // Between two levels the density goes on a straight line in the logarithm.
            assert!((found * spacing - 1.0).abs() < 2e-3, "{energy}: {row:?}");
            assert!(row.ln_error.is_some() && row.reactant_next_order.is_none());
            assert_eq!(row.correlation_return, None);
            assert!(!warns_of_a_return(&row.warning.unwrap_or_default()));
        }
        let row = molecule.thermal_row(200.0, 1e-4);
        assert_eq!(row.status, "ok");
        assert!(row.ln_rate_error.is_some() && row.correlation_return.is_none());
        assert_eq!(row.warning, None);
        let warning = row.level_mean.unwrap().instanton_warning.unwrap();
        assert!(warning.contains("takes it apart"), "{warning}");
        assert!(!warns_of_a_return(&warning), "{warning}");
        // Above the energy where the bond breaks there are no levels to count.
        let broken = molecule.real_bond(Rotation::Without, 1.01 * deep, &mut Cost::default());
        assert_eq!(broken, Some(None));
    }

    /// A bond of oxygen with engines. `at` has the energy, the slope and the curvature of the
    /// reactant or the product at a length, and the two lengths are those of the minimum and of the
    /// crossing point.
    fn bond_with_engines(
        masses: [f64; 2],
        [rest, bond]: [f64; 2],
        at: impl Fn(f64, bool) -> [f64; 3] + Copy + Send + 'static,
    ) -> Molecule {
        let along = |bond: f64| vec![0.0, 0.0, 0.0, 0.0, 0.0, bond];
        let state = |r: f64, product: bool| {
            let [energy, slope, curvature] = at(r, product);
            let mut hessian = vec![0.0; 36];
            for (axis, value) in [slope / r, slope / r, curvature].into_iter().enumerate() {
                for (i, j, sign) in [(0, 0, 1.0), (3, 3, 1.0), (0, 3, -1.0), (3, 0, -1.0)] {
                    hessian[(i + axis) * 6 + j + axis] = sign * value;
                }
            }
            State {
                energy,
                gradient: vec![0.0, 0.0, -slope, 0.0, 0.0, slope],
                hessian,
            }
        };
        let engine = |product: bool| {
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let way = [0, 1, 2].map(|k| x[3 + k] - x[k]);
                let length = blue_norm2(&way);
                let [energy, slope, _] = at(length, product);
                let pull = way.map(|part| slope * part / length);
                Ok((energy, [pull.map(|part| -part), pull].concat()))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let elements = || vec!["O".to_string(), "H".to_string()];
        let minimum = (elements(), along(rest), state(rest, false));
        let crossed = [false, true].map(|product| state(bond, product));
        let engines = Engines::new([engine(false), engine(true)], 0.0, 0);
        let crossing = (elements(), along(bond), crossed);
        Molecule::new(&masses, minimum, crossing, Some(engines)).unwrap()
    }

    const OXYGEN_DEUTERIUM: [f64; 2] = [15.994_914_62, 2.014_101_78];
    /// No hill.
    const FLAT: [f64; 3] = [0.0, 1.0, 1.0];

    /// A Morse bond with a product that falls behind the crossing point. The numbers are the depth
    /// and the range of the bond, its length at the crossing point, the energy that the product
    /// loses from there on and how fast it does. Each hill of the product has a height, a place and
    /// a width.
    fn bond_with_hills(
        masses: [f64; 2],
        [deep, wide, bond, height, decay]: [f64; 5],
        hills: [[f64; 3]; 2],
    ) -> Molecule {
        let rest = 1.83;
        let morse = move |r: f64| {
            let part = (-wide * (r - rest)).exp();
            let slope = 2.0 * deep * wide * part * (1.0 - part);
            let curvature = 2.0 * deep * wide * wide * part * (2.0 * part - 1.0);
            [deep * (1.0 - part).powi(2), slope, curvature]
        };
        let falling = move |r: f64| {
            let falls = height * (-decay * (r - bond)).exp();
            let start = [falls, -decay * falls, decay * decay * falls];
            hills.iter().fold(start, |sum, [height, middle, width]| {
                let u = (r - middle) / width;
                let hill = height * (-u * u).exp();
                let curvature = (4.0 * u * u - 2.0) / (width * width) * hill;
                let own = [hill, -2.0 * u / width * hill, curvature];
                std::array::from_fn(|k| sum[k] + own[k])
            })
        };
        let raised = morse(bond)[0] - falling(bond)[0];
        let at = move |r: f64, product: bool| match product {
            false => morse(r),
            true => {
                let [value, slope, curvature] = falling(r);
                [value + raised, slope, curvature]
            }
        };
        bond_with_engines(masses, [rest, bond], at)
    }

    /// The same for oxygen and deuterium with one hill, whose height is the last number.
    fn falling_bond([deep, wide, bond, height, decay, bump]: [f64; 6]) -> Molecule {
        bond_with_hills(
            OXYGEN_DEUTERIUM,
            [deep, wide, bond, height, decay],
            [[bump, 2.770_921, 0.324_842_182], FLAT],
        )
    }

    /// From the crossing point the search ends at a molecule that rests in the product at 50 K, and
    /// this path has nothing to do with the rate.
    fn bond_that_rests_in_the_product() -> Molecule {
        falling_bond([
            0.120_959_04,
            0.788_098_51,
            2.279_666_7,
            0.030_686_564,
            1.492_694_9,
            0.011_710_963,
        ])
    }

    /// Two atoms with a Morse curve and a product that falls by an exponential, each with a bump of
    /// this height, place and width. The numbers of the shape are those of [`falling_bond`].
    fn bond_with_bumps(
        hydrogen: f64,
        [deep, wide, bond, height, decay]: [f64; 5],
        bumps: [[f64; 3]; 2],
    ) -> Molecule {
        let morse = move |r: f64| {
            let part = (-wide * (r - 1.83)).exp();
            let slope = 2.0 * deep * wide * part * (1.0 - part);
            let curvature = 2.0 * deep * wide * wide * part * (2.0 * part - 1.0);
            [deep * (1.0 - part).powi(2), slope, curvature]
        };
        let bump = move |r: f64, state: usize| {
            let [height, middle, width] = bumps[state];
            let u = (r - middle) / width;
            let value = height * (-u * u).exp();
            let curvature = (4.0 * u * u - 2.0) / (width * width) * value;
            [value, -2.0 * u / width * value, curvature]
        };
        let at = move |r: f64, product: bool| {
            let falls = height * (-decay * (r - bond)).exp();
            let own = if product {
                let top = morse(bond)[0] - height;
                [top + falls, -decay * falls, decay * decay * falls]
            } else {
                morse(r)
            };
            let [value, slope, curvature] = bump(r, usize::from(product));
            [
                own[0] + value - bump(bond, usize::from(product))[0],
                own[1] + slope,
                own[2] + curvature,
            ]
        };
        let mut rest = 1.83;
        for _ in 0..50 {
            let [_, slope, curvature] = at(rest, false);
            rest -= slope / curvature;
        }
        let bottom = at(rest, false)[0];
        let from_the_minimum = move |r: f64, product: bool| {
            let [energy, slope, curvature] = at(r, product);
            [energy - bottom, slope, curvature]
        };
        bond_with_engines([15.994_914_62, hydrogen], [rest, bond], from_the_minimum)
    }

    /// `ln k` of the levels of four bonds, from finite differences and the Green's function of the
    /// product. Functions of the oscillator and of Airy gave 22.97 with an error of 0.02 for the
    /// second row and none for the first one.
    #[test]
    fn the_levels_of_a_bond_with_a_bump_have_their_exact_rates() {
        let wide_product = (
            1.007_825_03,
            [
                0.218_461_28,
                0.786_420_65,
                2.395_977_4,
                0.288_964_34,
                0.457_378_8,
            ],
            [
                [-0.007_652_537_2, 2.513_778_7, 0.190_249_14],
                [0.069_131_168, 2.896_497_9, 0.341_900_05],
            ],
        );
        // Its product is so soft that the states cross at the inner wall too.
        let soft_product = (
            1.007_825_03,
            [
                0.237_758_57,
                0.855_724_2,
                2.416_783,
                0.029_937_639,
                0.892_591_78,
            ],
            [
                [0.003_296_378_8, 2.017_835, 0.052_720_507],
                [0.0, 2.416_783, 1.0],
            ],
        );
        let late_bump = (
            2.014_101_78,
            [
                0.120_959_04,
                0.788_098_51,
                2.279_666_7,
                0.030_686_564,
                1.492_694_9,
            ],
            [
                [0.0, 2.279_666_7, 1.0],
                [0.011_710_963, 2.770_921, 0.324_842_18],
            ],
        );
        let steep_product = (
            2.014_101_78,
            [
                0.168_737_26,
                1.426_021_7,
                2.412_222_6,
                0.037_953_406,
                2.358_035_9,
            ],
            [
                [0.004_151_285_6, 1.899_723_7, 0.184_459_89],
                [0.027_476_135, 3.194_834, 0.274_183_68],
            ],
        );
        let rows = [
            (wide_product, 12, 15.094_908, 19.921),
            (wide_product, 12, 21.467_295, 22.103),
            (soft_product, 0, 0.229_228, -21.580),
            (soft_product, 0, 40.598_468, 21.720),
            (soft_product, 0, 61.722_689, 13.421),
            (late_bump, 0, 15.828_216, 18.050),
            (late_bump, 12, 4.303_943, 18.538),
            (steep_product, 0, 7.812_117, -7.363),
            (steep_product, 12, 4.198_134, -21.566),
        ];
        for ((hydrogen, shape, bumps), momentum, energy, exact) in rows {
            let molecule = bond_with_bumps(hydrogen, shape, bumps);
            let row = molecule.energy_row(energy, Some(momentum), 10.0 * INVERSE_CM);
            assert_eq!(row.status, "ok", "{row:?}");
            let miss = (row.rate_per_s.unwrap().ln() - exact).abs();
            let error = row.ln_error.unwrap();
            assert!(miss < error + 1e-3 && error < 0.03, "{exact}: {row:?}");
        }
    }

    /// The exact number is the mean over the levels of the bond and its rotation, from two
    /// independent programs.
    #[test]
    fn a_path_that_rests_in_the_product_is_not_the_one_of_the_rate() {
        let molecule = bond_that_rests_in_the_product();
        let row = molecule.thermal_row(50.0, 10.0 * INVERSE_CM);
        assert_right(&row, 14.869);
        let beside = row.level_mean.unwrap();
        let instanton = beside.ln_instanton_rate.unwrap();
        assert!((instanton - 14.869).abs() < 0.5, "{instanton}");
        assert!(
            (row.action.unwrap() - 12.02).abs() < 0.01,
            "{:?}",
            row.action
        );
        let warning = beside.instanton_warning.unwrap_or_default();
        assert!(!warning.contains("two paths"), "{warning}");
        assert!(row.engine_calls < Some(2_800), "{:?}", row.engine_calls);
    }

    /// The row is `ok` and has this `ln k` within a narrow error.
    fn assert_right(row: &GoldenRecord, exact: f64) {
        let [log, error] = [row.ln_rate, row.ln_rate_error].map(Option::unwrap);
        assert_eq!(row.status, "ok", "{row:?}");
        assert!(error < 0.005, "{error:e}");
        // The exact numbers have three decimals.
        assert!(
            (log - exact).abs() < error + 5e-4,
            "{log} {exact} {error:e}"
        );
        assert!((row.rate_per_s.unwrap().ln() - log).abs() < 1e-9);
    }

    /// From the crossing point the search for the path of the first molecule took 45 000 calls. In
    /// the second one it was there after 5 000, and the search on the next mesh took 430 000 to
    /// come back to it. The exact numbers are from the same program as above.
    #[test]
    fn a_cold_path_that_is_far_from_the_crossing_point_takes_few_calls() {
        let early_bump = (
            [
                0.177_138_44,
                1.086_000_1,
                2.240_141_1,
                0.025_834_286,
                2.745_678_9,
            ],
            [
                [-0.001_486_352, 2.154_517_1, 0.076_631_271],
                [0.002_862_548_5, 3.086_318_2, 0.261_116_71],
            ],
        );
        let deep_dip = (
            [
                0.244_091_16,
                0.710_489_22,
                2.311_196_2,
                0.020_702_627,
                4.795_956_5,
            ],
            [
                [0.0, 2.311_196_2, 1.0],
                [-0.014_906_23, 3.310_994_1, 0.133_900_31],
            ],
        );
        for ((shape, bumps), temperature, exact, action) in [
            (early_bump, 75.0, 13.875, 17.13),
            (deep_dip, 50.0, 13.923, 13.59),
        ] {
            let molecule = bond_with_bumps(2.014_101_78, shape, bumps);
            let row = molecule.thermal_row(temperature, 10.0 * INVERSE_CM);
            assert_right(&row, exact);
            assert!((row.action.unwrap() - action).abs() < 0.01, "{row:?}");
            assert!(row.engine_calls < Some(4_488), "{:?}", row.engine_calls);
        }
    }

    /// Where the two paths of a molecule change over, the instanton says so. The exact numbers are from
    /// the same program as above.
    #[test]
    fn a_second_path_takes_over_on_cooling() {
        let molecule = bond_that_rests_in_the_product();
        for (temperature, exact, close, most) in [
            (300.0, 16.519, false, 1_000),
            (200.0, 15.278, true, 1_500),
            (100.0, 14.970, false, 1_700),
        ] {
            let row = molecule.thermal_row(temperature, 10.0 * INVERSE_CM);
            assert_right(&row, exact);
            let beside = row.level_mean.unwrap();
            let instanton = beside.ln_instanton_rate.unwrap();
            assert!(
                (instanton - exact).abs() < 0.5,
                "{temperature}: {instanton}"
            );
            let warning = beside.instanton_warning.unwrap_or_default();
            assert_eq!(warning.contains("two paths"), close, "{warning}");
            assert!(row.engine_calls < Some(most), "{:?}", row.engine_calls);
        }
    }

    /// Levels above the product carry the rate there, which no path shows. The exact numbers are
    /// from the decay of each level by the Green's function of the product.
    #[test]
    fn a_product_above_the_reactant_has_the_rate_of_the_levels_above_it() {
        let molecule = falling_bond([0.190_245, 1.331_23, 2.410_67, 0.024_706, 0.246_33, 0.0]);
        let row = molecule.thermal_row(100.0, 10.0 * INVERSE_CM);
        assert_right(&row, -118.624);
        let beside = row.level_mean.unwrap();
        assert_eq!(beside.instanton_status, "approximate");
        let warning = beside.instanton_warning.unwrap();
        assert!(
            warning.contains("above the minimum of the reactant"),
            "{warning}"
        );
        assert!(row.engine_calls < Some(1000), "{:?}", row.engine_calls);
        // The product has no wall for the levels far up, and the error holds what they can have.
        let row = molecule.thermal_row(1_000.0, 10.0 * INVERSE_CM);
        let [log, error] = [row.ln_rate, row.ln_rate_error].map(Option::unwrap);
        assert!((0.1..0.6).contains(&error), "{error}");
        assert!((log - 5.548).abs() < error, "{log} {error}");
    }

    /// A dip at the minimum that is narrower than the lowest function changes the levels a little and
    /// the curvature there by a factor of twenty. The exact number is that of two programs.
    #[test]
    fn a_narrow_dip_at_the_minimum_keeps_the_levels() {
        let (rest, bond) = (1.83, 2.354_690_3);
        let at = move |r: f64, product: bool| {
            let (deep, wide) = (0.081_956_184, 0.776_819_18);
            let own = |r: f64| {
                let part = (-wide * (r - rest)).exp();
                let u = (r - rest) / 0.030_446_076;
                let dip = -0.003_690_400_1 * (-u * u).exp();
                [
                    deep * (1.0 - part).powi(2) + dip,
                    2.0 * deep * wide * part * (1.0 - part) - 2.0 * u / 0.030_446_076 * dip,
                    2.0 * deep * wide * wide * part * (2.0 * part - 1.0)
                        + (4.0 * u * u - 2.0) / 0.030_446_076_f64.powi(2) * dip,
                ]
            };
            if !product {
                return own(r);
            }
            let (height, decay) = (0.011_974_163, 1.156_926_8);
            let falls = height * (-decay * (r - bond)).exp();
            [
                own(bond)[0] + falls - height,
                -decay * falls,
                decay * decay * falls,
            ]
        };
        let molecule = bond_with_engines([15.994_914_62, 2.014_101_78], [rest, bond], at);
        let row = molecule.thermal_row(150.0, 10.0 * INVERSE_CM);
        assert_right(&row, 14.593);
    }

    /// A product that turns the bond back has levels of its own, and no rate from a level.
    #[test]
    fn a_product_that_holds_the_bond_keeps_its_instanton_with_a_warning() {
        let curve = |r: f64, product: bool| {
            let [rest, force, height] = match product {
                false => [1.83, 0.5, 0.0],
                true => [2.6, 0.4, -0.02],
            };
            let away = r - rest;
            [0.5 * force * away * away + height, force * away, force]
        };
        // The length where the two energies are equal.
        let bond = {
            let gap = |r: f64| curve(r, false)[0] - curve(r, true)[0];
            let (mut low, mut high) = (1.83, 2.6);
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                if gap(middle) < 0.0 {
                    low = middle
                } else {
                    high = middle
                }
            }
            low
        };
        let molecule = bond_with_engines([15.994_914_62, 2.014_101_78], [1.83, bond], curve);
        let row = molecule.thermal_row(300.0, 10.0 * INVERSE_CM);
        assert_eq!(row.status, "approximate", "{row:?}");
        assert!(row.level_mean.is_none() && row.ln_rate.is_some());
        let warning = row.warning.unwrap();
        assert!(warning.contains("its levels are separate"), "{warning}");
    }

    #[test]
    fn a_second_search_without_a_path_refuses_the_row() {
        let molecule = bond_that_rests_in_the_product();
        let beta = 1.0 / (KB_HARTREE * 50.0);
        let coupling = 10.0 * INVERSE_CM;
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let options = channel.options(beta);
        let start = channel.first_starts(beta);
        let first = channel.solve(start, beta, coupling, &options).unwrap();
        let steps = LobattoGoldenOptions {
            max_iterations: 1,
            ..options.clone()
        };
        let before = molecule.engine_calls().unwrap();
        let found = channel.lowest_path(first, None, beta, coupling, &steps);
        let error = found.err().unwrap();
        assert_eq!(refusal_kind(&error), "numerical-refusal");
        let text = error.to_string();
        assert!(text.contains("A second search found no path"), "{text}");
        // The search with the Hessians at every node takes thousands.
        let calls = molecule.engine_calls().unwrap();
        assert!(calls - before < 1_000, "{}", calls - before);
        // A finer mesh gets the same answer without a call.
        let again = channel.path(beta, coupling, &options).err().unwrap();
        assert_eq!(again.to_string(), text);
        assert_eq!(molecule.engine_calls(), Some(calls));
    }

    /// Only a second search says that the path of the instanton gives the rate.
    fn assert_unconfirmed(beside: &LevelMeanRecord) {
        assert_eq!(beside.instanton_status, "approximate", "{beside:?}");
        assert_eq!(beside.ln_instanton_rate_error, None);
        let warning = beside.instanton_warning.as_deref().unwrap_or_default();
        assert!(warning.contains("only a second search"), "{warning}");
    }

    /// The check of a path forgets what an earlier one at the same temperature found, and a path
    /// keeps what its own check found.
    #[test]
    fn the_check_of_a_path_replaces_the_one_before() {
        let coupling = 10.0 * INVERSE_CM;
        let check = |molecule: &Molecule, temperature: f64| {
            let beta = 1.0 / (KB_HARTREE * temperature);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let options = channel.options(beta);
            let start = channel.first_starts(beta);
            let first = channel.solve(start, beta, coupling, &options).unwrap();
            *channel.second.borrow_mut() = Some((beta, SecondPath::Above(1.0)));
            channel
                .lowest_path(first, None, beta, coupling, &options)
                .unwrap();
            channel.second(beta)
        };
        // No molecule at rest has a lower action.
        let found = check(&bond_that_rests_in_the_product(), 300.0);
        assert!(found.is_none());
        let shape = [
            0.170_353_87,
            1.173_090_5,
            2.296_686_7,
            0.036_279_4,
            2.594_717_4,
        ];
        let hill = [0.014_085_419, 5.197_058_5, 0.729_102_55];
        let well = [-0.133_105_25, 8.616_774_3, 0.521_046_11];
        let molecule = bond_with_hills([1_000.0, 6.317_702_06], shape, [hill, well]);
        let found = check(&molecule, 200.0);
        assert!(matches!(found, Some(SecondPath::Same)));

        // A finer mesh starts again and is worse, so the rate keeps this path.
        let beta = 1.0 / (KB_HARTREE * 200.0);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let path = channel
            .path(beta, coupling, &channel.options(beta))
            .unwrap();
        for finer in [
            None,
            Some((beta, SecondPath::Missing(SiError::runtime("no path")))),
        ] {
            *channel.second.borrow_mut() = finer;
            let own = channel.check(&path, beta, &mut Cost::default()).second;
            assert!(matches!(own, Some(SecondPath::Same)));
        }
    }

    /// A molecule at rest far out in a product that is a straight line has any low action. The
    /// exact number has the levels of the bond and its rotation, from two programs that agree.
    #[test]
    fn a_product_that_falls_all_the_way_out_keeps_its_rate() {
        let (rest, slope) = (60.0, -0.036_879_42);
        let reactant = move |r: f64| {
            let (deep, wide) = (0.214_096_95, 0.764_392_06);
            let part = (-wide * (r - rest)).exp();
            [
                deep * (1.0 - part).powi(2),
                2.0 * deep * wide * part * (1.0 - part),
                2.0 * deep * wide * wide * part * (2.0 * part - 1.0),
            ]
        };
        let height = 0.042_832_37;
        let gap = |r: f64| reactant(r)[0] - height - slope * (r - rest);
        let (mut near, mut far) = (rest, rest + 2.0);
        for _ in 0..60 {
            let middle = 0.5 * (near + far);
            if gap(middle) < 0.0 {
                near = middle;
            } else {
                far = middle;
            }
        }
        let at = move |r: f64, product: bool| match product {
            false => reactant(r),
            true => [height + slope * (r - rest), slope, 0.0],
        };
        let mass = 4.242_609_757_9;
        let molecule = bond_with_engines([mass, mass], [rest, near], at);
        for (temperature, exact) in [(200.0, 4.541), (403.0, 6.694)] {
            let row = molecule.thermal_row(temperature, 2.0 * INVERSE_CM);
            assert_right(&row, exact);
            let beside = row.level_mean.unwrap();
            let instanton = beside.ln_instanton_rate.unwrap();
            assert!(
                (instanton - exact).abs() < 0.15,
                "{temperature}: {instanton}"
            );
            assert_unconfirmed(&beside);
        }
    }

    /// The product falls below the reactant, rises above it again and has a deep well farther out.
    /// No level of the reactant feels this well, and the rate is that without it.
    #[test]
    fn a_well_behind_a_dip_of_the_product_changes_no_rate() {
        let shape = [
            0.170_353_87,
            1.173_090_5,
            2.296_686_7,
            0.036_279_4,
            2.594_717_4,
        ];
        let hill = [0.014_085_419, 5.197_058_5, 0.729_102_55];
        let well = [-0.133_105_25, 8.616_774_3, 0.521_046_11];
        let logs = [[hill, FLAT], [hill, well]].map(|hills| {
            let molecule = bond_with_hills([1_000.0, 6.317_702_06], shape, hills);
            let row = molecule.thermal_row(200.0, 10.0 * INVERSE_CM);
            let beside = row.level_mean.unwrap();
            [row.ln_rate, beside.ln_instanton_rate].map(Option::unwrap)
        });
        for (one, other) in logs[0].iter().zip(logs[1]) {
            assert!((one - other).abs() < 1e-3, "{logs:?}");
        }
    }

    /// The second search ends at another path, and the product falls far below both. The exact
    /// number has the levels of the bond and its rotation.
    #[test]
    fn a_second_path_in_a_product_that_falls_all_the_way_out_has_the_rate() {
        let shape = [
            0.198_000_56,
            1.288_684_4,
            2.354_456_1,
            0.314_099_93,
            0.429_340_41,
        ];
        let hill = [0.035_028_979, 2.736_388_4, 0.235_277_98];
        let molecule = bond_with_hills(OXYGEN_DEUTERIUM, shape, [hill, FLAT]);
        let row = molecule.thermal_row(500.0, 10.0 * INVERSE_CM);
        assert_right(&row, 0.802);
        let beside = row.level_mean.unwrap();
        let instanton = beside.ln_instanton_rate.unwrap();
        assert!((instanton - 0.802).abs() < 0.3, "{instanton}");
        assert_unconfirmed(&beside);
        let warning = beside.instanton_warning.unwrap();
        assert!(warning.contains("two paths"), "{warning}");
    }

    /// A Morse bond at a right angle to one that stays, with a product that is a straight line along
    /// it. Only a second search confirms the rate, so what the instanton misses on the harmonic
    /// surfaces gives the row no error.
    #[test]
    fn an_unconfirmed_rate_has_no_error_by_what_the_instanton_misses() {
        let (rest, bond, slope) = (1.83, 2.4, -0.036_879_42);
        let morse = move |r: f64| {
            let (deep, wide) = (0.214_096_95, 0.764_392_06);
            let part = (-wide * (r - rest)).exp();
            [
                deep * (1.0 - part).powi(2),
                2.0 * deep * wide * part * (1.0 - part),
            ]
        };
        let gate = |product: bool| {
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let ways = [3, 6].map(|atom| [0, 1, 2].map(|k| x[atom + k] - x[k]));
                let lengths = ways.each_ref().map(|way| blue_norm2(way));
                let [energy, pull] = match product {
                    false => morse(lengths[0]),
                    true => [morse(bond)[0] + slope * (lengths[0] - bond), slope],
                };
                let (stiff, stretch, bend) = (0.5, lengths[1] - 1.83, 0.1);
                let cosine = exact_dot_f64(&ways[0], &ways[1]) / (lengths[0] * lengths[1]);
                let pulls = [pull, stiff * stretch];
                let turn = bend * cosine;
                let mut gradient = vec![0.0; 9];
                for i in [0, 1] {
                    for k in [0, 1, 2] {
                        let along = ways[i][k] / lengths[i];
                        let across = ways[1 - i][k] / lengths[1 - i] - cosine * along;
                        let own = pulls[i] * along + turn * across / lengths[i];
                        gradient[3 * (i + 1) + k] += own;
                        gradient[k] -= own;
                    }
                }
                let springs = 0.5 * (stiff * stretch * stretch + bend * cosine * cosine);
                Ok((energy + springs, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let elements = || ["O", "H", "H"].map(String::from).to_vec();
        let place = |r: f64| vec![0.0, 0.0, 0.0, 0.0, 0.0, r, 0.0, 1.83, 0.0];
        let gates = [false, true].map(gate);
        let [low, high] = [rest, bond].map(place);
        let minimum = State::of_engine(&gates[0], &low).unwrap();
        let crossed = [0, 1].map(|state| State::of_engine(&gates[state], &high).unwrap());
        let molecule = Molecule::new(
            &[15.994_914_62, 2.014_101_78, 2.014_101_78],
            (elements(), low, minimum),
            (elements(), high, crossed),
            Some(Engines::new(gates, 0.0, 0)),
        )
        .unwrap();
        let row = molecule.thermal_row(300.0, 2.0 * INVERSE_CM);
        assert_eq!(row.status, "approximate", "{row:?}");
        assert_eq!(row.ln_rate_error, None);
        let warning = row.warning.as_deref().unwrap_or_default();
        assert!(warning.contains("only a second search"), "{warning}");
        assert!(row.harmonic_ratio_to_exact.is_some(), "{row:?}");
        assert_eq!(row.channels.unwrap()[0].ln_error, None);
    }

    /// The Hessians that a path has kept give its determinant and its curvature again.
    #[test]
    fn no_noise_on_the_hessians_changes_nothing() {
        let molecule = pyramid([LIGHT; 3], true);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        // A channel starts the next path from the last one, so each path has a channel of its own.
        let solved = |keep_hessians: bool| {
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let options = LobattoGoldenOptions {
                keep_hessians,
                ..channel.options(beta)
            };
            channel.path(beta, 1e-4, &options).unwrap()
        };
        let path = solved(true);
        let changes = |size: f64| {
            let mut signs = Signs::new(1);
            let mut noise = |_| (0..144).map(|_| size * signs.next()).collect();
            path.changes_by_hessian_noise(1, &mut noise).unwrap()[0]
        };
        assert!(changes(0.0).abs() < 1e-12, "{:e}", changes(0.0));
        let ratio = changes(2e-6) / changes(1e-6);
        assert!((ratio - 2.0).abs() < 1e-3, "{ratio}");
        // Only the Hessians of the engines have noise, and the others lie between them.
        let mut drawn = 0;
        let mut count = |_| {
            drawn += 1;
            vec![0.0; 144]
        };
        path.changes_by_hessian_noise(1, &mut count).unwrap();
        assert_eq!(drawn, path.calls.hessians);

        let light = solved(false);
        assert_eq!(light.log_rate, path.log_rate);
        let mut none = |_| vec![0.0; 144];
        assert!(light.changes_by_hessian_noise(1, &mut none).is_err());
    }

    /// Only the measurement of the noise asks for these products.
    pub(super) fn lose_the_noise(molecule: &mut Molecule) {
        let engines = molecule.engines.as_mut().unwrap();
        for state in &mut engines.states {
            let fail = |_: &[f64], _: &[f64]| Err(SiError::runtime("the engine gave no forces"));
            state.get_mut().set_independent_product(fail);
        }
        let points = ["minimum", "reactant"].map(|state| shipped(state).coordinates_bohr);
        engines.noise = EngineNoise::measure(&engines.states, &points[0], &points[1]);
        assert!(engines.noise.is_err());
    }

    #[test]
    fn a_failed_measurement_of_the_noise_leaves_the_rate_unconfirmed() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let expected = molecule.thermal_row(4_000.0, 1e-4);
        let at_energy = molecule.energy_row(9.0, None, 1e-4);
        assert!(expected.noise_bar.is_none() && expected.ln_rate_error.is_some());
        assert_eq!(expected.status, "ok");
        lose_the_noise(&mut molecule);
        let says_why = |text: &str| {
            text.contains("could not be measured, so no error")
                && text.contains("the engine gave no forces")
        };

        let row = molecule.thermal_row(4_000.0, 1e-4);
        assert_eq!((row.status, row.ln_rate), ("approximate", expected.ln_rate));
        assert_eq!((row.ln_rate_error, row.noise_bar), (None, None));
        assert_eq!(row.ratio_to_classical, None);
        assert!(says_why(&serde_json::to_string(&row).unwrap()));
        assert!(csv_cells(&row).iter().any(|cell| says_why(cell)));

        let row = molecule.energy_row(9.0, None, 1e-4);
        assert_eq!(
            (row.status, row.rate_per_s),
            ("approximate", at_energy.rate_per_s)
        );
        assert_eq!((row.ln_error, row.noise_bar), (None, None));
        assert!(says_why(&serde_json::to_string(&row).unwrap()));
        assert!(fixed_energy::csv_cells(&row)
            .iter()
            .any(|cell| says_why(cell)));
    }

    /// Noise of the second derivatives at the minimum and along the path.
    fn set_noise(molecule: &mut Molecule, minimum: f64, path: f64) {
        let noise = |size: f64| HessianNoise {
            energies: Vec::new(),
            columns: vec![vec![size; 12]; 8],
        };
        molecule.engines.as_mut().unwrap().noise = Ok(Some(EngineNoise {
            minimum: noise(minimum),
            path: [noise(path), noise(path)],
        }));
    }

    /// `surface` with noise of this standard deviation on every energy, the same one at the same
    /// geometry.
    fn with_noisy_energies(mut surface: EngineEval, size: f64, seed: u64) -> RefCell<EngineGate> {
        let noisy: EngineEval = Box::new(move |x: &[f64]| {
            let (energy, gradient) = surface(x)?;
            let mix = |last: u64, x: &f64| last.rotate_left(7).wrapping_mul(31) ^ noise_place(*x);
            Ok((
                energy + size * Signs::new(x.iter().fold(seed, mix)).normal(),
                gradient,
            ))
        });
        RefCell::new(RgpotGate::new(noisy))
    }

    /// The molecule with two such engines, whose noise is known.
    fn set_noisy_energies(molecule: &mut Molecule, states: [EngineEval; 2], size: f64, seed: u64) {
        let mut seeds = [seed, seed + 1000].into_iter();
        let states = states.map(|one| with_noisy_energies(one, size, seeds.next().unwrap()));
        let zero = states[0].borrow_mut().one(&molecule.minimum).unwrap().0;
        molecule.engines = Some(Engines::new(states, zero, 0));
        set_noise(molecule, 0.0, 0.0);
        if let Ok(Some(noise)) = &mut molecule.engines.as_mut().unwrap().noise {
            noise
                .path
                .iter_mut()
                .for_each(|own| own.energies = vec![size]);
        }
    }

    /// The energy of the minimum counts with its whole noise over `k_B T`. That of the path
    /// averages out in a thermal rate, and the derivatives by the temperature enlarge it at a
    /// fixed energy.
    #[test]
    fn the_noise_of_the_energies_is_in_the_bar_of_a_path() {
        let bond: Bond = |step| pulled(step, -0.3, -0.12);
        let mut molecule = pyramid_with([LIGHT; 3], bond, true);
        let size = 4e-6;
        let mut rows = |size: f64, seed: u64| {
            let states: [EngineEval; 2] = [
                Box::new(|x: &[f64]| Ok(springs(x, false))),
                Box::new(move |x: &[f64]| Ok(product_springs(x, Some(bond)))),
            ];
            set_noisy_energies(&mut molecule, states, size, seed);
            (
                [100.0, 300.0].map(|kelvin| molecule.thermal_row(kelvin, 1e-4)),
                molecule.energy_row(12.0, None, 1e-4),
            )
        };
        let (thermal, at_energy) = rows(0.0, 0);
        assert!(thermal[0].noise_bar.unwrap() < 1e-9);
        for seed in 1..=3 {
            let (noisy, row) = rows(size, seed);
            for (row, expected) in noisy.iter().zip(&thermal) {
                let of_minimum = size / (KB_HARTREE * expected.temperature_k);
                let least = bar_from_samples(DIRECTIONS, &[of_minimum]);
                let bar = row.noise_bar.unwrap();
                assert!(bar > least && bar < 4.0 / 3.0 * least, "{bar} {least}");
                let moved = (row.ln_rate.unwrap() - expected.ln_rate.unwrap()).abs();
                assert!(
                    moved < bar && bar < row.ln_rate_error.unwrap(),
                    "{moved} {bar}"
                );
            }
            let logs = [&row, &at_energy].map(|row| row.ln_cumulative_probability.unwrap());
            let (moved, bar) = ((logs[0] - logs[1]).abs(), row.noise_bar.unwrap());
            assert!(moved < bar && bar < 0.5, "{moved} {bar}");
            assert!(bar < error_of_path(&row).unwrap());
        }
    }

    /// A rate with a factor for a bend close to a straight line has the same energy of the minimum.
    #[test]
    fn the_noise_of_the_energy_of_the_minimum_is_in_the_bar_next_to_a_straight_line() {
        let molecule = |size: f64| {
            let mut molecule = springs_between(
                ("O", 15.994_915),
                [[0.5, 1.82, 0.1361, 3.4], [0.5, 2.0, 0.1361, 3.9]],
                [0.0; 3],
                [1.91, 3.65],
            );
            let noise = |energies: &[f64]| HessianNoise {
                energies: energies.to_vec(),
                columns: vec![vec![0.0; 9]; 8],
            };
            molecule.engines.as_mut().unwrap().noise = Ok(Some(EngineNoise {
                minimum: noise(&[]),
                path: [noise(&[size]), noise(&[size])],
            }));
            molecule
        };
        let near_line = molecule(0.0).channels(Rotation::Without).unwrap()[0]
            .near_line(1.0 / (KB_HARTREE * 300.0), false)
            .unwrap();
        assert!(!near_line.is_empty());
        let size = 4e-6;
        let (exact, noisy) = (molecule(0.0), molecule(size));
        for kelvin in [150.0, 300.0] {
            let [exact, noisy] = [&exact, &noisy].map(|own| own.thermal_row(kelvin, 1e-4));
            assert!(exact.noise_bar.unwrap() < 1e-9);
            let least = bar_from_samples(DIRECTIONS, &[size / (KB_HARTREE * kelvin)]);
            let bar = noisy.noise_bar.unwrap();
            assert!(bar > least && bar < 4.0 / 3.0 * least, "{bar} {least}");
        }
    }

    /// The noise hides what colder paths change of the lowest level, so the search has no more paths
    /// than without noise, and the errors hold the level. The second product has a minimum above the
    /// lowest level of the reactant. The noise can stop the search for it, and then a lower level
    /// can be missing for all that is known.
    #[test]
    fn the_noise_of_the_energies_does_not_make_the_cold_paths_colder() {
        let bonds: [Bond; 2] = [
            |step| pulled(step, -0.3, -0.12),
            |step| pulled(step, 0.3, -0.05),
        ];
        for (bond, above) in bonds.into_iter().zip([false, true]) {
            let mut molecule = pyramid_with([LIGHT; 3], bond, true);
            let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
            let mut row = |size: f64, seed: u64| {
                let states: [EngineEval; 2] = [
                    Box::new(|x: &[f64]| Ok(springs(x, false))),
                    Box::new(move |x: &[f64]| Ok(product_springs(x, Some(bond)))),
                ];
                set_noisy_energies(&mut molecule, states, size, seed);
                let row = molecule.energy_row(12.0, None, 1e-4);
                let channel = &molecule.channels(Rotation::Without).unwrap()[0];
                let (_, floor) = channel.softest_vibrations(zero_point, &mut Cost::default());
                let floor = (floor - zero_point) / KCAL_MOL;
                (
                    row.lowest_levels.unwrap()[0],
                    row.engine_calls.unwrap(),
                    floor,
                )
            };
            let (exact, calls, floor) = row(0.0, 0);
            for seed in 1..=2 {
                let (level, noisy_calls, _) = row(4e-6, seed);
                assert!(above || noisy_calls <= calls, "{noisy_calls} {calls}");
                let miss = (level.energy_kcal_mol - exact.energy_kcal_mol).abs();
                assert!(miss < level.energy_error_kcal_mol.unwrap(), "{level:?}");
                assert!(above || level.ln_weight_error.is_some(), "{level:?}");
                let miss = ln_certified(level.weight_kcal_mol / exact.weight_kcal_mol).abs();
                assert!(miss < level.ln_weight_error.unwrap_or(0.1), "{level:?}");
            }
            assert_eq!(floor > 1.0, above, "{floor}");
            assert!(exact.ln_weight_error.is_some(), "{exact:?}");
            let miss = (exact.energy_kcal_mol - floor).abs();
            assert!(
                miss < exact.energy_error_kcal_mol.unwrap(),
                "{exact:?} {floor}"
            );
        }
    }

    /// Between two zeros of the rate the energy of the minimum does nothing to `N(E)`, and what
    /// the noise of the energies along the bond does is left.
    #[test]
    fn the_noise_of_the_energies_is_in_the_bar_of_a_bond() {
        let omega = 2000.0 * INVERSE_CM;
        let mut molecule = two_atoms(omega, 2.2, 1.2, 0.0);
        let rest = [molecule.minimum[5], molecule.crossing[5]];
        let [stiff, height] = [molecule.crossed[0].hessian[35], molecule.crossed[1].energy];
        let slope = molecule.crossed[1].gradient[5];
        let size = 4e-6;
        let mut rows = |size: f64, seed: u64| {
            let states = [(0.0, 0.0, stiff), (height, slope, 0.0)];
            let mut from = rest.into_iter();
            let states = states.map(|(energy, slope, curvature)| -> EngineEval {
                let from = from.next().unwrap();
                Box::new(move |x: &[f64]| {
                    let apart = [0, 1, 2].map(|k| x[3 + k] - x[k]);
                    let length = blue_norm2(&apart);
                    let step = length - from;
                    let pull = apart.map(|part| (curvature * step + slope) * part / length);
                    let gradient = [pull.map(|part| -part), pull].concat();
                    Ok((energy + (0.5 * curvature * step + slope) * step, gradient))
                })
            });
            set_noisy_energies(&mut molecule, states, size, seed);
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            [2.0, 2.5, 3.0, 3.5, 4.0].map(|quanta| {
                let found = channel.overlap((quanta + 0.5) * omega, 0.0, &mut Cost::default());
                found.unwrap().unwrap()
            })
        };
        let expected = rows(0.0, 0);
        let mut moved = [const { Vec::new() }; 5];
        let mut bars = [const { Vec::new() }; 5];
        for seed in 1..=12 {
            for (i, (one, expected)) in rows(size, seed).iter().zip(&expected).enumerate() {
                let distance = one.found.log - expected.found.log;
                assert!(distance.abs() < one.found.error, "{i}: {distance}");
                moved[i].push(distance);
                bars[i].push(one.noise.unwrap());
            }
        }
        for (moved, bars) in moved.iter().zip(&bars) {
            let ratio = blue_norm2(bars) / blue_norm2(moved);
            assert!(ratio > 1.5 && ratio < 8.0, "{moved:?} {bars:?}");
        }
    }

    /// The error without the density of states. That of the pyramid between engines is not known,
    /// because it can become flat.
    fn error_of_path(row: &EnergyRecord) -> Option<f64> {
        row.channels.as_ref()?[0].ln_error
    }

    /// More noise widens the range of the temperatures, and then takes less of the rate. The
    /// product falls apart: a molecule that comes back has no error, with noise or without it.
    #[test]
    fn noise_along_the_paths_widens_the_temperatures_of_an_energy() {
        let _serial = crate::cbe::cbe_test_guard();
        let mut molecule = pyramid_with([LIGHT; 3], |step| pulled(step, -0.3, -0.12), true);
        let mut row = |size: f64| {
            set_noise(&mut molecule, 0.0, size);
            molecule.energy_row(12.0, None, 1e-4)
        };
        let [exact, little, much] = [0.0, 1e-12, 1e-6].map(&mut row);
        assert_eq!(little.rate_per_s, exact.rate_per_s);
        assert_eq!(little.thermal_paths, exact.thermal_paths);
        assert_eq!(much.thermal_paths, exact.thermal_paths + 2);
        let distance = (much.rate_per_s.unwrap() / exact.rate_per_s.unwrap()).ln();
        let error = error_of_path(&much).unwrap();
        assert!(distance.abs() < error, "{distance} {error}");
        let bars = [&little, &much].map(|row| row.noise_bar.unwrap());
        // The surfaces have no noise, so the whole distance comes from the wider range.
        assert!(distance.abs() < bars[1], "{distance} {bars:?}");
    }

    /// The distance to harmonic surfaces is zero, so the noise can hide only that of others. The
    /// product falls apart: a molecule that comes back has no error.
    #[test]
    fn noise_that_hides_what_steepest_descent_leaves_is_said_in_words() {
        let mut molecule = pyramid_with([LIGHT; 3], |step| pulled(step, -0.3, -0.12), true);
        let expected = molecule.energy_row(12.0, None, 1e-4);
        let says_why = |text: &str| text.contains("less noise may show that it is less");
        let row_says_why = |row: &EnergyRecord| says_why(&serde_json::to_string(row).unwrap());
        assert!(!row_says_why(&expected));

        // The first of these that is too much for the row.
        let mut hidden = [1e-4, 3e-4, 1e-3, 3e-3].into_iter().map(|size| {
            set_noise(&mut molecule, 0.0, size);
            molecule.energy_row(12.0, None, 1e-4)
        });
        let row = hidden.find(row_says_why).unwrap();
        assert_eq!(row.status, "approximate");
        assert!(error_of_path(&row) > error_of_path(&expected));
        assert!(fixed_energy::csv_cells(&row)
            .iter()
            .any(|cell| says_why(cell)));
    }

    /// A molecule that turns has another density of states, and the noise changes it by another
    /// part.
    #[test]
    fn the_noise_at_an_energy_counts_the_rotation() {
        let mut molecule = pyramid([LIGHT; 3], true);
        set_noise(&mut molecule, 1e-5, 0.0);
        let [still, turning] = [Rotation::Without, Rotation::Whole].map(|rotation| {
            let found = molecule.deviation_at_energy(9.0 * KCAL_MOL, rotation, 300.0, None);
            found.unwrap().unwrap()
        });
        assert!(
            (turning / still - 1.0).abs() > 1e-3,
            "{turning:e} {still:e}"
        );
    }

    /// A minimum along a soft mode can be gone with the noise. The rate is then as without it, and
    /// the row says in words that it has no error.
    #[test]
    fn noise_that_leaves_no_minimum_leaves_the_rate_unconfirmed() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let expected = molecule.thermal_row(4_000.0, 1e-4);
        assert!(expected.ln_rate_error.is_some());
        let entry = molecule.reactant.hessian[0];
        let lost = |well: &ReactantWell<'_>| {
            let lower = entry - well.hessian[0];
            if lower > 1e-6 {
                return Err(SiError::value("this is no minimum"));
            }
            Ok(lower)
        };
        set_noise(&mut molecule, 1e-9, 0.0);
        let small = molecule.deviation_by_minimum(lost).unwrap();
        assert!(small.unwrap().is_finite());
        set_noise(&mut molecule, 1e-5, 0.0);
        let large = molecule.deviation_by_minimum(lost).unwrap();
        assert_eq!(large, Some(f64::INFINITY));

        set_noise(&mut molecule, f64::NAN, 0.0);
        let row = molecule.thermal_row(4_000.0, 1e-4);
        assert_eq!((row.status, row.ln_rate), ("approximate", expected.ln_rate));
        assert_eq!((row.ln_rate_error, row.noise_bar), (None, None));
        assert!(expected.ratio_to_classical.is_some());
        assert_eq!(row.ratio_to_classical, None);
        let says_why = |text: &str| text.contains("remove a soft vibration, so no error");
        assert!(says_why(&serde_json::to_string(&row).unwrap()));
        assert!(csv_cells(&row).iter().any(|cell| says_why(cell)));
        assert!(!csv_cells(&expected).iter().any(|cell| says_why(cell)));

        let row = molecule.energy_row(9.0, None, 1e-4);
        assert_eq!((row.status, row.refusal.is_none()), ("approximate", true));
        assert!(row.rate_per_s.is_some());
        assert_eq!((row.ln_error, row.noise_bar), (None, None));
        assert!(says_why(&serde_json::to_string(&row).unwrap()));
        assert!(fixed_energy::csv_cells(&row)
            .iter()
            .any(|cell| says_why(cell)));
    }

    /// Noise that leaves the minimum uncertain leaves the rate, with a bar that contains it.
    #[test]
    fn an_uncertain_minimum_is_in_the_bar_of_the_rate() {
        let noisy = |left: f64| {
            let mut molecule = pyramid([LIGHT; 3], true);
            set_noise(&mut molecule, 1e-9, 1e-9);
            let beta = 1.0 / (KB_HARTREE * 4_000.0);
            molecule.engines.as_mut().unwrap().left = saddle::Left::of_a_minimum(left, beta);
            molecule
        };
        let hidden = |warning: &Option<String>| {
            let warning = warning.as_deref().unwrap_or_default();
            warning.contains("hides where the minimum of the reactant is")
        };
        let [still, small, large] =
            [0.0, 0.04, 0.3].map(|left| noisy(left).thermal_row(4_000.0, 1e-4));
        assert_eq!(
            (small.ln_rate, small.noise_bar),
            (still.ln_rate, still.noise_bar)
        );
        assert!(!hidden(&small.warning));
        let more = small.ln_rate_error.unwrap() - still.ln_rate_error.unwrap();
        assert!((more - 0.04).abs() < 1e-9, "{more}");

        assert_eq!(large.ln_rate, still.ln_rate);
        for (now, before) in [
            (large.noise_bar, still.noise_bar),
            (large.ln_rate_error, still.ln_rate_error),
        ] {
            let more = now.unwrap() - before.unwrap();
            assert!((more - 0.3).abs() < 1e-9, "{more}");
        }
        assert!(hidden(&large.warning), "{:?}", large.warning);

        let [still_at_energy, at_energy] =
            [0.0, 0.3].map(|left| noisy(left).energy_row(9.0, None, 1e-4));
        assert_eq!(at_energy.rate_per_s, still_at_energy.rate_per_s);
        let more = at_energy.noise_bar.unwrap() - still_at_energy.noise_bar.unwrap();
        assert!(more > 0.1, "{more}");
        assert!(hidden(&at_energy.warning), "{:?}", at_energy.warning);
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

    /// One displaced gradient in about eighty is that of another electronic state.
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
            if displaced && calls % 79 == 0 {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                gradient[3] += 0.2;
                gradient[0] -= 0.2;
            }
            Ok((energy, gradient))
        });
        let engines = molecule.engines.as_mut().unwrap();
        engines.states[1] = RefCell::new(RgpotGate::new(jumping));
        let row = molecule.thermal_row(400.0, 1e-4);
        let changed = changed.load(std::sync::atomic::Ordering::Relaxed);
        assert!(changed > 2, "{changed}");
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
        assert_eq!((row.status, closed.rate_per_s), ("approximate", None));
        // The instanton on these surfaces is less than half of their exact rate.
        assert!(row.energy_average.unwrap().ratios_to_exact[0].unwrap() < 1.0 / WRONG);
        let (rate, only) = (row.rate_per_s.unwrap(), open.rate_per_s.unwrap());
        assert!((rate / only - 1.0).abs() < 1e-12, "{rate} {only}");
    }

    /// The fast vibration hops onto a line that falls, and the two slow ones are the same in both
    /// states. So every level without a quantum of the fast one has the same rate, and only a few
    /// of them are in a window. Every average over them is then that rate. With the levels counted
    /// at the temperature of their own density it is 0.2 off here.
    #[test]
    fn levels_with_one_rate_give_it_in_every_window() {
        const FAST: f64 = 3600.0 / 219_474.63;
        const SLOW: [f64; 2] = [900.0 / 219_474.63, 1300.0 / 219_474.63];
        const HEIGHT: f64 = 20.0 * KCAL_MOL;
        let coupling = 1e-4;
        let masses_amu = [200.0, 210.0, 220.0];
        let masses = coordinate_masses(&masses_amu);
        let crossing = vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0, -1.0, 4.0, 0.0];
        let split = RigidSplit::new(&crossing, &masses, true).unwrap();
        let directions: Vec<Vec<f64>> = (split.internal.columns().into_iter())
            .map(|column| column.to_vec())
            .collect();
        let hop = (2.0 * HEIGHT).sqrt() / FAST;
        let (slope, fall) = (FAST * FAST * hop, 0.8 * FAST * FAST * hop);
        let state = |energy: f64, slope: f64, frequencies: [f64; 3]| {
            let along = |i: usize, k: usize| directions[k][i] * masses[i].sqrt();
            let curvature = |i: usize, j: usize| -> f64 {
                let modes = (0..3).map(|k| frequencies[k].powi(2) * along(i, k) * along(j, k));
                modes.sum()
            };
            State {
                energy,
                gradient: (0..9).map(|i| slope * along(i, 0)).collect(),
                hessian: (0..81).map(|cell| curvature(cell / 9, cell % 9)).collect(),
            }
        };
        let [first, second] = SLOW;
        let minimum = (0..9).map(|i| crossing[i] - hop * directions[0][i] / masses[i].sqrt());
        let elements: Vec<String> = ["C", "N", "O"].map(String::from).to_vec();
        let bound = [FAST, first, second];
        let molecule = Molecule::new(
            &masses_amu,
            (elements.clone(), minimum.collect(), state(0.0, 0.0, bound)),
            (
                elements,
                crossing.clone(),
                [
                    state(HEIGHT, slope, bound),
                    state(HEIGHT, -fall, [0.0, first, second]),
                ],
            ),
            None,
        )
        .unwrap();

        // The overlap of the lowest state of the fast vibration with the state of the line that
        // has the same energy, by the golden rule.
        let unit = (2.0 * fall).cbrt();
        let step = 1e-3 / FAST.sqrt();
        let overlap: f64 = (-9000..=9000)
            .map(|k| {
                let moved = f64::from(k) * step;
                let on_line = airy(-unit * (moved - hop + (0.5 * FAST - HEIGHT) / fall)).unwrap();
                let bound = (FAST / PI).powf(0.25) * (-0.5 * FAST * moved * moved).exp();
                bound * on_line.value * on_line.log_scale.exp()
            })
            .sum();
        let overlap = overlap * step * unit / fall.sqrt();
        let one = 2.0 * PI * (coupling * overlap).powi(2) / AU_TIME_S;

        for energy in [2.0, 3.0] {
            let row = molecule.energy_row(energy, None, coupling);
            let rate = row.rate_per_s.unwrap();
            let average = row.energy_average.unwrap();
            assert_eq!(average.ratios_to_exact.len(), 3, "{average:?}");
            for ratio in &average.ratios_to_exact {
                let distance = (rate / ratio.unwrap() / one).ln();
                assert!(distance.abs() < 0.01, "{energy}: {distance} {average:?}");
            }
        }
    }

    #[test]
    fn only_a_steady_average_checks_a_rate() {
        let average = |ratios: [f64; WINDOWS.len()]| {
            Average(ratios.map(|ratio| (ratio > 0.0).then(|| ratio.ln())))
        };
        let right = average([1.2, 1.1, 1.0]);
        assert_eq!(right.steady(), Some(1.2_f64.ln()));
        assert!(is_confirmed(&[right]));
        // The rate is right for one window and not for another one.
        let turning = average([1.6, 1.0, 1.0]);
        let vanishing = average([1.0, 1.0, -1.0]);
        for unsteady in [turning, vanishing, average([-1.0; WINDOWS.len()])] {
            assert_eq!(unsteady.steady(), None);
            assert!(!is_confirmed(&[unsteady]), "{unsteady:?}");
            assert!(is_confirmed(&[right, unsteady]), "{unsteady:?}");
        }
        let far = average([1.7, 1.6, 1.5]);
        assert_eq!(far.steady(), Some(1.7_f64.ln()));
        assert!(!is_confirmed(&[far]));
        assert!(!is_confirmed(&[right, far]));
    }

    /// The quadratic surfaces of an engine are those of the files, so both have one return.
    #[test]
    fn a_rate_whose_correlation_function_comes_back_has_a_warning() {
        let [cold, engine] =
            [false, true].map(|engines| pyramid([LIGHT; 3], engines).thermal_row(600.0, 1e-4));
        for row in [&cold, &engine] {
            assert_eq!(row.status, "approximate");
            assert!(row.correlation_return.unwrap() > 0.9);
            assert_eq!(row.ln_rate_error, None);
            assert_eq!(row.channels.as_ref().unwrap()[0].ln_error, None);
            let warning = row.warning.as_ref().unwrap();
            assert!(warning.contains("comes back"), "{warning}");
        }
        let energy = pyramid([LIGHT; 3], false).energy_row(4.0, None, 1e-4);
        assert_eq!((energy.status, energy.ln_error), ("approximate", None));
        assert!(energy.warning.unwrap().contains("comes back"));
        let hot = pyramid([LIGHT; 3], false).thermal_row(8_000.0, 1e-4);
        assert!(hot.correlation_return.unwrap() < DOUBTFUL_RETURN);
        assert!(hot.ln_rate_error.is_some());
        assert!(!warns_of_a_return(&hot.warning.unwrap_or_default()));
    }

    /// The molecule with engines that have the energy of its quadratic files, as a function of
    /// the atoms in space.
    fn turning_engines(mut molecule: Molecule) -> Molecule {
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
        molecule.engines = Some(Engines::new(states, 0.0, 0));
        molecule
    }

    /// The pyramid with a product whose minimum is above that of the reactant and whose lowest level
    /// is below it, both by half the difference of the zero-point energies.
    fn soft_product() -> Molecule {
        let mut molecule = pyramid([LIGHT; 3], false);
        for value in &mut molecule.crossed[1].hessian {
            *value *= 0.6;
        }
        let states = molecule.channels(Rotation::Without).unwrap()[0]
            .internal
            .each_ref()
            .map(|state| {
                let zero_point = 0.5 * exact_sum_f64(&state.frequencies().unwrap());
                [state.bottom().unwrap().1, zero_point]
            });
        let [reactant, product] = states;
        let half = 0.5 * (reactant[1] - product[1]);
        assert!(half > 0.0);
        molecule.crossed[1].energy += reactant[0] - product[0] + half;
        molecule
    }

    /// The path of stationary action rests in the product here, and the rate comes from the
    /// reactant.
    #[test]
    fn a_cold_path_rests_in_the_state_with_the_higher_lowest_level() {
        let files = soft_product();
        let channel = &files.channels(Rotation::Without).unwrap()[0];
        let shift = channel.zero_point_shift().unwrap();
        assert!(shift < 0.0, "{shift}");
        let beta = |kelvin: f64| 1.0 / (KB_HARTREE * kelvin);
        let cold = beta(20.0);
        assert_eq!(channel.product_shift(cold), Some(shift));
        assert_eq!(channel.product_shift(beta(3_000.0)), None);
        let correlation = channel.correlation(cold).unwrap();
        let log = |k: usize| correlation.log_leading(cold * k as f64 / 4000.0);
        let smallest = (1..4000).filter_map(log).fold(f64::INFINITY, f64::min);
        let [with, without] = [shift, 0.0].map(|shift| {
            let time = Channel::raised_path(channel.surfaces(), shift, cold)
                .unwrap()
                .time;
            correlation.log_leading(time).unwrap() - smallest
        });
        assert!(with.abs() < 0.1 && without > 5.0, "{with} {without}");

        let rate = |channel: &Channel<'_>| {
            let path = instanton(channel, cold, 1e-4).unwrap();
            (path.log_rate_times_zr, path.orbit.tau() / cold)
        };
        let of_files = rate(channel);
        let mut engines = turning_engines(soft_product());
        // The minimum of these engines is that of the surface at the crossing point.
        engines.frequencies = channel.internal[0].frequencies().unwrap();
        let of_engines = rate(&engines.channels(Rotation::Without).unwrap()[0]);
        assert!(
            (of_files.0 - of_engines.0).abs() < 0.2,
            "{of_files:?} {of_engines:?}"
        );
        assert!(
            of_files.1 > 0.5 && of_engines.1 > 0.5,
            "{of_files:?} {of_engines:?}"
        );
    }

    /// The quadratic surfaces at the crossing point of an engine can have the two levels in the
    /// order of the minima, or no minimum, although the engine has not. The rate has the order of
    /// the engine, and the comparison of the quadratic surfaces their own.
    #[test]
    fn an_engine_has_its_own_order_of_the_lowest_levels() {
        let files = soft_product();
        let channel = &files.channels(Rotation::Without).unwrap()[0];
        let own = channel.internal[0].frequencies().unwrap();
        let of_files = channel.zero_point_shift();
        let beta = |kelvin: f64| 1.0 / (KB_HARTREE * kelvin);
        let cold = beta(20.0);
        // A path at half of this temperature takes twenty times as long, for the same shift.
        let cool = beta(40.0);
        let shift_and_rate = |channel: &Channel<'_>| {
            let path = instanton(channel, cool, 1e-4).unwrap();
            (channel.product_shift(cool), path.log_rate_times_zr)
        };
        let mut engines = turning_engines(soft_product());
        engines.frequencies = own.clone();
        let (shift, rate) = shift_and_rate(&engines.channels(Rotation::Without).unwrap()[0]);
        assert!(shift.is_some_and(|shift| shift < 0.0), "{shift:?}");

        let stiff = pyramid([LIGHT; 3], false).crossed[1].clone();
        let mut without_minimum = files.crossed[1].clone();
        for value in &mut without_minimum.hessian {
            *value *= -0.2;
        }
        for crossed in [stiff, without_minimum] {
            let mut engines = turning_engines(soft_product());
            engines.frequencies = own.clone();
            engines.crossed[1] = crossed;
            let channel = &engines.channels(Rotation::Without).unwrap()[0];
            assert_eq!(channel.quadratic_shift(), None);
            let found = shift_and_rate(channel);
            assert_eq!(found.0, shift);
            assert!((found.1 - rate).abs() < 1e-3, "{} {rate}", found.1);
            assert_eq!(channel.product_shift(beta(3_000.0)), None);
        }

        let mut engines = turning_engines(pyramid([LIGHT; 3], false));
        engines.frequencies = own;
        engines.crossed[1] = files.crossed[1].clone();
        let channel = &engines.channels(Rotation::Without).unwrap()[0];
        assert_eq!(channel.zero_point_shift(), None);
        assert_eq!(channel.quadratic_shift(), of_files);
        let correlation = channel.correlation(cold).unwrap();
        let [compared, path] = [
            channel.compared_path(&correlation),
            channel.harmonic_path(&correlation),
        ]
        .map(|path| correlation.log_leading(path.unwrap().time).unwrap());
        assert!(path - compared > 5.0, "{path} {compared}");
    }

    /// Engines with the surfaces that the files have at the crossing point. The minimum is that of
    /// these surfaces, which is another one than in the files, and has the energy zero.
    fn engines_of(files: fn() -> Molecule) -> Molecule {
        let bottom = {
            let molecule = turning_engines(files());
            let engine = &molecule.engines.as_ref().unwrap().states[0];
            let bottom = {
                let gate = &mut *engine.borrow_mut();
                let forces = RgpotGate::new(|x: &[f64]| gate.one(x));
                let motion = ExternalMotion::Molecule { linear: false };
                let relaxed = relax_downhill(forces, &molecule.minimum, motion);
                let (bottom, _, converged) = relaxed.unwrap();
                assert!(converged);
                bottom
            };
            State::of_engine(engine, &bottom).map(|well| (bottom, well))
        };
        let (minimum, mut well) = bottom.unwrap();
        let mut molecule = files();
        for state in &mut molecule.crossed {
            state.energy -= well.energy;
        }
        well.energy = 0.0;
        let molecule = turning_engines(molecule);
        let elements = || molecule.elements.clone();
        Molecule::new(
            &molecule.masses_amu,
            (elements(), minimum, well),
            (
                elements(),
                molecule.crossing.clone(),
                molecule.crossed.clone(),
            ),
            molecule.engines,
        )
        .unwrap()
    }

    pub(super) fn in_opposite_orders() -> Molecule {
        engines_of(soft_product)
    }

    /// The path itself has an error of about 1e-6 at 2000 K. Files have no such error, and neither
    /// have engines whose two orders agree.
    #[test]
    fn opposite_orders_of_an_engine_leave_an_error_for_the_choice_of_the_path() {
        let orders = "the minimum of the product is 2.76 kcal/mol above that of the reactant, and \
                      its lowest level is 2.27 kcal/mol below that of the reactant";
        let soft = in_opposite_orders();
        let row = soft.thermal_row(2_000.0, 1e-4);
        assert_eq!(
            (row.status, row.ln_rate_error),
            ("ok", Some(CHOICE_OF_PATH))
        );
        assert_eq!(row.channels.unwrap()[0].ln_error, Some(CHOICE_OF_PATH));
        let warning = row.warning.unwrap();
        assert!(warning.contains(orders), "{warning}");
        assert!(warning.contains("is at least 0.3"), "{warning}");

        let row = soft.energy_row(30.0, None, 1e-4);
        assert!(row.ln_error.unwrap() >= CHOICE_AT_ENERGY, "{row:?}");
        assert_eq!(row.channels.unwrap()[0].ln_error, Some(CHOICE_AT_ENERGY));
        let warning = row.warning.unwrap();
        assert!(warning.contains(orders), "{warning}");
        assert!(warning.contains("is at least 0.5"), "{warning}");

        // The light atoms swing far along the seam of the files, which has a larger error.
        let agreeing = engines_of(|| pyramid([LIGHT; 3], false));
        for (molecule, flat_seam) in [(soft_product(), true), (agreeing, false)] {
            let row = molecule.thermal_row(4_000.0, 1e-4);
            let error = row.ln_rate_error.unwrap();
            assert_eq!(error > CHOICE_OF_PATH, flat_seam, "{error}");
            let warning = row.warning.unwrap_or_default();
            assert_eq!(warning.contains("swings far along the seam"), flat_seam);
            assert!(!warning.contains("opposite orders"), "{warning}");
        }
    }

    /// The shift of an engine says nothing about the quadratic surfaces, whose integral is compared
    /// with their own path.
    #[test]
    fn the_exact_rate_at_an_energy_is_on_the_own_path_of_the_quadratic_surfaces() {
        let engines = turning_engines(pyramid([LIGHT; 3], false));
        let channel = &engines.channels(Rotation::Without).unwrap()[0];
        let energy = 4.0 * KCAL_MOL + 0.5 * exact_sum_f64(&engines.frequencies);
        let start = channel.start_beta(energy).unwrap();
        let own = flux(channel, energy, start, 1e-4, &mut Cost::default()).unwrap();
        let without = channel
            .log_exact_over_instanton(&own, energy, 1e-4)
            .unwrap();
        let correlation = channel.correlation(own.at.beta).unwrap();
        *channel.shifts.borrow_mut() = vec![(own.at.beta, Some(2.0 * KCAL_MOL))];
        let [shifted, compared] = [
            channel.harmonic_path(&correlation),
            channel.compared_path(&correlation),
        ]
        .map(|path| path.unwrap().time / own.at.beta);
        assert!((shifted - compared).abs() > 1e-2, "{shifted} {compared}");
        let with = channel
            .log_exact_over_instanton(&own, energy, 1e-4)
            .unwrap();
        assert_eq!(with, without);
    }

    /// Two equal states have opposite orders in the last digit, and their two paths are the same.
    #[test]
    fn opposite_orders_in_the_last_digit_leave_no_error() {
        let beta = 1.0 / (KB_HARTREE * 2_000.0);
        let mut molecule = in_opposite_orders();
        let (path, shift) = {
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let path = instanton(channel, beta, 1e-4).unwrap();
            (path, channel.zero_point_shift().unwrap())
        };
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let frequencies = molecule.frequencies.clone();
        let mut with_shift = |new: f64| {
            let scale = (zero_point + shift - new) / zero_point;
            molecule.frequencies = frequencies.iter().map(|one| scale * one).collect();
            molecule.raised_frequencies = molecule.frequencies.clone();
            let product = molecule.engines.as_mut().unwrap().product.get_mut();
            product.unwrap().as_mut().unwrap().energy = -0.5 * new;
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            assert!(channel.zero_point_shift().is_some(), "{new}");
            let found = channel.opposite_orders(&path, beta, CHOICE_OF_PATH);
            (found, molecule.thermal_row(2_000.0, 1e-4))
        };
        for shift in [1e-16, -1e-16] {
            let (found, row) = with_shift(shift);
            assert_eq!(found, None);
            assert!(
                row.ln_rate_error.unwrap() < CHOICE_OF_PATH,
                "{:?}",
                row.ln_rate_error
            );
            assert!(!row.warning.unwrap_or_default().contains("opposite orders"));
        }
        for shift in [0.1 / beta, -0.1 / beta] {
            let (found, row) = with_shift(shift);
            let error = found.unwrap().error;
            assert!(error > 0.1 && error < CHOICE_OF_PATH, "{error}");
            assert!(row.ln_rate_error.unwrap() > 0.1, "{:?}", row.ln_rate_error);
            assert!(row.warning.unwrap().contains("opposite orders"));
        }
        let (found, _) = with_shift(-1.0 / beta);
        assert_eq!(found.unwrap().error, CHOICE_OF_PATH);
    }

    #[test]
    fn a_long_time_or_a_flat_action_sets_the_paths_apart() {
        let of = |tau: f64, curvature: f64| between_paths(-0.01, [10.0, tau], curvature, 0.5);
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
        close(of(4.0, f64::INFINITY), 0.1);
        close(of(15.0, f64::INFINITY), 0.15);
        close(of(-5.0, f64::INFINITY), 0.15);
        close(of(4.0, 1e-3), 5.1);
        close(of(4.0, -1e-3), 5.1);
    }

    /// The rate is the sum over two kinds of crossing, and one of them has the opposite orders.
    #[test]
    fn one_kind_of_crossing_in_opposite_orders_is_enough_for_the_least_error() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let of = |channel: &Channel<'_>, opposite| {
            Ok(Solved {
                opposite,
                ..solved_with_rate_one(channel, beta)
            })
        };
        let orders = OppositeOrders {
            minimum: -1e-4,
            level: 1e-4,
            error: CHOICE_OF_PATH,
        };
        let solved = Ok(vec![of(&channels[0], Some(orders)), of(&channels[1], None)]);
        assert_eq!(molecule.total(&solved).unwrap().least_error, CHOICE_OF_PATH);
    }

    /// The product of an engine rises along the paths of one crossing, and a rate that has no such
    /// path is refused.
    #[test]
    fn a_risen_path_is_at_the_crossing_of_the_one_without_the_shift() {
        let mut engines = turning_engines(soft_product());
        let quadratic = engines.channels(Rotation::Without).unwrap()[0].internal[0].clone();
        engines.frequencies = quadratic.frequencies().unwrap();
        let channel = &engines.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 120.0);
        let options = channel.options(beta);
        let shift = channel.product_shift(beta).unwrap();
        let paths = [None, Some(shift)].map(|shift| {
            *channel.last.borrow_mut() = None;
            *channel.shifts.borrow_mut() = vec![(beta, shift)];
            channel.path(beta, 1e-4, &options).unwrap()
        });
        let start = Start::of_path(&paths[1], beta);
        let [without, risen] = paths.map(|path| path.orbit);
        let lift = |orbit: &LobattoGoldenOrbit| shift * (beta - orbit.tau());
        let change = risen.action() + lift(&risen) - without.action();
        let mut allowed = [lift(&without), lift(&risen)];
        allowed.sort_by(f64::total_cmp);
        assert!(allowed[0] < change && change < allowed[1], "{change}");
        assert!(largest_stretch(without.hop(), risen.hop()) < SAME_CROSSING);
        assert!(same_crossing([&without, &without], [beta; 2], 0.0));
        assert!(!same_crossing([&without, &without], [beta; 2], shift));
        assert!(!same_crossing([&without, &risen], [beta; 2], 0.0));

        let cooled = channel.cooled_path(shift, beta, 1e-4, &options).unwrap();
        let cooled = cooled.with_lower_product(shift).orbit;
        assert!((cooled.action() - risen.action()).abs() < 1e-3);
        assert!(largest_stretch(cooled.hop(), risen.hop()) < 1e-3);
        let hotter = [beta / COOLING, beta];
        assert!(!same_crossing([&risen, &risen], hotter, 0.0));

        // The product is above the reactant everywhere with this shift.
        for last in [None, Some((beta, start))] {
            *channel.last.borrow_mut() = last;
            *channel.shifts.borrow_mut() = vec![(beta, Some(1.0))];
            *channel.refused.borrow_mut() = RefusedPaths::default();
            let refusal = channel.path(beta, 1e-4, &options).err().unwrap();
            let refusal = refusal.to_string();
            assert!(
                refusal.contains("in another order than their minima"),
                "{refusal}"
            );
        }
    }

    /// The rate turns with the molecule in both. The factor compares two numbers in fixed
    /// directions, and would be wrong with one of each kind.
    #[test]
    fn quadratic_files_have_the_rate_and_the_factor_of_an_engine_with_their_energy() {
        let files = pyramid([LIGHT; 3], false);
        let engines = turning_engines(pyramid([LIGHT; 3], true));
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
            let fixed = flat_path(channel, beta, 2);
            let correlation = channel.correlation(beta).unwrap();
            let time = channel.harmonic_path(&correlation).unwrap().time;
            let expected = correlation.log_integral(time).unwrap() - fixed.log_rate_times_zr;
            assert!(
                (a.1 - expected).abs() < 1e-4,
                "{kelvin}: {} {expected}",
                a.1
            );
        }
    }

    /// Whether the rest of a warning has nothing but the ratio to the first pass.
    fn only_of_first_pass((_, rest): (&str, &str)) -> bool {
        !rest.contains(';') && rest.ends_with("times the first pass of the integral over the time")
    }

    /// The integral of a function that comes back depends on where it ends, so the row in the cold
    /// has the return as its first warning, and the instanton over the first pass where they
    /// differ.
    #[test]
    fn a_rate_far_from_its_integral_over_the_time_has_a_warning() {
        let row = |kelvin: f64| shifted_pyramid(0.0).thermal_row(kelvin, 1e-4);
        let cold = row(100.0).warning.unwrap();
        assert!(cold.contains("comes back"), "{cold}");
        assert!(
            cold.split_once("; ").is_none_or(only_of_first_pass),
            "{cold}"
        );
        let warning = row(8_000.0).warning.unwrap();
        assert!(
            warning.contains("times the integral over the time"),
            "{warning}"
        );
    }

    /// The product bends down where the second and the third bond change in opposite directions,
    /// and has no force along this. A wall holds the molecule in it or not. Every row has one
    /// warning of the return at most.
    #[test]
    fn a_bend_without_a_force_brings_back_a_product_that_holds_together() {
        let bent = |wall: f64| bent_product(|step| pulled(step, 0.3, -0.12), 0.0, wall);
        let molecule = |wall: f64, engines: bool| {
            let mut molecule = pyramid([LIGHT; 3], true);
            let product = RefCell::new(RgpotGate::new(bent(wall)));
            molecule.crossed[1] = State::of_engine(&product, &molecule.crossing).unwrap();
            if engines {
                molecule.engines.as_mut().unwrap().states[1] = product;
            } else {
                molecule.engines = None;
                molecule = with_level_below(molecule, 0.0);
            }
            molecule.thermal_row(600.0, 1e-4)
        };
        for row in [molecule(0.05, false), molecule(0.05, true)] {
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            assert!(row.correlation_return.unwrap() > 0.5);
            let warning = row.warning.unwrap();
            assert!(warning.contains("can come back"), "{warning}");
            // The files do not say how wide the seam is, and the molecule swings far along it.
            let flat = flat_seam::warning(row.ln_rate_error.is_some());
            let warning = warning.replace(&format!("; {flat}"), "");
            assert!(
                warning.split_once("; ").is_none_or(only_of_first_pass),
                "{warning}"
            );
        }
        let open = molecule(0.0, true);
        // On its harmonic surfaces the instanton is 2.1 times the integral, and the error has that
        // and on one side twice the distance on the line.
        assert_eq!(open.status, "approximate", "{:?}", open.refusal);
        let on_line = open.channels.as_ref().unwrap()[0].instanton_over_exact_on_line;
        let error = open.ln_rate_error.unwrap();
        let of_line = on_line.unwrap().ln().abs();
        assert!(
            (error - 2.0 * of_line - 0.81).abs() < 0.02,
            "{error}, {on_line:?}"
        );
        let [low, high] = open.ln_rate_range.unwrap();
        let log = open.ln_rate.unwrap();
        assert!((log - low - error).abs() < 1e-12);
        assert!((high - log + of_line - error).abs() < 1e-12);
        assert!(open
            .correlation_return
            .is_none_or(|share| share < DOUBTFUL_RETURN));
        assert!(!warns_of_a_return(&open.warning.unwrap_or_default()));
    }

    /// The bond that breaks bends down and has most of the force. A wall further out sends the
    /// molecule back, and without it nothing comes back.
    #[test]
    fn a_wall_brings_back_a_molecule_that_a_force_takes_away() {
        let held: Bond = |step| {
            let (energy, slope) = pulled(step, -0.3, -0.12);
            (energy + 0.3 * step.powi(4), slope + 1.2 * step.powi(3))
        };
        let falling: Bond = |step| pulled(step, -0.3, -0.12);
        let row = |bond, engines| pyramid_with([LIGHT; 3], bond, engines).thermal_row(1e3, 1e-4);
        let warned = row(held, true);
        assert_eq!(warned.status, "approximate", "{:?}", warned.refusal);
        assert_eq!(warned.ln_rate_error, None);
        assert!(warned.warning.unwrap().contains("can come back"));
        let of_files = |bond| {
            with_level_below(pyramid_with([LIGHT; 3], bond, false), 0.0).thermal_row(1e3, 1e-4)
        };
        // The product turns on the line to the hop, so nothing checks the instanton of engines.
        for (row, status) in [
            (of_files(held), "ok"),
            (of_files(falling), "ok"),
            (row(falling, true), "approximate"),
        ] {
            assert_eq!(row.status, status, "{:?} {:?}", row.refusal, row.warning);
            assert!(row.ln_rate_error.is_some());
            assert!(!warns_of_a_return(&row.warning.unwrap_or_default()));
        }
    }

    /// The path of an inverted molecule has a negative time on the product, so the correlation
    /// function is smallest outside the times of the normal regime.
    #[test]
    fn a_bend_without_a_force_does_not_hide_the_return_of_an_inverted_molecule() {
        let bond: Bond = |step| pulled(step, 0.3, 0.3);
        for engines in [false, true] {
            let mut molecule = pyramid([LIGHT; 3], true);
            let product = RefCell::new(RgpotGate::new(bent_product(bond, 0.0, 0.05)));
            molecule.crossed[1] = State::of_engine(&product, &molecule.crossing).unwrap();
            if engines {
                molecule.engines.as_mut().unwrap().states[1] = product;
            } else {
                molecule.engines = None;
            }
            let row = molecule.thermal_row(1_000.0, 1e-4);
            assert!(row.product_time_fraction.unwrap() < 0.0);
            assert_eq!(row.status, "approximate", "{:?}", row.warning);
            let warning = row.warning.unwrap();
            assert!(warning.contains("can come back"));
            assert!(!warning.contains("have no path"), "{warning}");
        }
    }

    /// The third atom is close to the second one and not to the first.
    #[test]
    fn the_longest_link_is_the_one_that_holds_the_parts_together() {
        let row = |places: [f64; 4]| places.map(|z| [0.0, 0.0, z]).concat();
        assert_eq!(longest_link(&row([0.0, 5.0, 2.0, 6.5])), 3.0);
        assert_eq!(longest_link(&row([0.0, 1.0, 9.0, 8.0])), 7.0);
        assert_eq!(longest_link(&[0.0; 3]), 0.0);
    }

    /// A bent molecule `A B B` with bonds to `A` in the inverted regime. The product bends down by
    /// `bend` where one of them gets longer and the other shorter, and a `wall` holds it or not.
    fn bent_molecule(bend: f64, wall: f64) -> Molecule {
        springs_between(
            ("O", 15.994_915),
            [[0.5, 1.82, 0.1361, 2.9814], [0.4312, 1.7906, 0.162, 3.0857]],
            [-0.0033, bend, wall],
            [1.835_201_515_812, 2.888_751_649_319],
        )
    }

    /// Springs of the reactant and the product with the constant and the length of both bonds to
    /// the first atom, and of the distance between the other two. The product has an energy, a bend
    /// and a wall. The crossing point has the length of the bonds and the distance.
    fn springs_between(
        (element, mass): (&str, f64),
        [reactant, product]: [[f64; 4]; 2],
        own: [f64; 3],
        crossing: [f64; 2],
    ) -> Molecule {
        let surface = |[k, rest, across, apart]: [f64; 4], [zero, bend, wall]: [f64; 3]| {
            move |x: &[f64]| {
                let (mut energy, mut gradient) = (zero, vec![0.0; 9]);
                let pairs = [(0, 1), (0, 2), (1, 2)];
                let ways = pairs.map(|(i, j)| [0, 1, 2].map(|c| x[3 * j + c] - x[3 * i + c]));
                let lengths = ways.map(|way| blue_norm2(&way));
                let change = lengths[0] - lengths[1];
                energy += bend * change.powi(2) + wall * change.powi(4);
                let uneven = 2.0 * bend * change + 4.0 * wall * change.powi(3);
                let springs = [
                    pulled(lengths[0] - rest, k, 0.0),
                    pulled(lengths[1] - rest, k, 0.0),
                    pulled(lengths[2] - apart, across, 0.0),
                ];
                for (pair, (own, slope)) in springs.into_iter().enumerate() {
                    energy += own;
                    let slope = slope + [uneven, -uneven, 0.0][pair];
                    let (i, j) = pairs[pair];
                    for (c, way) in ways[pair].iter().enumerate() {
                        gradient[3 * j + c] += slope * way / lengths[pair];
                        gradient[3 * i + c] -= slope * way / lengths[pair];
                    }
                }
                (energy, gradient)
            }
        };
        let engine = |springs: [f64; 4], own: [f64; 3]| {
            let surface = surface(springs, own);
            let called: EngineEval = Box::new(move |x: &[f64]| Ok(surface(x)));
            RefCell::new(RgpotGate::new(called))
        };
        let states = [engine(reactant, [0.0; 3]), engine(product, own)];
        let place = |bond: f64, apart: f64| {
            let high = (bond * bond - 0.25 * apart * apart).sqrt();
            vec![
                0.0,
                0.0,
                0.0,
                0.5 * apart,
                0.0,
                high,
                -0.5 * apart,
                0.0,
                high,
            ]
        };
        let elements: Vec<String> = [element, "H", "H"].map(String::from).to_vec();
        let minimum = place(reactant[1], reactant[3]);
        let crossing = place(crossing[0], crossing[1]);
        let at_minimum = State::of_engine(&states[0], &minimum).unwrap();
        let at_crossing =
            [0, 1].map(|state: usize| State::of_engine(&states[state], &crossing).unwrap());
        Molecule::new(
            &[mass, LIGHT, LIGHT],
            (elements.clone(), minimum, at_minimum),
            (elements, crossing, at_crossing),
            Some(Engines::new(states, 0.0, 0)),
        )
        .unwrap()
    }

    /// Only a downward bend that is held further out keeps an inverted molecule on its instanton.
    #[test]
    fn an_inverted_product_held_beyond_a_bend_has_no_integral_over_real_time() {
        let has_integral = |bend: f64, wall: f64| {
            let molecule = bent_molecule(bend, wall);
            let channels = molecule.channels(Rotation::Without).unwrap();
            molecule.has_time_integral(&channels, &mut Cost::default())
        };
        assert!(!has_integral(-0.1226, 0.1822));
        assert!(has_integral(-0.1226, 0.0), "it falls apart");
        assert!(has_integral(0.05, 0.1822), "it bends up");

        let row = bent_molecule(-0.1226, 0.1822).thermal_row(1_000.0, 1e-4);
        assert!(row.time_integral.is_none() && row.target_met.is_none());
        let warning = row.warning.unwrap_or_default();
        assert!(!warning.contains("over real time"), "{warning}");
        assert!(row.rate_per_s.is_some() || row.refusal.is_some());
    }

    /// The product is held beyond one bend without a force and has a second one with a force. No
    /// other way to the rate takes such a molecule, so it must not be left out. The integral has
    /// the first pass only, and the exact rate is 0.37 to 0.60 lower in its logarithm.
    #[test]
    fn an_inverted_product_with_a_force_along_a_bend_has_an_integral_over_real_time() {
        let from_angstrom = |x: f64, z: f64| {
            let [x, z] = [x, z].map(|part| part * BOHR_PER_ANGSTROM);
            [(x * x + z * z).sqrt(), 2.0 * x]
        };
        let molecule = springs_between(
            ("N", 14.003_074),
            [[0.3, 1.9, 0.06, 3.0], [0.3, 2.05, 0.06, 3.1]],
            [-0.014, -0.08, 0.08],
            from_angstrom(0.780_724_038_610, 0.569_409_894_711),
        );
        let channels = molecule.channels(Rotation::Without).unwrap();
        let modes = channels[0].internal[1].curvatures_and_slopes().unwrap();
        let downward: Vec<bool> = modes
            .into_iter()
            .filter(|[curvature, _]| *curvature < 0.0)
            .map(|[curvature, slope]| slope.powi(2) > (-curvature).powf(1.5))
            .collect();
        assert!(downward.contains(&true) && downward.contains(&false));
        let masses = coordinate_masses(&molecule.masses_amu);
        let engines = molecule.engines.as_ref().unwrap();
        let mut cost = Cost::default();
        assert!(engines.product_holds(&molecule.crossing, &masses, &mut cost));

        assert!(!channels[0].is_held_beyond_a_bend(&mut cost));
        assert!(molecule.has_time_integral(&channels, &mut cost));

        let row = molecule.thermal_row(1_000.0, 10.0 * INVERSE_CM);
        assert!(row.time_integral.is_some() && row.rate_per_s.is_some());
        assert_eq!((row.status, row.target_met), ("approximate", Some(false)));
        // The bar is that of the first pass.
        assert!(row.ln_rate_error.unwrap() < 0.6, "{:?}", row.ln_rate_error);
        let warning = row.warning.unwrap();
        assert!(warns_of_a_return(&warning), "{warning}");
        assert!(warning.contains("for the first pass only"), "{warning}");
    }

    /// The saddle falls apart on one side and has a well on the other. The sign of a vibration
    /// is arbitrary, so one of the two mirror images starts on the wrong side.
    #[test]
    fn a_product_that_holds_together_on_one_side_of_its_saddle_holds() {
        let masses = coordinate_masses(&[14.003_074, LIGHT, LIGHT, LIGHT]);
        let crossing = shipped("reactant").coordinates_bohr;
        let holds = |tilt: f64| {
            let bond: Bond = |step| pulled(step, 0.3, -0.12);
            let states =
                [0.0, tilt].map(|tilt| RefCell::new(RgpotGate::new(bent_product(bond, tilt, 0.0))));
            Engines::new(states, 0.0, 0).product_holds(&crossing, &masses, &mut Cost::default())
        };
        assert_eq!([0.1, -0.1, 0.0].map(holds), [true, true, false]);
    }

    /// Next to the minimum a step gains less than the noise of these energies, so the minimiser
    /// stands still above its tolerance.
    #[test]
    fn a_product_with_noisy_energies_holds() {
        let masses = coordinate_masses(&[14.003_074, LIGHT, LIGHT, LIGHT]);
        let crossing = shipped("reactant").coordinates_bohr;
        let noisy = |wall: f64| -> EngineEval {
            let bond: Bond = |step| pulled(step, 0.3, -0.12);
            let mut exact = bent_product(bond, 0.0, wall);
            Box::new(move |x: &[f64]| {
                let (energy, gradient) = exact(x)?;
                let noise = 1e-6 * (1e9 * blue_norm2(x)).sin();
                Ok((energy + noise, gradient))
            })
        };
        let motion = ExternalMotion::Molecule { linear: false };
        let mut beside = crossing.clone();
        beside[6] += 0.1;
        let (_, _, converged) =
            relax_downhill(RgpotGate::new(noisy(0.3)), &beside, motion).unwrap();
        assert!(!converged);

        let holds = |wall: f64| {
            let states = [(); 2].map(|()| RefCell::new(RgpotGate::new(noisy(wall))));
            Engines::new(states, 0.0, 0).product_holds(&crossing, &masses, &mut Cost::default())
        };
        assert_eq!([0.3, 0.0].map(holds), [true, false]);
    }

    /// Three atoms in a row. The middle one sits between two wells, and the row stays straight
    /// on the way into either of them.
    #[test]
    fn a_linear_product_that_stays_linear_holds() {
        let row = |x: &[f64]| {
            let (mut energy, mut gradient) = (0.0, vec![0.0; 9]);
            let apart = |i: usize, j: usize| [0, 1, 2].map(|k| x[3 * j + k] - x[3 * i + k]);
            let pairs = [(0, 1), (1, 2), (0, 2)];
            let lengths = pairs.map(|(i, j)| blue_norm2(&apart(i, j)));
            let (shift, sum) = (lengths[0] - lengths[1], lengths[0] + lengths[1]);
            energy += -0.05 * shift.powi(2) + 0.2 * shift.powi(4);
            energy += 0.15 * (sum - 4.0).powi(2) + 0.3 * (sum - lengths[2]);
            let along = -0.1 * shift + 0.8 * shift.powi(3);
            let stretch = 0.3 * (sum - 4.0) + 0.3;
            for ((i, j), (length, slope)) in pairs.into_iter().zip(lengths.into_iter().zip([
                stretch + along,
                stretch - along,
                -0.3,
            ])) {
                for (k, part) in apart(i, j).into_iter().enumerate() {
                    gradient[3 * j + k] += slope * part / length;
                    gradient[3 * i + k] -= slope * part / length;
                }
            }
            Ok((energy, gradient))
        };
        let states = [(); 2].map(|()| {
            let surface: EngineEval = Box::new(row);
            RefCell::new(RgpotGate::new(surface))
        });
        let masses = coordinate_masses(&[15.994_915, LIGHT, 15.994_915]);
        let crossing = [0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0];
        let engines = Engines::new(states, 0.0, 0);
        assert!(engines.product_holds(&crossing, &masses, &mut Cost::default()));
    }

    /// Three atoms in a row with springs on both bonds and a push between the outer atoms. The
    /// calls along their bends come before the first row, and the record has them.
    #[test]
    fn the_calls_along_the_bends_are_counted() {
        let engine = |lengths: [f64; 2], energy: f64| -> RefCell<EngineGate> {
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                let (mut sum, mut gradient) = (energy, vec![0.0; 9]);
                let pairs = [(0, 1), (1, 2), (0, 2)];
                for ((i, j), at) in pairs.into_iter().zip(0..) {
                    let apart = [0, 1, 2].map(|k| x[3 * j + k] - x[3 * i + k]);
                    let length = blue_norm2(&apart);
                    let step = lengths.get(at).map(|rest| length - rest);
                    let slope = step.map_or(-0.01, |step| 0.5 * step);
                    sum += step.map_or(-0.01 * length, |step| 0.25 * step * step);
                    for (k, part) in apart.into_iter().enumerate() {
                        gradient[3 * j + k] += slope * part / length;
                        gradient[3 * i + k] -= slope * part / length;
                    }
                }
                Ok((sum, gradient))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let states = [engine([2.08, 2.28], 0.0), engine([2.48, 2.08], -0.01)];
        let place = |first: f64, both: f64| vec![0.0, 0.0, 0.0, 0.0, 0.0, first, 0.0, 0.0, both];
        let elements = || ["O", "C", "S"].map(String::from).to_vec();
        let [bottom, middle] = [place(2.1, 4.4), place(2.25, 4.48)];
        let minimum = (
            elements(),
            bottom.clone(),
            State::of_engine(&states[0], &bottom).unwrap(),
        );
        let crossed = [0, 1].map(|state| State::of_engine(&states[state], &middle).unwrap());
        let engines = Engines::new(states, 0.0, 5);
        let before = engines.calls();
        let crossing = (elements(), middle, crossed);
        let masses = [1599.49, 1200.0, 3197.207];
        let molecule = Molecule::new(&masses, minimum, crossing, Some(engines)).unwrap();
        let along = molecule.engine_calls().unwrap() - before;
        assert!((3..=15).contains(&along), "{along}");
        assert_eq!(molecule.summary().engine_calls, Some(5 + along));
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
        // The exact ratios are from an independent program.
        for ((_, ratio), exact) in parts.iter().zip([0.9276, 0.8853]) {
            assert!((ratio - exact).abs() < 1e-3, "{parts:?}");
        }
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

    /// The integral over a bend knows what the ratio is for heavy atoms, and the rest of it stays in
    /// the error.
    #[test]
    fn the_ratio_of_heavy_atoms_is_that_of_the_molecule_with_heavy_masses() {
        let beta = 1.0 / (KB_HARTREE * 300.0);
        let falling: Bond = |step| pulled(step, -0.1, -0.05);
        let light = pyramid_with([HEAVY, LIGHT, LIGHT], falling, false);
        let masses: Vec<f64> = light.masses_amu.iter().map(|mass| HEAVIER * mass).collect();
        let elements = || light.elements.clone();
        let minimum = State::of_point(shipped("minimum"));
        let heavy = Molecule::new(
            &masses,
            (elements(), light.minimum.clone(), minimum),
            (elements(), light.crossing.clone(), light.crossed.clone()),
            None,
        )
        .unwrap();
        let [light, heavy] = [&light, &heavy].map(|of| of.channels(Rotation::Without).unwrap());
        assert_eq!((light.len(), heavy.len()), (2, 2));
        for (light, heavy) in light.iter().zip(&heavy) {
            let own = |channel: &Channel| {
                let check = channel.quadratic_check(beta, &mut Cost::default()).unwrap();
                check.log_ratio_to_exact().unwrap()
            };
            let limit = light.log_ratio_of_heavy_atoms(beta).unwrap();
            let expected = own(heavy);
            assert!((limit - expected).abs() < 1e-6, "{limit} {expected}");
            assert!((limit - own(light)).abs() > 0.01, "{limit}");
        }
    }

    /// The product bends down along the bond that breaks. Its quadratic surface therefore falls
    /// on the side of the reactant too and crosses it a second time, close to its minimum. The
    /// first engine does the same, and the product of the second one goes up there.
    #[test]
    fn a_second_crossing_is_the_error_of_a_rate_where_the_molecule_has_it() {
        let falling: Bond = |step| pulled(step, -0.3, -0.05);
        let closed: Bond = |step| {
            let (energy, slope) = pulled(step.max(-0.1), -0.3, -0.05);
            (energy + slope * (step + 0.1).min(0.0), slope)
        };
        let molecules =
            [(falling, false), (falling, true), (closed, true)].map(|(bond, engines)| {
                let molecule = pyramid_with([LIGHT; 3], bond, engines);
                match engines {
                    true => molecule,
                    false => with_level_below(molecule, 0.0),
                }
            });
        let rows = molecules.each_ref().map(|own| own.thermal_row(600.0, 1e-4));
        for row in &rows {
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            assert_eq!(row.harmonic_ratio_to_exact, None);
            assert_eq!(row.correlation_return, None);
        }
        let [quadratic, second, only] = rows;
        // The line to the hop has no exact rate for an engine with a second crossing on it.
        for (row, without_line) in [(&quadratic, 0.0), (&second, 0.3)] {
            let warning = row.warning.as_ref().unwrap();
            assert!(warning.contains("have a second crossing"), "{warning}");
            assert!(warning.contains("kcal/mol lower"), "{warning}");
            assert!(!warning.contains("was not checked whether"), "{warning}");
            let printed = ratio_of_an_error(row.ln_rate_error.unwrap() - without_line);
            assert!(warning.contains(&printed), "{printed}: {warning}");
        }
        assert_eq!(only.ln_rate_error, None);
        let warning = only.warning.unwrap();
        assert!(warning.contains("engines do not have"), "{warning}");
        assert!(!warning.contains("10^"), "{warning}");
        let [second, only] = [second.ln_rate, only.ln_rate].map(Option::unwrap);
        assert!((second - only).abs() < 1e-3, "{second} {only}");

        let [quadratic, _, only] = molecules.map(|own| own.energy_row(5.0, None, 1e-4));
        assert_eq!([quadratic.status, only.status], ["approximate"; 2]);
        assert!(
            quadratic.ln_error.unwrap() > 3.0,
            "{:?}",
            quadratic.ln_error
        );
        let ratio = quadratic.energy_average.unwrap().ratios_to_exact[0].unwrap();
        let printed = format!("10^{:.1} times", -ratio.log10());
        let warning = quadratic.warning.unwrap();
        assert!(warning.contains(&printed), "{printed}: {warning}");
        assert_eq!(only.ln_error, None);
        let warning = only.warning.unwrap();
        assert!(warning.contains("engines do not have"), "{warning}");
    }

    /// Five atoms whose harmonic surfaces cross a second time.
    fn two_crossings() -> Molecule {
        five_atoms("two_crossings", 7.553_048_607_927_789)
    }

    /// The molecule of three files whose names start with `name`.
    fn five_atoms(name: &str, height_kcal_mol: f64) -> Molecule {
        let height = height_kcal_mol * KCAL_MOL;
        let [minimum, reactant, product] =
            [("minimum", 0.0), ("reactant", height), ("product", height)].map(|(state, energy)| {
                let file = format!("testdata/{name}_{state}.json");
                let file = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
                let mut point = SurfacePoint::read(&file).unwrap();
                point.energy_hartree = energy;
                point
            });
        let place = |point: &SurfacePoint| (point.elements.clone(), point.coordinates_bohr.clone());
        let [(atoms, well), (same, crossing)] = [&minimum, &reactant].map(place);
        Molecule::new(
            &[12.0, 13.0, 14.0, 16.0, 19.0],
            (atoms, well, State::of_point(minimum)),
            (same, crossing, [reactant, product].map(State::of_point)),
            None,
        )
        .unwrap()
    }

    /// Surfaces with one crossing have no second one, wherever a search for its path starts.
    #[test]
    fn a_search_from_far_away_that_finds_the_path_has_not_left_it() {
        let molecule = soft_product();
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = 1.0 / (KB_HARTREE * 1_000.0);
        let Ok(path) = instanton(channel, beta, 2e-5) else {
            panic!("no path")
        };
        let [mut start, _] = channel.first_starts(beta);
        start.hop[0] += 1.0;
        assert!(!channel.is_at_second_crossing(&path, &start, beta));
    }

    /// Below 12.5 K the search goes from the crossing point to the second crossing. The expected
    /// path is that of a separate program with up to 2816 beads, followed from 100 K. It ends
    /// at 12.2 K, where the second derivative of the action by the time vanishes.
    #[test]
    fn a_path_is_followed_past_a_second_crossing_until_it_ends() {
        let molecule = two_crossings();
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let beta = |kelvin: f64| 1.0 / (KB_HARTREE * kelvin);
        let Ok(found) = instanton(channel, beta(12.4), 2e-5) else {
            panic!("no path at 12.4 K")
        };
        let action = found.orbit.action();
        assert!((action - 41.6398).abs() < 1e-3, "{action}");
        let met = [12.4, 12.7].map(|kelvin| channel.met(beta(kelvin)));
        assert_eq!(met, [Some(OTHER_CROSSING), None]);
        // From a warm path the way down is short. Its end is that of the path on a second mesh too,
        // and then no finer one is tried.
        let (cold, warm) = (beta(11.8), channel.last.borrow().clone().unwrap());
        let end = None;
        *channel.strayed.borrow_mut() = Some(Strayed {
            beta: cold,
            warm,
            end,
        });
        for settled in [false, true] {
            let refusal = channel.path(cold, 2e-5, &channel.options(cold));
            let reason = refusal.map(|path| path.orbit.action()).unwrap_err();
            let reason = reason.to_string();
            assert!(reason.contains("went to the second crossing"), "{reason}");
            assert_eq!(channel.is_settled(cold), settled);
        }

        // Engines follow it to the same path as files.
        let molecule = turning_engines(two_crossings());
        let engines = &molecule.channels(Rotation::Without).unwrap()[0];
        let (cold, warm) = (beta(13.5), beta(15.0));
        let found = instanton(channel, warm, 2e-5).ok().unwrap();
        let warm = (warm, Start::of_path(&found, warm));
        let follow = |channel: &Channel| {
            *channel.last.borrow_mut() = Some(warm.clone());
            let (beta, warm, end) = (cold, warm.clone(), None);
            *channel.strayed.borrow_mut() = Some(Strayed { beta, warm, end });
            let path = channel.path(cold, 2e-5, &channel.options(cold));
            path.map(|path| path.orbit.action())
        };
        let [files, own] = [channel, engines].map(|channel| follow(channel).unwrap());
        assert!((files - own).abs() < 1e-3, "{files} {own}");
        // The row had a path. Without calls left there is no finer mesh.
        let row = engines.row.get().unwrap();
        assert!(row.most.unwrap()[0] >= row.before[0] + 300_000);
        let most = Some(row.before);
        engines.row.set(Some(RowCalls { most, ..row }));
        let reason = follow(engines).unwrap_err().to_string();
        assert!(reason.contains("did not find it again"), "{reason}");
        assert!(engines.is_settled(cold));

        // They do not take the path at the second crossing. The files give it as a start, because a
        // search that has to stay next to the second crossing does.
        let cold = beta(12.3);
        let correlation = channel.correlation(cold).unwrap();
        let second = correlation.convergent_path().unwrap();
        let second = channel.placed(Start::of_harmonic(&correlation, &second));
        let near = channel.harmonic_start(cold).unwrap().0;
        let options = channel.options(cold);
        let other = channel.search(
            [second, near.clone()],
            cold,
            2e-5,
            &options,
            Effort::Everything,
        );
        let other = Start::of_path(&other.unwrap(), cold);
        engines.row.set(None);
        let refusal = engines.search(
            [near, other],
            cold,
            2e-5,
            &engines.options(cold),
            Effort::Everything,
        );
        let reason = refusal.map(|path| path.orbit.action()).unwrap_err();
        assert!(is_of_other_crossing(&reason), "{reason}");
    }

    /// The path of the crossing point ends at 159.5 K. Below that temperature there is another one,
    /// which goes to the second crossing when it gets warmer. The search for the temperature of the
    /// higher energy took some rates from each path and did not end. At the lower one the instanton
    /// of the comparison did so, which gave an error of 7.9. The expected rates are those of the
    /// integral over the time in a separate program, averaged over `k_B T`.
    #[test]
    fn a_rate_at_an_energy_takes_one_of_two_paths() {
        let molecule = five_atoms("two_paths", 5.821_726_411_033_124);
        let energies = [(2.85, None), (3.0, None)];
        let rows = molecule.energy_rows(energies, 5.0 * crate::golden_workflow::INVERSE_CM);
        // At the lower energy both paths are close, so only its rate is checked.
        let kelvin = rows[1].stationary_temperature_k.unwrap();
        assert!((kelvin - 193.4).abs() < 0.5, "{kelvin}");
        for (row, exact) in rows.iter().zip([12.166, 12.363]) {
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            let distance = (exact - ln_certified(row.rate_per_s.unwrap())).abs();
            let error = row.ln_error.unwrap();
            assert!(distance < error && error < 1.0, "{distance} {error}");
        }
    }

    /// Three atoms whose harmonic surfaces cross again where the energy is lower, with masses that
    /// are `heavier` than 13.129, 1.014 and 8.358 u.
    fn with_an_ending_path(heavier: f64) -> Molecule {
        let [minimum, reactant, product] = ["minimum", "reactant", "product"].map(|state| {
            let file = format!("testdata/ending_path_{state}.json");
            let file = Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
            SurfacePoint::read(&file).unwrap()
        });
        let place = |point: &SurfacePoint| (point.elements.clone(), point.coordinates_bohr.clone());
        let [(atoms, well), (same, crossing)] = [&minimum, &reactant].map(place);
        Molecule::new(
            &[13.129, 1.014, 8.358].map(|mass| mass * heavier),
            (atoms, well, State::of_point(minimum)),
            (same, crossing, [reactant, product].map(State::of_point)),
            None,
        )
        .unwrap()
    }

    /// The exact rates are those of the levels of both surfaces in a separate program without
    /// rotation, times the ratio of the moments of inertia.
    #[test]
    fn a_row_below_the_end_of_its_path_has_an_estimate_that_holds_the_exact_rate() {
        let molecule = with_an_ending_path(8.0);
        for (kelvin, exact) in [(276.0, 22.773), (441.0, 23.103)] {
            let row = molecule.thermal_row(kelvin, 1e-4);
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            let (rate, error) = (row.ln_rate.unwrap(), row.ln_rate_error.unwrap());
            assert!((rate - exact).abs() < 1.0, "{rate} {exact}");
            let classical = ln_certified(row.classical_rate_per_s.unwrap());
            assert!((classical - exact).abs() > 1.5, "{classical} {exact}");
            assert!(error > rate - classical, "{error}");
            assert_eq!([row.action, row.product_time_fraction], [None; 2]);
            let warning = row.warning.unwrap();
            assert!(warning.contains("only above 548"), "{warning}");
            assert!(warning.contains("not a strict bound"), "{warning}");
            assert!(
                warning.contains("error has the whole difference"),
                "{warning}"
            );
        }
        // The rows before it do not change a row.
        let after = molecule.thermal_row(276.0, 1e-4);
        let alone = with_an_ending_path(8.0).thermal_row(276.0, 1e-4);
        assert_eq!(after.ln_rate, alone.ln_rate);
        assert_eq!(after.ln_rate_error, alone.ln_rate_error);
    }

    /// Masses this large leave the classical rate. The integral over the time belongs to the second
    /// crossing, which the molecule does not have.
    #[test]
    fn a_crossing_of_the_harmonic_surfaces_alone_does_not_decide_the_rate() {
        let row = with_an_ending_path(1e6).thermal_row(50.0, 1e-4);
        assert_eq!(row.status, "approximate", "{:?}", row.refusal);
        let (rate, error) = (row.ln_rate.unwrap(), row.ln_rate_error.unwrap());
        let exact = ln_certified(row.classical_rate_per_s.unwrap());
        assert!((rate - exact).abs() < 0.01, "{rate} {exact}");
        assert!((0.01..0.2).contains(&error), "{error}");
        assert!(row.action.is_some());
        let warning = row.warning.unwrap();
        assert!(warning.contains("converges on another path"), "{warning}");
    }

    /// The transform has its stationary temperature where the harmonic surfaces have none.
    #[test]
    fn a_row_from_files_is_its_own_instanton_where_the_harmonic_one_is_not_found() {
        let coupling = 1e-4;
        let compared = |engines: bool, shift: f64, coupling_there: f64| {
            let molecule = pyramid([LIGHT, HEAVY, HEAVY], engines);
            let channels = molecule.channels(Rotation::Without).unwrap();
            let channel = &channels[0];
            let energy = 5.0 * KCAL_MOL + 0.5 * exact_sum_f64(&molecule.frequencies);
            let start = channel.start_beta(energy).unwrap();
            let mut found = flux(channel, energy, start, coupling, &mut Cost::default()).unwrap();
            let near = channel.log_exact_over_instanton(&found, energy, coupling);
            assert!(near.is_ok(), "{near:?}");
            let cold = 2.0 * found.at.beta;
            found.at = inverse_laplace_at(energy, cold, &mut |beta| {
                Ok(ThermalLog {
                    log: shift - energy * beta + 50.0 * (beta / cold - 1.0).powi(2),
                    error: 0.0,
                })
            })
            .unwrap();
            let averages = channel.log_exact_over_instanton(&found, energy, coupling_there);
            averages.map(|found| found[0].own().unwrap())
        };
        let [one, higher, stronger] = [(0.0, 1.0), (1.0, 1.0), (0.0, 2.0)]
            .map(|(shift, times)| compared(false, shift, times * coupling).unwrap());
        assert!((one - higher - 1.0).abs() < 1e-9, "{one} {higher}");
        let expected = 2.0 * ln_certified(2.0);
        assert!((stronger - one - expected).abs() < 1e-9, "{one} {stronger}");
        let refusal = compared(true, 0.0, coupling).unwrap_err();
        assert!(refusal.contains("no stationary temperature"), "{refusal}");
    }

    /// The integral at the temperature of the path is not the one of a row at an energy.
    #[test]
    fn a_row_at_an_energy_gives_no_factor_of_a_temperature() {
        let row = pyramid([LIGHT, HEAVY, HEAVY], false).energy_row(3.0, None, 1e-4);
        assert_ne!(row.status, "refused", "{:?}", row.refusal);
        assert_eq!(row.time_integral_factor, None);
        let warning = row.warning.unwrap();
        assert!(!warning.contains("times the integral"), "{warning}");
        assert!(warning.contains("not known in full"), "{warning}");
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
            let warning = molecule.thermal_row(8_000.0, 1e-4).warning;
            (count, warning.filter(|text| text.contains("minimum")))
        };
        assert_eq!(row(0.0), (3, None));
        let (count, warning) = row(0.05);
        let warning = warning.unwrap();
        assert_eq!(count, 3);
        assert!(warning.contains("an image of the minimum is"), "{warning}");
        assert!(warning.contains("up to 3 times too large"), "{warning}");
        assert_eq!(row(0.1), (1, None));
    }

    /// The deuterium atom is on the long bond, so only the crossing where it leaves is certain. The
    /// light atoms are faster: the rate falls by more than the count.
    #[test]
    fn the_warning_of_a_minimum_in_doubt_has_the_rates_of_the_isotopes() {
        let mut minimum = shipped("minimum");
        minimum.coordinates_bohr[3] += 0.05;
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
        let masses = [14.003_074, HEAVY, LIGHT, LIGHT];
        let molecule = Molecule::new(&masses, at_minimum, at_crossing, None).unwrap();
        let counts: Vec<_> = (molecule.crossings.kinds.iter())
            .map(|kind| (kind.masses[1], kind.count, kind.certain))
            .collect();
        assert_eq!(counts, [(HEAVY, 1, 1), (LIGHT, 2, 0)]);
        let row = molecule.thermal_row(600.0, 1e-4);
        let certain = row.channels.unwrap()[0].rate_per_s.unwrap();
        let excess = row.rate_per_s.unwrap() / certain;
        assert!(excess > 3.1, "{excess}");
        let warning = row.warning.unwrap();
        let (_, factor) = warning
            .split_once("not symmetric, the rate is up to ")
            .unwrap();
        let factor: f64 = factor.split_once(' ').unwrap().0.parse().unwrap();
        assert!(
            (0.0..=0.1).contains(&(factor - excess)),
            "{warning} {excess}"
        );
    }

    /// One bond is stretched in the structure of the file, in the minimum of its harmonic surface
    /// 0.8 kcal/mol below it, or in both.
    #[test]
    fn a_structure_beside_its_minimum_has_the_crossings_of_the_more_symmetric_one() {
        let row = |structure: f64, bottom: f64| {
            let mut minimum = shipped("minimum");
            let mut step = vec![0.0; 12];
            step[3] = structure - bottom;
            let rows = minimum.hessian_hartree_bohr2.chunks_exact(12);
            minimum.gradient_hartree_bohr = rows.map(|row| exact_dot_f64(row, &step)).collect();
            minimum.coordinates_bohr[3] += structure;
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
            let warning = molecule.thermal_row(8_000.0, 1e-4).warning;
            (count, warning.unwrap_or_default())
        };
        for (structure, bottom, crossings) in [(0.088, 0.0, 3), (0.088, 0.088, 1)] {
            let (count, warning) = row(structure, bottom);
            assert_eq!(count, crossings);
            assert!(!warning.contains("not symmetric"), "{warning}");
        }
        let (count, warning) = row(0.0, 0.088);
        assert_eq!(count, 3);
        assert!(warning.contains("harmonic surface is not"), "{warning}");
        assert!(warning.contains("up to 3 times too large"), "{warning}");
    }

    fn solved_with_rate_one(channel: &Channel<'_>, beta: f64) -> Solved {
        let path = instanton(channel, beta, 1e-4).unwrap();
        Solved {
            log: 0.0,
            error: None,
            noise: None,
            beta,
            next_order: None,
            remainder: 0.0,
            measured: None,
            certain: None,
            widths: None,
            log_time_factor: None,
            passages: Passages::Averaged,
            near_line: NearLine::default(),
            fourth_orders: FourthOrders::default(),
            seam: None,
            without_integral: None,
            miss: None,
            in_bends: 0.0,
            check: channel.check(&path, beta, &mut Cost::default()),
            excess: Excess::Small(0.0),
            path,
            line: None,
            without_line: None,
            beside: [0.0; 2],
            opposite: None,
        }
    }

    /// The warnings of a row follow whether it has an error.
    #[test]
    fn a_crossing_with_an_unknown_width_has_no_error_of_its_own() {
        let molecule = pyramid([LIGHT; 3], false);
        let beta = 1.0 / (KB_HARTREE * 8_000.0);
        let channel = &molecule.channels(Rotation::Without).unwrap()[0];
        let errors = [None, Some(SeamWidth::unknown())].map(|seam| {
            let solved = Solved {
                error: Some(0.1),
                seam,
                ..solved_with_rate_one(channel, beta)
            };
            let solved = Ok(vec![Ok(solved)]);
            let error = molecule.records(&solved, |own| own.log)[0].ln_error;
            let total = molecule.total(&solved).unwrap();
            let warning = molecule.warning(&solved, &total, error.is_some());
            (error, warning.unwrap_or_default())
        });
        let [(known, _), (unknown, warning)] = errors;
        assert!(known.is_some());
        assert_eq!(unknown, None);
        assert!(warning.contains("and the row has no error"), "{warning}");
        assert!(!warning.contains("its error"), "{warning}");

        let row = two_crossings().thermal_row(500.0, 1e-4);
        assert!(row.ln_rate_error.is_some(), "{:?}", row.refusal);
        let warning = row.warning.unwrap();
        assert!(warning.contains("swings far along the seam"), "{warning}");
        assert!(warning.contains("off by more than its error"), "{warning}");
        assert!(!warning.contains("the row has no error"), "{warning}");
        let ended = WithoutIntegral::Ended {
            raised: 2.0,
            quantum: 1.0,
            coldest: beta,
            share: 0.1,
        };
        for open in [ended, WithoutIntegral::Instanton(1.0)] {
            let [with, without] = [true, false].map(|has_error| open.warning(has_error));
            assert!(with.contains("The error has the whole"), "{with}");
            assert!(without.contains("The row has no error"), "{without}");
            assert!(!without.contains("whole difference"), "{without}");
        }
    }

    /// The deuterium crosses at one place and the light hydrogens at two, all with the same rate.
    /// Exact rates of 4 and twice 1/4 of it add up to 1.5 times the sum of the three.
    #[test]
    fn the_exact_rates_of_two_kinds_of_crossing_add_up() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let ratios = [[4.0_f64, 1.0], [0.25, 1.0]];
        let solved = channels.iter().zip(ratios).map(|(channel, ratios)| {
            let rate = ratios.map(|ratio| Average([Some(ratio.ln()); WINDOWS.len()]));
            let rate = rate.to_vec();
            let (flux, rest) = (rate.clone(), 0.0);
            let measured = Some(Ok(Measured { flux, rate, rest }));
            Ok(Solved {
                measured,
                ..solved_with_rate_one(channel, beta)
            })
        });
        let total = molecule.total(&Ok(solved.collect())).unwrap();
        let rate = total.measured.unwrap().rate;
        assert_eq!(rate.len(), 2);
        for (average, sum) in rate.iter().zip([1.5_f64, 1.0]) {
            let is_sum = |log: &Option<f64>| log.is_some_and(|log| (log - sum.ln()).abs() < 1e-12);
            assert!(average.0.iter().all(is_sum), "{rate:?}");
        }
    }

    /// The deuterium has an exact rate of 4 times its instanton, which is 2 times the sum when the
    /// light hydrogens count with their instantons.
    #[test]
    fn a_kind_of_crossing_without_an_exact_rate_leaves_the_distance_of_the_others() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let rows = |estimate: Option<f64>| {
            let rate = vec![Average([Some(4.0_f64.ln()); WINDOWS.len()])];
            let (flux, rest) = (rate.clone(), 0.1);
            let measured = [
                Ok(Measured { flux, rate, rest }),
                Err("it takes too many times".to_string()),
            ];
            let solved = channels.iter().zip(measured).map(|(channel, measured)| {
                Ok(Solved {
                    measured: Some(measured),
                    error: estimate,
                    ..solved_with_rate_one(channel, beta)
                })
            });
            let total = molecule.total(&Ok(solved.collect())).unwrap();
            total.measured.unwrap()
        };
        let sum = rows(Some(0.4));
        let distance = sum.rate[0].steady().unwrap();
        assert!((distance - 2.0_f64.ln()).abs() < 1e-12, "{distance}");
        assert!(!is_confirmed(&sum.rate));
        assert!((sum.rest.unwrap() - 0.3).abs() < 1e-12, "{:?}", sum.rest);
        assert!((sum.thermal * beta - 1.0).abs() < 1e-12);
        assert!((sum.share - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(rows(None).rest, None);
    }

    /// A narrow width takes too many times for the light hydrogens only.
    #[test]
    fn a_width_that_one_kind_of_crossing_lacks_is_not_lost_for_the_others() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let ratios = [vec![1.0_f64, 4.0], vec![1.3]];
        let solved = channels.iter().zip(ratios).map(|(channel, ratios)| {
            let rate = (ratios.iter()).map(|ratio| Average([Some(ratio.ln()); WINDOWS.len()]));
            let rate: Vec<Average> = rate.collect();
            let (flux, rest) = (rate.clone(), 0.0);
            Ok(Solved {
                measured: Some(Ok(Measured { flux, rate, rest })),
                ..solved_with_rate_one(channel, beta)
            })
        });
        let total = molecule.total(&Ok(solved.collect())).unwrap();
        let rate = total.measured.unwrap().rate;
        let own: Vec<f64> = rate.iter().map(|one| one.own().unwrap().exp()).collect();
        assert_eq!(own.len(), 2);
        assert!(
            (own[0] - 1.2).abs() < 1e-12 && (own[1] - 2.2).abs() < 1e-12,
            "{own:?}"
        );
        assert!(is_confirmed(&rate[..1]) && !is_confirmed(&rate));
    }

    /// The light hydrogens cross at two places. Their instanton is 20 times too low, which is much
    /// of the row where they have a tenth of the rate, and nearly all of it where they have half.
    #[test]
    fn a_kind_of_crossing_far_from_its_integral_counts_with_its_rate() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let row = |share: f64, ratios: [Option<f64>; 2]| {
            let known = channels.iter().zip([1.0 - share, 0.5 * share]).zip(ratios);
            let mut solved = Ok(known
                .map(|((channel, rate), ratio)| {
                    let miss = Miss {
                        log_ratio: ratio.map(f64::ln),
                        of_first_pass: true,
                    };
                    Ok(Solved {
                        log: rate.ln(),
                        error: Some(miss.log_error()),
                        miss: Some(miss),
                        ..solved_with_rate_one(channel, beta)
                    })
                })
                .collect());
            molecule.refuse_far_from_integral(&mut solved);
            molecule.total(&solved).map(|total| total.error.unwrap())
        };
        let rest = Miss {
            log_ratio: None,
            of_first_pass: true,
        };
        for other in [Some(1.0), None] {
            let error = row(0.1, [other, Some(0.05)]).ok().unwrap();
            assert!(
                (error - 2.9_f64.ln() - rest.log_error()).abs() < 1e-12,
                "{error}"
            );
            let refusal = row(0.5, [other, Some(0.05)]).err().unwrap();
            assert_eq!(refusal.kind, "far-from-integral");
        }
        // One kind too high and the other too low leave the row right, and its error does not.
        let error = row(0.5, [Some(2.0), Some(2.0 / 3.0)]).ok().unwrap();
        assert!(
            (error - 0.5 * 3.0_f64.ln() - rest.log_error()).abs() < 1e-12,
            "{error}"
        );
    }

    /// The return is that of one kind of crossing, and the missing integral that of the other.
    #[test]
    fn a_missing_integral_has_a_warning_beside_another_channel_that_returns() {
        let molecule = pyramid([HEAVY, LIGHT, LIGHT], false);
        let beta = 1.0 / (KB_HARTREE * 600.0);
        let channels = molecule.channels(Rotation::Without).unwrap();
        let solve = |channel| Ok(solved_with_rate_one(channel, beta));
        let mut solved: Vec<Result<Solved, NoResult>> = channels.iter().map(solve).collect();
        let quadratic = solved[1]
            .as_mut()
            .ok()
            .unwrap()
            .check
            .quadratic
            .as_mut()
            .ok()
            .unwrap();
        quadratic.returned = None;
        quadratic.integral = Integral::OfPath(None);
        let solved = Ok(solved);
        let total = molecule.total(&solved).unwrap();
        let warning = molecule.warning(&solved, &total, true).unwrap();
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
    fn a_row_has_every_call_of_the_engines() {
        let mut molecule = pyramid([LIGHT; 3], true);
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let counting = |product: bool| {
            let count = std::sync::Arc::clone(&asked);
            let surface: EngineEval = Box::new(move |x: &[f64]| {
                count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(springs(x, product))
            });
            RefCell::new(RgpotGate::new(surface))
        };
        let states = [counting(false), counting(true)];
        molecule.engines = Some(Engines::new(states, 0.0, 0));
        let calls = || asked.swap(0, std::sync::atomic::Ordering::Relaxed);
        let row = molecule.thermal_row(400.0, 1e-4);
        assert_eq!(row.engine_calls, Some(calls()));
        assert!(row.engine_calls > row.gradients.map(|n| n as u64 + 24 * 10));
        assert_eq!(
            molecule.energy_row(9.0, None, 1e-4).engine_calls,
            Some(calls())
        );
        let quadratic = pyramid([LIGHT; 3], false);
        assert_eq!(quadratic.thermal_row(400.0, 1e-4).engine_calls, None);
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

    /// The lowest levels and the integral of `N(E)` without them over the thermal rate.
    fn sum_over_energies(molecule: &Molecule, temperature: f64) -> f64 {
        let beta = 1.0 / (KB_HARTREE * temperature);
        let rotation = if molecule.rotates {
            Rotation::Whole
        } else {
            Rotation::Without
        };
        let mut apart = SeparateLevels::default();
        let mut at = |energy: f64| {
            let energy = energy * KCAL_MOL;
            let found = apart.at(molecule, energy, rotation, 1e-4, &mut Cost::default());
            (
                found.levels.unwrap(),
                found.smooth.unwrap().cumulative_probability,
            )
        };
        let boltzmann = |energy: f64| (-beta * energy * KCAL_MOL).exp();
        let step = 0.02;
        let levels = at(1.0).0;
        let sharp = levels
            .iter()
            .map(|one| one.weight_kcal_mol * boltzmann(one.energy_kcal_mol));
        let rest = (0..600)
            .map(|k| 1.0 + step * (k as f64 + 0.5))
            .map(|energy| at(energy).1 * step * boltzmann(energy));
        let sum = sharp.chain(rest).sum::<f64>() * KCAL_MOL;
        let turning = Rotor::of_atoms(&molecule.minimum, &coordinate_masses(&molecule.masses_amu))
            .unwrap()
            .log_partition(rotation)
            .unwrap();
        let states = log_vibrational_partition(&molecule.frequencies, beta) + turning(beta);
        let average = sum / states.exp() / (2.0 * PI * AU_TIME_S);
        average / molecule.thermal_row(temperature, 1e-4).rate_per_s.unwrap()
    }

    #[test]
    fn the_lowest_levels_and_the_rows_have_the_thermal_rate_of_a_cold_molecule() {
        for rotating in [false, true] {
            let molecule = pyramid([LIGHT; 3], false).rotating(rotating);
            for temperature in [100.0, 200.0, 400.0] {
                let part = sum_over_energies(&molecule, temperature);
                assert!(
                    (0.9..1.15).contains(&part),
                    "{rotating} {temperature} K: {part}"
                );
            }
        }
    }

    #[test]
    fn a_straight_surface_with_rounding_does_not_make_the_cold_paths_colder() {
        let bond = 1.05e-2;
        assert_eq!(softest_vibration([bond, 7.8e-10].into_iter()), bond);
        assert_eq!(softest_vibration([bond, 2e-6].into_iter()), 2e-6);
    }

    /// The path rests in the state with the higher lowest level.
    #[test]
    fn the_cold_paths_start_from_the_state_with_the_higher_level() {
        let mut molecule = pyramid([LIGHT; 3], false);
        let zero_point = 0.5 * exact_sum_f64(&molecule.frequencies);
        let of = |frequencies: &[f64]| softest_vibration(frequencies.iter().copied());
        for (product_is_higher, energy) in [(false, -1.0), (true, 1.0)] {
            molecule.crossed[1].energy = molecule.crossed[0].energy + energy;
            let channel = &molecule.channels(Rotation::Without).unwrap()[0];
            let [reactant, product] =
                [0, 1].map(|k| of(&channel.internal[k].frequencies().unwrap()));
            let reactant = reactant.min(of(&molecule.frequencies));
            assert!(
                (reactant / product - 1.0).abs() > 1e-3,
                "{reactant} {product}"
            );
            let resting = if product_is_higher { product } else { reactant };
            let (found, _) = channel.softest_vibrations(zero_point, &mut Cost::default());
            assert_eq!(found, [reactant.min(product), resting]);
        }
    }

    #[test]
    fn a_row_has_the_lowest_levels_in_its_csv_cells() {
        let molecule = pyramid([LIGHT; 3], false);
        let row = molecule.energy_row(9.0, None, 1e-4);
        let levels = row.lowest_levels.clone().unwrap();
        assert!(
            (levels[0].energy_kcal_mol - 1.622).abs() < 1e-3,
            "{levels:?}"
        );
        let cell = |name: &str| {
            let index = fixed_energy::CSV_COLUMNS
                .iter()
                .position(|own| *own == name);
            fixed_energy::csv_cells(&row)[index.unwrap()].clone()
        };
        let cells = cell("lowest_level_energies_kcal_mol");
        let found: Vec<f64> = cells.split(';').map(|part| part.parse().unwrap()).collect();
        let expected: Vec<f64> = levels.iter().map(|level| level.energy_kcal_mol).collect();
        assert_eq!(found, expected);
        let smooth = row.without_lowest_levels.unwrap().cumulative_probability;
        assert_eq!(
            cell("probability_without_lowest_levels").parse(),
            Ok(smooth)
        );
        assert!(smooth > 0.0);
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

    /// Two bonds and the cosine of the angle between them.
    type Bent = fn([f64; 3]) -> f64;

    const TILTED: f64 = -0.866_025_403_784_438_6;

    /// The energy with its gradient and its Hessian at the lengths and the cosine `place`.
    fn three_atoms(energy: Bent, place: [f64; 3]) -> (Vec<f64>, State) {
        let [a, b, z] = place;
        let sin = (1.0 - z * z).sqrt();
        let x = vec![a * sin, 0.0, a * z, 0.0, 0.0, 0.0, 0.0, 0.0, b];
        let at = |moves: &[(usize, f64)]| {
            let mut y = x.clone();
            for (k, step) in moves {
                y[*k] += step;
            }
            let side = |k: usize| [0, 1, 2].map(|i| y[3 * k + i] - y[3 + i]);
            let (a, b) = (side(0), side(2));
            let [la, lb] = [&a, &b].map(|v| exact_dot_f64(v, v).sqrt());
            energy([la, lb, exact_dot_f64(&a, &b) / (la * lb)])
        };
        let slope = |k: usize, h: f64| (at(&[(k, h)]) - at(&[(k, -h)])) / (2.0 * h);
        let gradient = (0..9).map(|k| (4.0 * slope(k, 1e-4) - slope(k, 2e-4)) / 3.0);
        let second = |i: usize, j: usize, h: f64| {
            let to = |si: f64, sj: f64| at(&[(i, si * h), (j, sj * h)]);
            (to(1.0, 1.0) - to(1.0, -1.0) - to(-1.0, 1.0) + to(-1.0, -1.0)) / (4.0 * h * h)
        };
        let hessian = (0..81).map(|k| {
            let (i, j) = (k / 9, k % 9);
            (4.0 * second(i, j, 2e-3) - second(i, j, 4e-3)) / 3.0
        });
        let state = State {
            energy: energy(place),
            gradient: gradient.collect(),
            hessian: hessian.collect(),
        };
        (x, state)
    }

    fn springs_of_bonds([a, b, _]: [f64; 3]) -> f64 {
        0.5 * (0.45 * (a - 2.1).powi(2) + 0.5 * (b - 2.3).powi(2))
    }

    /// The bend has 1400 per centimetre in the reactant and 198 in the product. The misses are
    /// those of the instanton of a model of the stretch and the plane of the bends, whose exact
    /// rate is known from another program.
    #[test]
    fn the_error_of_very_unequal_bends_holds_the_exact_rate() {
        const COSINE: f64 = -0.808_773_485_8;
        let reactant: Bent = |[a, b, z]| {
            0.169_929_863_3 * (a - 2.0).powi(2)
                + 0.25 * (b - 2.6).powi(2)
                + 1.019_350_061_3 * (z - COSINE).powi(2)
        };
        let product: Bent = |[a, b, z]| {
            0.011_390_838_1 - 0.004_631_1 * (a - 2.258_906_519_3)
                + 0.25 * (b - 2.6).powi(2)
                + 0.020_387_001_2 * (z - COSINE).powi(2)
        };
        let (minimum, well) = three_atoms(reactant, [2.0, 2.6, COSINE]);
        let crossing = [2.258_906_519_3, 2.6, COSINE];
        let (x, first) = three_atoms(reactant, crossing);
        let (_, second) = three_atoms(product, crossing);
        let elements: Vec<String> = ["H", "C", "O"].map(String::from).into();
        let molecule = Molecule::new(
            &[3.0, 40.0, 40.0],
            (elements.clone(), minimum, well),
            (elements, x, [first, second]),
            None,
        )
        .unwrap();
        for (temperature, miss) in [
            (1000.0, 0.678),
            (500.0, 0.455),
            (400.0, 0.264),
            (350.0, 0.107),
        ] {
            let row = molecule.thermal_row(temperature, 1e-4);
            let error = row.ln_rate_error.unwrap();
            assert!(error > miss, "{temperature}: {error}");
            let ratio = ln_certified(row.harmonic_ratio_to_exact.unwrap());
            assert_eq!(row.status == "ok", within(WRONG, ratio));
        }
        let cold = molecule.thermal_row(50.0, 1e-4);
        assert_eq!(cold.refusal.unwrap().kind, "far-from-integral");
        assert!(cold.rate_per_s.is_none());
    }

    /// The singlet and the triplet of N2O on Hartree-Fock surfaces. The rate at 1000 K is 0.84 above
    /// the classical one in the logarithm, and the harmonic surfaces do not show it.
    #[test]
    fn a_rate_behind_a_singularity_has_no_error() {
        let bottom = [2.079_323_83, 2.332_704_9, -1.0];
        let well: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.079_323_83, b - 2.332_704_9);
            0.5 * (1.626_38 * a * a + 0.414_15 * b * b) + 0.130_23 * a * b + 0.0857 * (1.0 + z)
        };
        let crossing = [2.053_92, 3.0781, -1.0];
        let singlet: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.053_92, b - 3.0781);
            0.020_355_738
                + 0.002_05 * a
                + 0.014_54 * b
                + 0.5 * (1.859_74 * a * a - 0.034_74 * b * b)
                + 0.008_22 * a * b
                + 0.020_26 * (1.0 + z)
        };
        let triplet: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.053_92, b - 3.0781);
            0.020_355_738 - 0.027_73 * a - 0.197_07 * b
                + 0.5 * (1.679_53 * a * a + 0.3152 * b * b)
                + 0.045_13 * a * b
                - 0.0829 * (1.0 + z)
        };
        let elements: Vec<String> = ["N", "N", "O"].map(String::from).into();
        let (minimum, reactant) = three_atoms(well, bottom);
        let (x, first) = three_atoms(singlet, crossing);
        let (_, second) = three_atoms(triplet, crossing);
        let molecule = Molecule::new(
            &[14.003, 14.003, 15.995],
            (elements.clone(), minimum, reactant),
            (elements, x, [first, second]),
            None,
        )
        .unwrap();
        let unknown = "nothing is known about the error of the rate";
        let row = molecule.thermal_row(1000.0, 1e-4);
        let warning = row.warning.unwrap();
        assert!(warning.contains(unknown), "{warning}");
        assert_eq!(row.status, "approximate");
        assert!(row.rate_per_s.is_some());
        assert_eq!(row.ln_rate_error, None);
        assert_eq!(row.channels.unwrap()[0].ln_error, None);

        let row = molecule.energy_row(25.0, None, 1e-4);
        let warning = row.warning.unwrap();
        assert!(warning.contains(unknown), "{warning}");
        assert_eq!(row.status, "approximate");
        assert!(row.rate_per_s.is_some());
        assert_eq!(row.ln_error, None);
    }

    /// A linear reactant with a crossing at 150 degrees, or the other way round.
    pub(super) fn one_is_linear(linear_reactant: bool) -> Molecule {
        let (energies, bottom, crossing): ([Bent; 2], f64, f64) = if linear_reactant {
            let reactant: Bent = |q| springs_of_bonds(q) + 0.06 * (1.0 + q[2]);
            let product: Bent = |[a, b, z]| {
                let (a, b, z) = (a - 2.3, b - 2.35, z - TILTED);
                0.009_625 + 0.06 * (1.0 + TILTED) - 0.072 * a - 0.02 * b - 0.048 * z
                    + 0.5 * (0.4 * a * a + 0.45 * b * b + 0.08 * z * z)
            };
            ([reactant, product], -1.0, TILTED)
        } else {
            let reactant: Bent = |q| springs_of_bonds(q) + 0.05 * (q[2] - TILTED).powi(2);
            let product: Bent = |[a, b, z]| {
                let (a, b, z) = (a - 2.3, b - 2.35, z + 1.0);
                0.009_625 + 0.05 * (1.0 + TILTED).powi(2) - 0.072 * a - 0.02 * b
                    + 0.06 * z
                    + 0.5 * (0.4 * a * a + 0.45 * b * b + 0.08 * z * z)
            };
            ([reactant, product], TILTED, -1.0)
        };
        let places = [[2.1, 2.3, bottom], [2.3, 2.35, crossing]];
        of_three_atoms(&[400.0, 4800.0, 6400.0], energies, places)
    }

    /// The two states with the minimum of the reactant and the crossing at `places`.
    fn of_three_atoms(
        masses_amu: &[f64],
        energies: [Bent; 2],
        [bottom, crossing]: [[f64; 3]; 2],
    ) -> Molecule {
        let elements: Vec<String> = ["H", "C", "O"].map(String::from).into();
        let (minimum, reactant) = three_atoms(energies[0], bottom);
        let (x, first) = three_atoms(energies[0], crossing);
        let (_, second) = three_atoms(energies[1], crossing);
        let well = (elements.clone(), minimum, reactant);
        Molecule::new(masses_amu, well, (elements, x, [first, second]), None).unwrap()
    }

    /// The product pulls on its bonds at the crossing, so a straight step of its bend goes down and
    /// the bend itself goes up. All vibrations together die out. The rate is the integral over the
    /// bonds and the angle from an independent program.
    #[test]
    fn a_bend_that_goes_down_only_in_straight_steps_counts_as_bound() {
        let reactant: Bent = |[a, b, z]| {
            let (a, b, z) = (a - 2.3016, b - 2.2755, z + 0.1864);
            0.5 * (0.5075 * a * a + 0.4873 * b * b) + 0.0438 * z * z * (1.0 - 0.274 * z)
        };
        let product: Bent = |[a, b, z]| {
            let (a, b, z) = (a - 2.6322, b - 2.4224, z + 0.194);
            0.5 * (0.5029 * a * a + 0.5926 * b * b) + 0.010_86 * z * z * (1.0 - 0.1943 * z)
                - 0.003_98
        };
        let crossing = [
            2.445_386_517_758_085,
            2.346_855_921_992_002_4,
            -0.187_624_853_106_167_78,
        ];
        let molecule = of_three_atoms(
            &[1600.0, 3000.0, 3480.0],
            [reactant, product],
            [[2.3016, 2.2755, -0.1864], crossing],
        );
        has_a_rate_without_return(&molecule, 1.252_268e10);

        // Here the bend of the product is so soft that a return can come 700 widths later.
        let reactant: Bent = |[a, b, z]| {
            let (a, b, z) = (a - 2.390_732_9, b - 2.594_173_7, z + 0.799_100_8);
            0.5 * (0.422_826_5 * a * a + 0.325_172_1 * b * b)
                + 0.024_307_27 * z * z * (1.0 - 0.367_883 * z)
        };
        let product: Bent = |[a, b, z]| {
            let (a, b, z) = (a - 2.922_262_5, b - 2.336_027_2, z + 0.247_293_8);
            0.5 * (0.507_941_6 * a * a + 0.512_935_1 * b * b)
                + 0.014_767_35 * z * z * (1.0 + 0.377_869_3 * z)
                + 0.009_643_14
        };
        let crossing = [
            2.699_922_903_052_104_6,
            2.427_373_383_914_944_5,
            -0.582_299_703_739_434_3,
        ];
        let molecule = of_three_atoms(
            &[970.0, 3614.8, 5906.0],
            [reactant, product],
            [[2.390_732_9, 2.594_173_7, -0.799_100_8], crossing],
        );
        has_a_rate_without_return(&molecule, 1.801_277e7);
    }

    /// For a product that bends down in straight steps, at 1000 K.
    fn has_a_rate_without_return(molecule: &Molecule, expected: f64) {
        let channels = molecule.channels(Rotation::Without).unwrap();
        let product = &channels[0].internal[1];
        let (curvatures, _) = linalg::eigh(&product.hessian, product.gradient.len()).unwrap();
        assert!(curvatures[0] < 0.0, "{curvatures:?}");
        let row = molecule.thermal_row(1000.0, 1e-4);
        let returned = row.correlation_return;
        assert!(
            !returned.is_some_and(|share| share > DOUBTFUL_RETURN),
            "{returned:?}"
        );
        assert!(row.ln_rate_error.is_some(), "{:?}", row.warning);
        let off = (row.rate_per_s.unwrap() / expected).ln();
        assert!(off.abs() < 0.07, "{off}");
    }

    /// A linear molecule whose second bond gets 0.75 bohr longer up to the crossing point, where
    /// the reactant is past the bend of its energy.
    fn long_bond(masses: [f64; 3]) -> Molecule {
        let bottom: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.08, b - 2.333);
            0.813 * a * a + 0.13 * a * b + 0.207 * b * b + 0.0857 * (1.0 + z)
        };
        let reactant: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.054, b - 3.078);
            0.020_356 + 0.002_05 * a + 0.014_54 * b + 0.93 * a * a + 0.0082 * a * b
                - 0.017_35 * b * b
                + 0.0203 * (1.0 + z)
        };
        let product: Bent = |[a, b, z]| {
            let (a, b) = (a - 2.054, b - 3.078);
            0.020_356 - 0.027_73 * a - 0.197_07 * b + 0.84 * a * a + 0.0451 * a * b + 0.1576 * b * b
                - 0.083 * (1.0 + z)
        };
        let elements: Vec<String> = ["N", "N", "O"].map(String::from).into();
        let (minimum, well) = three_atoms(bottom, [2.08, 2.333, -1.0]);
        let [first, second] =
            [reactant, product].map(|state| three_atoms(state, [2.054, 3.078, -1.0]));
        Molecule::new(
            &masses,
            (elements.clone(), minimum, well),
            (elements, first.0, [first.1, second.1]),
            None,
        )
        .unwrap()
    }

    /// The bond gets softer on its way back to the minimum only on the harmonic surfaces. With
    /// heavy atoms these have a second crossing, which the same surfaces along the bonds do not
    /// have, and with light ones nothing more is known than the singularity.
    #[test]
    fn a_rate_without_a_check_has_no_error() {
        for (scale, reason) in [
            (400.0, "same surfaces in bonds and angles do not have it"),
            (1.0, "nothing is known about the error"),
        ] {
            let molecule = long_bond([14.0, 14.0, 16.0].map(|mass| scale * mass));
            let row = molecule.thermal_row(1000.0, 1e-4);
            assert_eq!(row.status, "approximate", "{:?}", row.refusal);
            assert!(row.rate_per_s.is_some());
            assert_eq!(row.ln_rate_error, None);
            assert_eq!(row.harmonic_ratio_to_exact, None);
            let warning = row.warning.unwrap();
            assert!(warning.contains(reason), "{warning}");
            assert!(!warning.contains("10^"), "{warning}");
        }
    }

    /// The integral over the bonds and the angle, with the crossing as a delta function, from an
    /// independent program. The atoms are heavy, so the rate is close to a classical one.
    #[test]
    fn a_linear_and_a_bent_structure_have_the_classical_rate() {
        for (linear_reactant, expected) in [(true, 1.783_287e9), (false, 8.334_388e8)] {
            let row = one_is_linear(linear_reactant).thermal_row(1000.0, 1e-4);
            let rate = row
                .rate_per_s
                .unwrap_or_else(|| panic!("{:?}", row.refusal));
            let off = (rate / expected).ln().abs();
            assert!(off < 0.05, "{rate:e}");
            let warning = row.warning.unwrap();
            // With straight steps the molecule comes back from the product of the bent reactant, and
            // with bonds and angles it does not.
            assert!(!warns_of_a_return(&warning), "{warning}");
            let error = row.ln_rate_error.unwrap();
            // The bend at the crossing point is wide enough for a part of the way to the minimum,
            // where its quadratic surface is too high.
            let most = if linear_reactant { 0.9 } else { 0.5 };
            assert!(off < error && error < most, "{rate:e} {error}");
            let classical = row.classical_rate_per_s.unwrap();
            assert!((classical / expected - 1.0).abs() < 0.05, "{classical:e}");
            let near_line = row.channels.unwrap()[0].near_line.unwrap();
            assert!(near_line.crossing.unwrap().ln_factor < -0.1);
            assert_eq!(row.status, "approximate");
            assert!(warning.contains("almost straight"));
        }
    }

    /// The rows at fixed energies give the rate at a temperature again, whether they have the
    /// rotation or not.
    #[test]
    fn rows_of_a_linear_and_a_bent_structure_average_to_the_thermal_rate() {
        let temperature = 1500.0;
        let beta = 1.0 / (KB_HARTREE * temperature);
        for (linear_reactant, rotates) in [(true, true), (false, true), (true, false)] {
            let molecule = one_is_linear(linear_reactant).rotating(rotates);
            let rotation = match rotates {
                true => Rotation::Whole,
                false => Rotation::Without,
            };
            let mut channels = molecule.channels(rotation).unwrap();
            channels[0].needed = true;
            let rotor =
                Rotor::of_atoms(&molecule.minimum, &coordinate_masses(&molecule.masses_amu))
                    .unwrap();
            let turning = rotor.log_partition(rotation).unwrap();
            let step = 1.5;
            let (mut flux, mut states) = (0.0, 0.0);
            // All in one run, so that the cold paths of the lowest level are solved once.
            let energies = (0..40).map(|j| (1.0 + step * j as f64, None));
            for row in molecule.energy_rows(energies, 1e-4) {
                let energy = row.energy_kcal_mol;
                let weight = (-beta * energy * KCAL_MOL).exp();
                let density = thermal_density(molecule.modes(), energy * KCAL_MOL, &|beta| {
                    log_vibrational_partition(&molecule.frequencies, beta)
                        + turning(beta)
                        + channels[0].log_bends(0, beta)
                });
                flux += weight * row.cumulative_probability.unwrap_or(0.0);
                states += weight * density.unwrap().log.exp();
            }
            let average = flux / states / (2.0 * PI * AU_TIME_S);
            let thermal = molecule.thermal_row(temperature, 1e-4).rate_per_s.unwrap();
            // An energy without the rotation leaves out the two large moments of inertia. This is
            // the root of their quotient, the minimum over the crossing.
            let expected = thermal * if rotates { 1.0 } else { 0.9624 };
            assert!(
                (average / expected - 1.0).abs() < 0.03,
                "{linear_reactant} {rotates}: {average:e} {expected:e}"
            );
        }
    }

    #[test]
    fn a_linear_and_a_bent_structure_have_no_rate_at_one_angular_momentum() {
        let refusal = one_is_linear(true).energy_row(20.0, Some(5), 1e-4).refusal;
        let reason = refusal.unwrap().reason;
        assert!(
            reason.contains("no angular momentum of their own"),
            "{reason}"
        );
    }

    /// A crossing whose energy falls along a vibration has no plane for its bend, and the turn
    /// about its axis stays.
    #[test]
    fn a_crossing_without_a_plane_for_its_bend_keeps_its_turn() {
        let beta = 1.0 / (KB_HARTREE * 1000.0);
        let molecule = one_is_linear(true);
        let mut channels = molecule.channels(Rotation::Without).unwrap();
        let channel = &mut channels[0];
        channel.bends[1] = None;
        let moment = channel.moments[1].unwrap();
        channel.needed = needed(channel.planes(), beta);
        assert_eq!(channel.log_bends(1, beta), log_turn(moment, beta));
        assert!(channel.near_line(beta, false).is_err());
    }

    /// `molecule` of [`one_is_linear`] with the cosine of its linear reactant higher by `turned`.
    fn moved_off_line(molecule: &Molecule, turned: f64) -> Molecule {
        let energy: Bent = |q| springs_of_bonds(q) + 0.06 * (1.0 + q[2]);
        let (minimum, reactant) = three_atoms(energy, [2.1, 2.3, -1.0 + turned]);
        let crossing = (
            molecule.elements.clone(),
            molecule.crossing.clone(),
            molecule.crossed.clone(),
        );
        let well = (molecule.elements.clone(), minimum, reactant);
        Molecule::new(&molecule.masses_amu, well, crossing, None).unwrap()
    }

    /// A file with the linear reactant a little off its line has the rate of the linear one. The
    /// rate has the factor for its bend, so nothing calls it wrong.
    #[test]
    fn a_reactant_a_little_off_its_line_has_the_rate_of_the_linear_one() {
        let rate = |molecule: &Molecule| {
            let row = molecule.thermal_row(1000.0, 1e-4);
            let rate = row
                .rate_per_s
                .unwrap_or_else(|| panic!("{:?}", row.refusal));
            (rate, row.warning.unwrap())
        };
        let molecule = one_is_linear(true);
        let (expected, _) = rate(&molecule);
        for turned in [1e-10, 1e-9, 1e-7] {
            let off_line = moved_off_line(&molecule, turned);
            assert_eq!(off_line.modes(), molecule.modes());
            assert!(off_line.moved[0].is_some() && off_line.moved[1].is_none());
            let (found, warning) = rate(&off_line);
            assert!(
                (found / expected - 1.0).abs() < 0.02,
                "{found:e} {expected:e}"
            );
            assert!(!warning.contains("almost linear"), "{warning}");
        }
    }

    /// The same at one energy, where the rotation that a row leaves out must not contain the turn
    /// of a molecule that is straight.
    #[test]
    fn a_reactant_a_little_off_its_line_has_the_rate_of_the_linear_one_at_one_energy() {
        for rotates in [false, true] {
            let [expected, found] = [None, Some(1e-7)].map(|turned| {
                let linear = one_is_linear(true);
                let molecule = turned.map_or_else(
                    || one_is_linear(true),
                    |turned| moved_off_line(&linear, turned),
                );
                let row = molecule.rotating(rotates).energy_row(30.0, None, 1e-4);
                row.rate_per_s
                    .unwrap_or_else(|| panic!("{:?}", row.refusal))
            });
            assert!(
                (found / expected - 1.0).abs() < 0.03,
                "{rotates}: {found:e} {expected:e}"
            );
        }
    }
}
