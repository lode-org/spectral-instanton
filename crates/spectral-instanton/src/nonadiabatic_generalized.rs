//! Nonadiabatic instanton rates from the golden rule to the Born--Oppenheimer limit.
//!
//! The rate between two coupled diabatic states is a flux correlation function
//! through a generalized dividing surface (Zarotiadis, Lawrence and Richardson,
//! J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454). Its flux operator
//! has a nuclear part, the flux of state 0 at `x = x_alpha` and of state 1 at
//! `x = -x_alpha`, and an electronic part, the transitions inside
//! `[-x_alpha, x_alpha]`. Two flux operators and the projections on reactants and
//! products give 36 branches, and the rate is
//! ```text
//! k Z_R = sqrt(2 pi hbar / -S'') c(0),
//! ```
//! where `c(0)` is the sum over the branches. The action `S` of the stationary path of a
//! branch has a maximum in the imaginary time `tau` between the flux operators, and `S''` is
//! the mean over the branches with the weight of their `c(0)`. The reference has the `S''` of
//! each branch in its own part of the rate. That part diverges where one `S''` goes through
//! zero, which happens close to the crossover temperature. The position `x_alpha` is that with the smallest sum
//! of `c(0)`, with a small cost for the distance from the crossing of the states.
//!
//! The ring has four panels between the flux operators and the projections, each
//! divided into Gauss--Lobatto--Legendre elements. The electronic part of an element is
//! the time-ordered exponential of the potential matrix that is interpolated between
//! its nodes. Elements of degree 1 give the primitive ring polymer.
//!
//! A path whose action has no maximum in `tau`, or which a projection holds on the
//! dividing surface, has no rate of its own. It counts in `c(0)`, and
//! [`GeneralizedNaRate::neglected_fraction`] is its share. A branch that cannot be
//! evaluated is returned with the reason. Where the missing part of the rate is
//! relevant, the result is a [`GeneralizedNaRefusal`] with the names of the branches.
//!
//! Two nuclear flux operators on one state have an amplitude that never changes the state.
//! It has no part in the rate, but it does not become smaller with the coupling, so the
//! branches with a maximum in `tau` count only the amplitude that is left without it.
//!
//! The expansion around the paths needs a barrier. As the coupling lowers it, or as the
//! temperature comes close to the crossover, the paths with two nuclear flux operators
//! shrink to the path at rest on its top, and the rate becomes too large.
//! [`GeneralizedNaRate::action_margin`] is the action between them, and a small margin is
//! refused.
//!
//! The surface has one parameter, and its positions count from the crossing of the diabatic
//! states. The second parameter of the reference is not implemented. For a strongly biased
//! reaction, fluctuations inside the well of the product are most of `c(0)` near the crossing,
//! and their part of the rate is unknown. At medium coupling one Gaussian does not give the
//! integral over time near the crossing. While the paths hardly hop back, a distant surface
//! then gives the golden rule, see [`lobatto_generalized_na_rate`]. Otherwise the rate is
//! refused.
//!
//! The expansion has the potentials to second order in the fluctuations, for example in a
//! well that is flat behind its minimum, and its imaginary time comes from the action
//! without the fluctuations. [`GeneralizedNaRate::expansion_change`] estimates what the
//! rest does to the rate, and a large change is refused. At low temperature the rate is
//! also too small because the integral over the time between the flux operators is taken
//! for a Gaussian, which no field shows.
//!
//! For a one-dimensional model the module also has two exact rates, the
//! Born--Oppenheimer instanton, and the Marcus, Eyring and golden-rule rates. The exact
//! scattering rate has the energies above the asymptotes, and the exact rate from the
//! flux-side correlation function has all energies. For harmonic wells with a bias,
//! [`biased_decay_width_rate`] has the exact rate with an open product, and
//! [`predissociation_width_rate`] has that of a bond.

mod anharmonic;
mod biased;
mod bo_instanton;
mod bond_decay;
mod boundary;
mod branch;
mod closed_ring;
mod decay;
mod expansion;
mod exponential;
mod flux_side;
mod flux_states;
mod growth;
mod half_ring;
mod levels;
mod limits;
mod low_barrier;
mod mat2;
mod model;
mod nested;
mod predissociation;
mod prefactor;
mod propagator;
mod reference_element;
mod refusal;
mod scattering;
mod stationary;
mod surface;
#[cfg(test)]
mod tests;

use std::cell::Cell;

use branch::Symmetry;
use expansion::Change;
use half_ring::Mesh;
use model::Reduced;
use nested::Rules;
use reference_element::Element;
use stationary::Problem;
use surface::{Branches, Choice, Contribution, GoldenLimit, Grids, Surface};

use crate::error::SiError;

pub use biased::{biased_golden_rule_rate_zr, BiasedDoubleHarmonic};
pub use bo_instanton::{bo_instanton_1d, bo_instanton_1d_rate_zr};
pub use bond_decay::predissociation_width_rate;
pub use branch::{Branch, Flux};
pub use decay::{biased_decay_width_rate, DecayWidthRate};
pub use flux_side::{
    exact_two_channel_flux_side_rate, projected_two_channel_flux_side_rate, ExactFluxSideOptions,
    ExactFluxSideRate, ProjectedFluxSideRate, LARGEST_DRIFT, LARGEST_ROUNDING,
};
pub use limits::{eyring_tst_rate_zr, golden_rule_analytic_rate_zr, marcus_rate_zr};
pub use growth::LARGEST_UNCERTAIN_GROWTH;
pub use levels::any_coupling_na_rate;
pub use low_barrier::{low_barrier_rate, LowBarrier, LowBarrierRate, LOW_BARRIER};
pub use model::{GeneralizedNaModel, ZarotiadisDoubleHarmonic};
pub use predissociation::{exact_predissociation_rate, BoundCurve, Predissociation, RepulsiveCurve};
pub use refusal::{GeneralizedNaRefusal, NoRate, Place, Refusal};
pub use scattering::{
    exact_two_channel_scattering_rate, two_channel_cumulative_reaction_prob, ExactScatteringOptions,
};
pub use surface::{
    FARTHER_SURFACES, LARGEST_HOP_EXPONENT, LARGEST_SUBSTITUTE_COUPLING, LARGEST_DOUBTFUL_EXPONENT,
    LARGEST_SUBSTITUTE_EXPONENT, REFINEMENT_DEGREE, SURFACE_COST,
};

const PI: f64 = std::f64::consts::PI;

/// Positions of the dividing surface that an empty [`GeneralizedLobattoOptions::xa_grid`]
/// stands for, as fractions of half the distance between the guesses for the two wells.
pub const SURFACE_POSITIONS: [f64; 11] =
    [0.0, 0.05, 0.1, 0.16, 0.23, 0.31, 0.4, 0.5, 0.62, 0.76, 0.92];

/// Positions of a distant dividing surface that an empty
/// [`GeneralizedLobattoOptions::xa_grid`] stands for, as fractions of half the distance
/// between the minima of the two wells.
///
/// They count from the minima because the guesses can lie closer to the crossing, where
/// every surface still cuts through the path.
pub const DISTANT_POSITIONS: [f64; 6] = [0.5, 0.62, 0.76, 0.92, 1.25, 1.75];

/// Largest number of elements per panel that the refinement of a mesh reaches.
pub const MOST_ELEMENTS: usize = 64;

/// Largest part of the correlation function of two closed wells that is left after half a
/// period of their motion.
///
/// The integral over time is that of a Gaussian without an end. Against the integral of the
/// golden rule up to half a period it is 1.20 to 1.23 times too large at this limit, 1.8 at
/// 0.9 and 2.6 at 0.95. Below 0.7 the two are always within 15 %.
pub const LARGEST_RETURN: f64 = 0.75;

/// Largest [`GeneralizedNaRate::mesh_error`], the relative change of the rate when all
/// elements are halved. The error of the rate on the finer mesh is about a seventh of it.
pub const LARGEST_MESH_ERROR: f64 = 5e-3;

/// Largest [`GeneralizedNaRate::unknown_fraction`], the share in `c(0)` of the paths whose
/// part of the rate is unknown, among those that change the state. The rate misses about
/// this share, and it has to be small against the error of the theory, which is a tenth of
/// the rate.
pub const LARGEST_GAP: f64 = 0.01;

/// Smallest [`GeneralizedNaRate::action_margin`], the action in units of `hbar` by which a
/// path with two nuclear flux operators lies below the path at rest on the barrier. The
/// expansion around a path that is closer also counts paths on the other side of the top.
/// The number stands for the accuracy that is accepted: the rate of the reference model is
/// 14 to 17 % too large at this depth. Close to the crossover it can be larger with
/// other models, and the search takes another surface there, see [`NEAR_CROSSOVER`].
pub const LEAST_DEPTH: f64 = 1.6;

/// [`GeneralizedNaRate::action_margin`] below which the search takes a distant dividing
/// surface, if one holds. Above it, the largest surplus that was found without a bias is 28 %.
pub const NEAR_CROSSOVER: f64 = 1.8;

/// [`GeneralizedNaRate::action_margin`] above which the rate near the crossing has to agree
/// with that of a distant surface, if one holds.
///
/// Closer to the crossover a disagreement does not show which of the two rates is better. For
/// 341 rows of double wells and bonds with an exact rate and a margin below 5, the one near
/// the crossing was closer in 189. For biased wells the rates disagree from a margin of 13 on,
/// and the distant one was always closer.
pub const FAR_FROM_CROSSOVER: f64 = 5.0;

/// Largest factor between the rates of the two surfaces above [`FAR_FROM_CROSSOVER`].
///
/// The exact rate does not depend on the surface. Near the crossing the correlation function
/// of a branch can fall much more slowly in real time than a Gaussian, and nothing else at
/// that surface shows this. For biased wells the rate was up to 2.3 times the golden rule.
/// The limit is about the error of the theory. Below it the surface with the smallest `c(0)`
/// stays, as in the reference.
pub const LARGEST_DISAGREEMENT: f64 = 1.1;

/// Largest relative change of the rate at a distant surface by the orders of the coupling
/// above the second.
pub const LARGEST_COUPLING_CHANGE: f64 = 0.1;

/// The same limit where the distant surface stands in for one near the crossing without a
/// reliable rate, see [`LARGEST_SUBSTITUTE_EXPONENT`].
pub const LARGEST_SUBSTITUTE_CHANGE: f64 = 0.6;

/// Largest next order of the integral over real time by the different widths of the branches,
/// relative to the rate, at a surface near the crossing.
///
/// A biased reaction at medium coupling has one pair of nuclear flux operators whose
/// correlation function hardly falls in real time, and one Gaussian for all pairs then gives
/// too much. Farther out this pair has no maximum in the imaginary time at all. For 59 biased
/// wells above this limit the rate was 0.80 to 1.82 times the exact one, and more than 1.2
/// times for 35 of them. Below it the rate was at most 1.26 times the exact one. It is
/// not used below [`NEAR_CROSSOVER`] and [`LEAST_ENERGY_RATIO`], where the widths are different
/// without a bias too.
pub const LARGEST_NEAR_SPREAD: f64 = 0.03;

/// Largest size of a negative [`GeneralizedNaRate::next_order`] at a surface near the crossing,
/// for a path with an energy of [`LEAST_ENERGY_RATIO`] or more above both wells.
///
/// The rate is too large by about this part there: for 16 wells and bonds above this limit it
/// was 1.17 to 1.77 times the exact one, and more than 1.2 times for 15 of them.
pub const LARGEST_SURPLUS: f64 = 0.25;

/// Energy of the path above both the reactant and the product, in units of the zero-point
/// energy, below which [`any_coupling_na_rate`] adds up the decays of the levels. The rate of the
/// path was 0.55 to 1.4 times the exact one there, and most of those below 0.7 times the exact
/// one have a [`GeneralizedNaRate::next_order`] above 1.
///
/// Close to the crossover the rate becomes too large and the two errors cancel. A rate near the
/// crossing with a margin below [`CLEAR_OF_CROSSOVER`] can therefore be right.
pub const LEAST_ENERGY_RATIO: f64 = 2.2;

/// Largest coupling in vibrational quanta of the reactant at which [`any_coupling_na_rate`] adds up
/// the decays of an open reactant whose product is not its mirror image. That sum has the energies
/// and widths only to second order in the coupling, and no exact rate has tested it at a stronger
/// one. Mirror images keep it: 16 of them between 2 and 9.4 quanta have their exact rate within its
/// error. A closed reactant keeps it too, because its levels have every order.
pub const LARGEST_LEVEL_COUPLING: f64 = 2.0;

/// Largest magnitude of [`GeneralizedNaRate::expansion_change`].
pub const LARGEST_EXPANSION_CHANGE: f64 = 0.2;

/// Largest relative change of `c(0)` by the anharmonic part of the potentials at the paths.
///
/// At very low temperature the change of the width can cancel this part by chance: for wells
/// at 1.6 and `beta = 36` the estimate was -19 % and the rate 0.015 of the exact one.
/// Rates that hold had at most 0.83.
const LARGEST_ANHARMONIC_CHANGE: f64 = 1.0;

/// Largest magnitude of [`GeneralizedNaRate::next_order`]. The next order is as large as
/// the leading one there, and the expansion says nothing about the rate.
///
/// It does not hold for a negative one with a margin below [`CLEAR_OF_CROSSOVER`].
pub const LARGEST_NEXT_ORDER: f64 = 1.0;

/// Smallest [`GeneralizedNaRate::action_margin`] of a rate that the crossover does not
/// change much.
///
/// Below it the maximum of the action is flat for one pair of flux operators. The third
/// derivative of its action then gives a next order of about -1, while the rates were 1.0 to
/// 1.3 times the exact ones. Such a rate has a limit in the margin itself, 1.8.
pub const CLEAR_OF_CROSSOVER: f64 = 2.5;

/// Error of the next order from its differences that does not matter.
const NEXT_ORDER_TOLERANCE: f64 = 0.02;

/// Error of the rate for a path without energy above both wells.
///
/// [`CROSSOVER_ERROR`] is from 697 rates of double wells at 1.6 to 5 with `beta` from 1.5. These
/// have at most 0.2 here. The SD bond at 150 K has a rate of 0.75 times the exact one, and needs
/// 0.35.
const LOW_ENERGY_ERROR: f64 = 0.35;

/// What the correction at weak coupling leaves out for such a path. The rest of
/// [`LOW_ENERGY_ERROR`] is no reason for a smaller correction.
const LOW_ENERGY_UNCORRECTED: f64 = 0.2;

/// Error close to the crossover times the square of [`GeneralizedNaRate::action_margin`].
const CROSSOVER_ERROR: f64 = 0.3;

/// Largest part of [`GeneralizedNaRate::relative_error`] from the integral over time.
///
/// This is empirical. [`GeneralizedNaRate::next_order`] is a term of a series that does not
/// converge at low temperature, so it grows on where the error of the rate levels off. With
/// this limit the estimate holds every exact rate that it holds with the whole term, of 1207.
/// The smallest limit that does so for the 182 rates of the scoreboard is 0.156.
const LARGEST_TIME_ERROR: f64 = 0.2;

/// Largest share in the rate of the paths without an estimate of such a change.
const LARGEST_UNKNOWN_CHANGE: f64 = 0.1;

/// Options for [`lobatto_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedLobattoOptions {
    /// Elements of each of the four panels on the first mesh. The rate belongs to a mesh
    /// with halved elements, and both meshes are refined until their rates agree.
    pub elems_per_panel: usize,
    /// Polynomial degree of an element. Degree 1 gives the primitive ring polymer, whose
    /// number of beads is not changed.
    pub degree: usize,
    /// Increasing positions `x_alpha >= 0` of the dividing surface, counted from the crossing
    /// of the diabatic states. An empty grid stands for [`SURFACE_POSITIONS`], and for
    /// [`DISTANT_POSITIONS`] where a distant surface is needed. A given grid is used for both.
    pub xa_grid: Vec<f64>,
    /// Whether to search for the best position between the neighbours of the best one on
    /// the grid.
    pub refine_xa: bool,
    /// Evaluate one branch of every set that is equal by symmetry.
    pub use_symmetry: bool,
    /// Largest number of Newton steps for one path. At low temperature a path inside the
    /// well of the product can lie hundreds of `hbar` below its start, and needs more than 50.
    pub max_newton_iters: usize,
    /// Tolerance of the gradient of `S / hbar`, measured in the standard deviations
    /// of the path fluctuations. This is the Newton decrement.
    pub grad_tol: f64,
}

impl Default for GeneralizedLobattoOptions {
    fn default() -> Self {
        Self {
            elems_per_panel: 2,
            degree: 5,
            xa_grid: Vec::new(),
            refine_xa: true,
            use_symmetry: true,
            max_newton_iters: 500,
            grad_tol: 1e-10,
        }
    }
}

impl GeneralizedLobattoOptions {
    fn check(&self) -> Result<(), SiError> {
        if self.elems_per_panel == 0 || self.degree == 0 {
            return Err(SiError::value(
                "elems_per_panel and degree must be at least 1",
            ));
        }
        if self.max_newton_iters == 0 || !(self.grad_tol > 0.0 && self.grad_tol.is_finite()) {
            return Err(SiError::value(
                "max_newton_iters and grad_tol must be positive",
            ));
        }
        let first = self.xa_grid.first().map_or(true, |&x| x >= 0.0);
        let increasing = self.xa_grid.windows(2).all(|x| x[0] < x[1]);
        if !(first && increasing && self.xa_grid.iter().all(|x| x.is_finite())) {
            return Err(SiError::value(
                "xa_grid must hold increasing positions that are not negative",
            ));
        }
        Ok(())
    }

    /// Positions of the dividing surface in reduced units.
    fn surfaces(&self, system: &Reduced) -> Vec<f64> {
        if self.xa_grid.is_empty() {
            let half = 0.5 * system.span();
            SURFACE_POSITIONS.iter().map(|x| x * half).collect()
        } else {
            self.xa_grid.iter().map(|x| x / system.length).collect()
        }
    }

    /// Positions of a distant dividing surface in reduced units, in increasing order.
    fn distant_surfaces(&self, system: &Reduced) -> Vec<f64> {
        if self.xa_grid.is_empty() {
            let half = 0.5 * (system.wells[1] - system.wells[0]);
            DISTANT_POSITIONS.iter().map(|x| x * half).collect()
        } else {
            self.surfaces(system)
        }
    }
}

/// Stationary path of a branch and its contribution.
#[derive(Debug, Clone)]
pub struct BranchPath {
    pub branch: Branch,
    /// Number of branches with this contribution.
    pub multiplicity: usize,
    /// Imaginary time on the reactant side of the dividing surface.
    pub tau: f64,
    /// Action in the units of `hbar`.
    pub action: f64,
    /// Contribution of one branch to `c(0)` times the reactant partition function.
    pub c0_zr: f64,
    /// Contribution of one branch to the rate times the reactant partition function.
    pub rate_zr: Result<f64, NoRate>,
    /// Newton decrement at which the search for the path ended: its distance from the
    /// stationary point in standard deviations of the path fluctuations.
    pub residual: f64,
}

/// Branch without a value.
#[derive(Debug, Clone)]
pub struct RefusedBranch {
    pub branch: Branch,
    /// Number of branches that are equal to this one by symmetry.
    pub multiplicity: usize,
    pub reason: Refusal,
}

/// Output of [`any_coupling_na_rate`], [`lobatto_generalized_na_rate`] and
/// [`rpi_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedNaRate {
    /// Rate times the reactant partition function.
    pub rate_zr: f64,
    /// Rate over that of second order in the coupling, when the rate is the golden rule times
    /// this factor. The surface, its [`Self::paths`] and [`Self::c0_total`] then belong to a
    /// thousandth of the coupling. `None` for the rate of a surface at the coupling itself.
    pub growth: Option<f64>,
    /// Estimated relative error of [`Self::growth`], a part of [`Self::theory_error`].
    pub growth_error: Option<f64>,
    /// Relative change to another way to the rate, close to the limits between two of them.
    pub other_change: Option<f64>,
    /// The way that [`Self::other_change`] is about.
    pub other_way: Option<RateWay>,
    /// Number of levels of the reactant with an equal share that would give this rate, when it
    /// is the sum over their decays. A cold reactant has only one or two.
    ///
    /// [`Self::growth`] is then the mean growth of the levels. The surface, its path and all
    /// that is said about them belong to the rate that this one replaces. They are empty or not
    /// a number with a [`Self::path_refusal`].
    pub levels: Option<f64>,
    /// `ln` of the rates over this one when a level that decays within a vibration counts less,
    /// `1 - exp(-Gamma / once)` in a period, and when it counts more, with its whole width. For
    /// [`Self::levels`] of a bond, a molecule or a well with a bias.
    pub other_counts: Option<[f64; 2]>,
    /// Why no path has a rate, when the sum over the levels stands in for it.
    pub path_refusal: Option<Box<GeneralizedNaRefusal>>,
    /// Relative change that is already in [`Self::rate_zr`], from the sum over the paths to the
    /// rate. `None` unless the surface has only the golden rule and the coupling is weak, and
    /// with a given [`GeneralizedLobattoOptions::xa_grid`].
    ///
    /// The exact rate there is known better than the sum: the rate of second order in the
    /// coupling at a surface far out, times one minus [`Self::return_excess`] or, with an open
    /// well, one plus [`Self::next_order`] there, times one plus the smaller one of two numbers
    /// for the hops above the second. These are the Landau--Zener exponent and the change of the
    /// rate with the coupling. The rate moves towards this only as far as the difference
    /// exceeds what stays unknown of it.
    pub correction: Option<f64>,
    /// Difference to that better value which is still in the rate, relative to it. `None`
    /// where [`Self::correction`] does not apply.
    pub correction_left: Option<f64>,
    /// `c(0)` times the reactant partition function. The fluctuations inside the well of the
    /// product are a part of it. It is infinite when they exceed the range of `f64` or cancel,
    /// which happens for a strongly exothermic reaction at a distant surface.
    pub c0_total: f64,
    /// Position of the dividing surface, counted from [`Self::crossing`].
    pub x_alpha_star: f64,
    /// Position where the diabatic potentials cross, the centre of the dividing surface.
    pub crossing: f64,
    /// Part of the rate with two nuclear flux operators.
    pub rate_nn: f64,
    /// Part with one nuclear and one electronic flux operator.
    pub rate_ne_en: f64,
    /// Part with two electronic flux operators.
    pub rate_ee: f64,
    pub frac_nn: f64,
    pub frac_ne_en: f64,
    pub frac_ee: f64,
    /// Share of the paths without a rate in the sum of `|c(0)|`.
    pub neglected_fraction: f64,
    /// Share of the paths whose contribution to the rate is unknown in the sum of `|c(0)|`
    /// over the paths that change the state. The paths that stay on one state are not in
    /// this sum, because their time integral vanishes.
    pub unknown_fraction: f64,
    /// Smallest action, in units of `hbar`, by which a path with two nuclear flux operators
    /// and more than 1 % of the `c(0)` of the paths that change the state lies below the path
    /// at rest on the barrier. It is infinite without such a path.
    ///
    /// The rate becomes too large when this margin is small. For the model of the reference
    /// with `beta = 6`, it is 2 % below the exact rate at a margin of 3.0, 4 % above it at
    /// 2.3 and 13 % above it at 1.7. A margin below [`LEAST_DEPTH`] is refused.
    pub action_margin: f64,
    /// Estimated relative change of the rate by what the expansion around the paths leaves
    /// out: the minimum of `c(0)` in the imaginary time with the fluctuations, and diabatic
    /// potentials that are not harmonic over them. It is not in the rate. More than
    /// [`LARGEST_EXPANSION_CHANGE`] is refused when the value of `c(0)` at its minimum
    /// changes by as much.
    ///
    /// It is `None` when it is unknown: a larger change comes only from the width of `c(0)`
    /// around the minimum, which the estimate does not know well, or more than a tenth of
    /// the rate is from paths without such a minimum nearby. This happens close to the
    /// crossover, at very low temperature and for a strongly biased reaction. The anharmonic
    /// part of `c(0)` at the path is then refused when it is larger than the same limit.
    ///
    /// A path whose anharmonic part more than doubles `c(0)` is always refused, because the
    /// width can cancel it here and not in the exact rate.
    pub expansion_change: Option<f64>,
    /// Energy of the path with the largest part of the rate above the minimum of the reactant
    /// potential, in units of the zero-point energy of a harmonic well with the curvature
    /// there. It is `None` when this potential has no minimum near the guess.
    ///
    /// The integral over time makes the rate too small when this and
    /// [`Self::product_energy_ratio`] are below about 2.
    pub energy_ratio: Option<f64>,
    /// The same energy above the product potential where this is lowest behind the crossing,
    /// in the same unit. With a bias of one quantum the rate of harmonic wells is right
    /// although the path has hardly any energy in the reactant well.
    pub product_energy_ratio: Option<f64>,
    /// Next order of the integral over the time between the flux operators, relative to the
    /// rate, which has only the leading one. It is no correction: at low temperature the
    /// series does not converge. `None` when it is unknown.
    pub next_order: Option<f64>,
    /// Largest [`BranchPath::residual`].
    pub residual: f64,
    /// Contributions at `x_alpha_star`, without [`Self::correction`].
    pub paths: Vec<BranchPath>,
    /// Branches without a value at `x_alpha_star`.
    pub refused: Vec<RefusedBranch>,
    /// Elements of a panel on the mesh of the result.
    pub elems_per_panel: usize,
    /// Relative difference to the rate with elements of twice the length, at the same
    /// position of the dividing surface. `None` for elements of degree 1, where the
    /// number of beads belongs to the method.
    pub mesh_error: Option<f64>,
    /// Relative change of the rate with the position of the dividing surface, on which the
    /// exact rate does not depend. For a distant surface it is the largest change to the
    /// distances [`FARTHER_SURFACES`] times this one. For a surface near the crossing it is
    /// the change to the distant one, and `None` when that was not needed or not found.
    pub position_error: Option<f64>,
    /// Relative change of the rate from this dividing surface to the other one that holds as
    /// well: a distant one for a surface near the crossing, and the reverse. The exact rate does
    /// not depend on the surface. Both rates can have the same error, so the change is a sign
    /// of an error and no bound.
    ///
    /// It is `None` when only one of them holds, and for an [`Self::action_margin`] between 3
    /// and [`FAR_FROM_CROSSOVER`], where the distant one is not evaluated. It is also `None`
    /// when the distant one was taken because of the disagreement, see
    /// [`LARGEST_DISAGREEMENT`]: the rate near the crossing is wrong then.
    pub surface_change: Option<f64>,
    /// Estimated relative error of the integral over time, see [`Self::relative_error`].
    pub time_error: f64,
    /// Estimated relative error of the expansion around the paths, see
    /// [`Self::relative_error`].
    pub theory_error: f64,
    /// Part of the rate that its integral over one period of two closed wells does not have,
    /// from half a period before `t = 0` to half a period after it. It is negative for a rate
    /// that is too small. The correlation function comes back, and the rate is the integral of
    /// a Gaussian without an end. [`Self::next_order`] can vanish where this is 0.18. `None`
    /// when a well is open.
    pub return_excess: Option<f64>,
    /// Positions at which the diabatic potentials were evaluated, on all meshes.
    pub pot_evals: usize,
    /// Positions at which their second derivatives were evaluated. Every step uses
    /// them, so this is the same number.
    pub hess_evals: usize,
    /// Nodes of the ring on the mesh of the result.
    pub quad_nodes_per_instanton: usize,
}

/// Way to a rate of [`any_coupling_na_rate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateWay {
    /// The paths through a dividing surface at the coupling itself.
    Surface,
    /// The golden rule times its growth with the coupling.
    Growth,
    /// The sum over the levels of the reactant.
    Levels,
}

impl GeneralizedNaRate {
    /// How this rate was made.
    #[must_use]
    pub fn way(&self) -> RateWay {
        match (self.levels, self.growth) {
            (Some(_), _) => RateWay::Levels,
            (None, Some(_)) => RateWay::Growth,
            (None, None) => RateWay::Surface,
        }
    }

    /// Larger one of the energies of the path above the reactant and the product, over the
    /// zero-point energy.
    fn path_energy(&self) -> Option<f64> {
        let ratios = self.energy_ratio.zip(self.product_energy_ratio);
        ratios.map(|(reactant, product)| reactant.max(product))
    }

    /// Take the difference to `other` into the error, if it is the largest one so far.
    fn compare(&mut self, other: &Self) {
        let change = other.rate_zr / self.rate_zr - 1.0;
        if self
            .other_change
            .is_none_or(|last| last.abs() < change.abs())
        {
            self.other_change = Some(change);
            self.other_way = Some(other.way());
        }
    }

    /// Estimated relative error of the rate by the choice of the dividing surface: the largest
    /// one of [`Self::other_change`], [`Self::correction_left`], [`Self::surface_change`] and
    /// [`Self::position_error`]. The last two are about the rate before the
    /// [`Self::correction`], so they do not count when this is not zero. `None` without all four.
    #[must_use]
    pub fn surface_error(&self) -> Option<f64> {
        let corrected = self.correction.is_some_and(|taken| taken != 0.0);
        let before = [self.surface_change.map(f64::abs), self.position_error];
        let before = before.map(|change| change.filter(|_| !corrected));
        [self.other_change, self.correction_left]
            .map(|change| change.map(f64::abs))
            .into_iter()
            .chain(before)
            .flatten()
            .reduce(f64::max)
    }

    /// Estimated relative error of the rate against the exact one. It is an estimate and no
    /// bound.
    ///
    /// This is the sum of the parts from the surface ([`Self::surface_error`]), from the
    /// integral over time ([`Self::time_error`]), from the theory ([`Self::theory_error`]) and
    /// from the mesh ([`Self::mesh_error`]).
    ///
    /// The part of the time is the size of [`Self::next_order`], but at most 0.2, and 0.2 when
    /// it is unknown, or that of [`Self::return_excess`] when it is larger.
    ///
    /// The part of the theory is
    ///
    /// ```text
    /// 0.35 exp(-E / (hbar omega)) + 0.3 / m^2 + |expansion_change| + p / 2
    /// ```
    ///
    /// The first term is the shortfall of a path with an energy `E` of few quanta `hbar omega`
    /// above both wells, and the second one the surplus of a path with a small
    /// [`Self::action_margin`] `m`. Their two numbers come from a comparison with exact rates
    /// of double wells. The third one is its limit [`LARGEST_EXPANSION_CHANGE`] when it is
    /// unknown. The last one is there for a surface with only the golden rule, which misses
    /// that a path can hop back, with the Landau--Zener exponent `p` of the hop.
    ///
    /// Where a [`Self::correction`] applies, `p` is the larger one of its two numbers for the
    /// hops. When it is not zero, the part of the time is half of what it has for this.
    #[must_use]
    pub fn relative_error(&self) -> f64 {
        self.surface_error().unwrap_or(0.0)
            + self.time_error
            + self.theory_error
            + self.mesh_error.unwrap_or(0.0)
    }
}

/// Rate of a two-state model for any diabatic coupling `delta`, from instantons on
/// four panels of Gauss--Lobatto elements.
///
/// Positions count from the crossing of the diabatic states, and paths start from the minima
/// of the wells, which are searched from the guesses of the model.
///
/// The rate belongs to the position `x_alpha` with the smallest `ln c(0) + 0.3 x_alpha / X`,
/// where `X` is half the distance between the guesses for the two wells. The second term is
/// a cost for the distance from the crossing of the states. The expansion around the paths
/// loses a part of `c(0)` that grows with this distance. At strong coupling the rest hardly
/// depends on the position, and its minimum would lie close to the wells. The cost moves the
/// sharp minimum at weak coupling by little.
///
/// A position goes before all others when fewer of its branches are refused, and then when
/// the pairs of flux operators without a maximum in `tau` are at most 1 % of the `c(0)` of
/// the paths that change the state: a sum over fewer branches is no upper bound of the rate.
///
/// The solver looks for a distant surface when paths with an unknown rate are more than 1 %
/// of this `c(0)`, and close to the crossover, where [`GeneralizedNaRate::action_margin`] is
/// less than [`NEAR_CROSSOVER`] and the maximum of a pair of nuclear flux operators in `tau`
/// is flat. It also does above [`FAR_FROM_CROSSOVER`], and takes the distant surface there
/// when the two rates differ by more than a factor of [`LARGEST_DISAGREEMENT`]. It tries
/// [`DISTANT_POSITIONS`], or the given grid, for the first position with all of these:
///
/// - The rate is that of the golden rule. The paths hardly hop back
///   ([`LARGEST_HOP_EXPONENT`]), and the rate follows the square of the coupling, from a
///   comparison with a much weaker one ([`LARGEST_COUPLING_CHANGE`]).
/// - Nothing is missing. The rate stays within 1 % at [`FARTHER_SURFACES`] times the distance,
///   as the exact one does. The paths with an unknown rate are at most 1 % of `c(0)`, or
///   theirs changes by a factor of 10 or more over the same distance.
///
/// None of them is enough alone. Without such a position the surface near the crossing stays.
///
/// The solver also looks for a distant surface when the branches near the crossing fall too
/// differently in real time for one Gaussian ([`LARGEST_NEAR_SPREAD`]). Then, and with too many
/// paths with an unknown rate, the choice is between the distant surface and no rate, and the
/// limits of the first condition are [`LARGEST_SUBSTITUTE_EXPONENT`] and
/// [`LARGEST_SUBSTITUTE_CHANGE`], with a barrier for [`LARGEST_SUBSTITUTE_COUPLING`] and an
/// energy above [`LEAST_ENERGY_RATIO`].
///
/// The same holds close to the crossover, and above a high barrier where the next order of the
/// integral over time shows that the rate near the crossing is too large ([`LARGEST_SURPLUS`]).
/// Where such a sign is weaker, the two rates are compared as above [`FAR_FROM_CROSSOVER`], and
/// the exponent is at most [`LARGEST_DOUBTFUL_EXPONENT`].
///
/// Every branch needs a value at the surface of the rate, and at the farther ones that it is
/// compared with. The mesh is refined when one has none, unless its path needs more than
/// [`GeneralizedLobattoOptions::max_newton_iters`] steps.
///
/// The position is searched on a mesh of `elems_per_panel` elements. The rate is that of
/// a mesh with halved elements at this position. Both are refined until the two rates
/// differ by less than 0.5 %, which is [`GeneralizedNaRate::mesh_error`]. Halved elements
/// of the default degree have an error that is seven to nine times smaller, so the error
/// of the rate is about a seventh of this difference.
///
/// # Errors
///
/// - [`GeneralizedNaRefusal::Invalid`]: input outside its range, or a result that is not a
///   normal `f64`.
/// - [`GeneralizedNaRefusal::NoMaximum`]: branches that are more than 1 % of this `c(0)` have no
///   maximum in `tau`, or one that is less than `1.6 hbar` below the path at rest on the
///   barrier. This happens where the coupling leaves hardly a barrier, at temperatures
///   close to the crossover, and on a grid `xa_grid` that ends before the best position,
///   when no distant surface passes the checks.
/// - [`GeneralizedNaRefusal::Anharmonic`]: the potentials are not harmonic over the
///   fluctuations of the path, which would change the rate by more than 20 %.
/// - [`GeneralizedNaRefusal::ImaginaryTime`]: with its fluctuations, `c(0)` has its minimum
///   at another imaginary time, where the rate would be more than 20 % smaller.
/// - [`GeneralizedNaRefusal::NoDecay`]: two closed wells whose correlation function comes back
///   before it is gone, see [`LARGEST_RETURN`].
/// - [`GeneralizedNaRefusal::TimeIntegral`]: the next order of the integral over time is
///   larger than the rate, which happens at low temperature, or it is below minus
///   [`LARGEST_SURPLUS`] above a high barrier and no distant surface passes the checks.
/// - [`GeneralizedNaRefusal::TimeSpread`]: the branches near the crossing fall too differently
///   in real time for one Gaussian, and no distant surface passes the checks.
/// - [`GeneralizedNaRefusal::StrongCoupling`]: the best surface leaves only the golden rule, and
///   the coupling is too strong for it.
/// - [`GeneralizedNaRefusal::NoRate`]: no branch with a rate.
/// - [`GeneralizedNaRefusal::Unresolved`]: a branch without a value.
/// - [`GeneralizedNaRefusal::Mesh`]: 64 elements per panel do not resolve the rate.
pub fn lobatto_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    opts.check()?;
    let system = Reduced::new(model, beta, delta)?;
    let element = Element::new(opts.degree)?;
    let rules = Rules::new()?;
    let symmetry = match (opts.use_symmetry, model.is_symmetric()) {
        (false, _) => Symmetry::None,
        (true, false) => Symmetry::Transposition,
        (true, true) => Symmetry::Reflection,
    };
    let problem = |elements: usize| Problem {
        system,
        mesh: Mesh::new(elements, element.clone()),
        max_newton_iters: opts.max_newton_iters,
        tolerance: opts.grad_tol,
        ring_evaluations: Cell::new(0),
        coarse: Cell::new(false),
    };
    let grids = Grids {
        near: opts.surfaces(&system),
        distant: opts.distant_surfaces(&system),
    };
    let mut elements = opts.elems_per_panel;
    let mut evaluations = 0;
    loop {
        let mesh = problem(elements);
        let branches = Branches::new(&mesh, symmetry, &rules);
        let Choice {
            surface,
            distant,
            position_error,
            surface_change,
        } = branches.choose(&grids, opts.refine_xa)?;
        let hops_back = branches.hops_back(&surface);
        // A given position asks for the rate of this surface.
        let golden_limit = (opts.xa_grid.is_empty())
            .then(|| branches.golden_limit(&surface, &grids.distant))
            .flatten();
        evaluations += mesh.evaluations();
        let checks = |mesh_error| Checks {
            mesh_error,
            distant,
            position_error,
            surface_change,
            hops_back,
            golden_limit,
        };
        // On the mesh of the choice, because the exponent of the hop is smaller on a finer one
        // and has the same limit in both.
        let doubt = |surface: &Surface| {
            let reason = (!distant).then(|| Branches::new(&mesh, symmetry, &rules).doubt(surface));
            reason.flatten().map_or(Ok(()), Err)
        };
        let unresolved = |surface: Surface| GeneralizedNaRefusal::Unresolved {
            x_alpha: surface.x_alpha * system.length,
            refused: surface.refused,
        };
        if opts.degree == 1 {
            if surface.is_unresolved() {
                return Err(unresolved(surface));
            }
            doubt(&surface)?;
            return report(&mesh, &rules, surface, evaluations, checks(None));
        }
        let halved = problem(2 * elements);
        let finer = Branches::new(&halved, symmetry, &rules).at(surface.x_alpha);
        evaluations += halved.evaluations();
        let change = if mesh.coarse.get() || halved.coarse.get() {
            f64::INFINITY
        } else {
            finer.rate_change(&surface)
        };
        let missing = [&finer, &surface].into_iter().find(|s| s.is_unresolved());
        if change <= LARGEST_MESH_ERROR && missing.is_none() {
            doubt(&surface)?;
            let checks = checks(Some(change));
            return report(&halved, &rules, finer, evaluations, checks);
        }
        let finest = 4 * elements > MOST_ELEMENTS;
        // The next mesh starts from the finer one, where a search that stopped on the first one
        // can have a result.
        if let Some(surface) = missing.filter(|_| finest || finer.needs_steps()) {
            return Err(unresolved(surface.clone()));
        }
        if finest {
            return Err(GeneralizedNaRefusal::Mesh {
                elements: 2 * elements,
                change,
            });
        }
        elements *= 2;
    }
}

/// Rate from the primitive ring polymer with `n_beads` beads, a multiple of 4 and at
/// least 8, at the position `xa_fixed` or at the best position of the default grid.
///
/// # Errors
///
/// As for [`lobatto_generalized_na_rate`], without a check of the number of beads.
pub fn rpi_generalized_na_rate(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    delta: f64,
    n_beads: usize,
    xa_fixed: Option<f64>,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    if n_beads < 8 || n_beads % 4 != 0 {
        let error = SiError::value("n_beads must be a multiple of 4 and at least 8");
        return Err(error.into());
    }
    let opts = GeneralizedLobattoOptions {
        elems_per_panel: n_beads / 4,
        degree: 1,
        xa_grid: xa_fixed.into_iter().collect(),
        refine_xa: xa_fixed.is_none(),
        ..GeneralizedLobattoOptions::default()
    };
    lobatto_generalized_na_rate(model, beta, delta, &opts)
}

/// Relative changes of a rate, as in [`GeneralizedNaRate`], and whether its surface is distant.
struct Checks {
    mesh_error: Option<f64>,
    distant: bool,
    position_error: Option<f64>,
    surface_change: Option<f64>,
    hops_back: f64,
    golden_limit: Option<GoldenLimit>,
}

/// See [`GeneralizedNaRate::return_excess`].
fn return_excess(system: &Reduced, surface: &Surface) -> Option<f64> {
    let frequency = system.closed_frequency()?;
    let decay = decay_of_return(surface, frequency);
    Some(excess_of_period(decay, system.bias() / frequency))
}

/// One vibration of closed wells gives the correlation function `exp(-decay (1 - cos(w t)))`,
/// with this decay from its second derivative.
fn decay_of_return(surface: &Surface, frequency: f64) -> f64 {
    surface.time_width().0 / frequency.powi(2)
}

/// See [`GeneralizedNaRate::return_excess`].
///
/// The correlation function of one vibration is `exp(-decay (1 - cos s))` in the phase `s` of
/// the vibration, with the factor `exp(i quanta (s - sin s))` for a bias of so many quanta.
fn excess_of_period(decay: f64, quanta: f64) -> f64 {
    const STEPS: usize = 400;
    let end = PI.min(10.0 / decay.sqrt());
    let step = end / STEPS as f64;
    let value = |i: usize| {
        let s = i as f64 * step;
        rgsafemath_core::exp_certified(-decay * (1.0 - rgsafemath_core::cos_certified(s)))
            * rgsafemath_core::cos_certified(quanta * (s - rgsafemath_core::sin_certified(s)))
    };
    let inner: f64 = (1..STEPS).map(value).sum();
    let period = 2.0 * step * (inner + 0.5 * (value(0) + value(STEPS)));
    1.0 - period / (2.0 * PI / decay).sqrt()
}

/// See [`GeneralizedNaRate::next_order`].
///
/// The rate has the Gaussian `exp(-K t^2 / 2)` with the mean `K` of the second derivatives
/// `k` of the branches. For the flux `f - r t^2` of a branch the next order is
/// `f ((k - K)^2 3 / (8 K^2) + k_4 / (8 K^2) - 5 k_3^2 / (24 K^3)) + 3 r (k - K) / (2 K^2)`,
/// where the higher derivatives are those of the path of its pair.
fn next_order(problem: &Problem, surface: &Surface, rate: f64) -> Option<f64> {
    let (width, integral) = surface.time_width();
    let with_path = surface
        .paths
        .iter()
        .filter(|p| p.path.is_some() && p.rate.is_ok());
    // The integral over time can leave a pair without the branch that has its path.
    let mut unknown = surface.sum(|p| {
        let same_pair = |own: &Contribution| p.branch.flux == own.branch.flux;
        match p.rate {
            Ok(part) if !with_path.clone().any(same_pair) => (part / rate).abs(),
            _ => 0.0,
        }
    });
    let mut total = 0.0;
    for own in with_path {
        let same_pair = |p: &Contribution| p.branch.flux == own.branch.flux;
        let share = surface.sum(|p| match p.rate {
            Ok(rate) if same_pair(p) => rate,
            _ => 0.0,
        });
        if (share / rate).abs() <= LARGEST_GAP {
            continue;
        }
        let tolerance = [
            (NEXT_ORDER_TOLERANCE * 24.0 / 5.0 * width.powi(3)).sqrt(),
            NEXT_ORDER_TOLERANCE * 8.0 * width * width,
        ];
        let found = problem.higher_derivatives(own, surface.x_alpha, tolerance);
        let Some([third, fourth]) = found else {
            unknown += (share / rate).abs();
            continue;
        };
        let of_path = fourth / 8.0 - 5.0 * third * third / (24.0 * width);
        total += surface.sum(|p| {
            if !same_pair(p) {
                return 0.0;
            }
            let excess = -p.curvature - width;
            p.flux * (0.375 * excess * excess + of_path) + 1.5 * p.response * excess
        });
    }
    let size = integral * total / (width * width * rate);
    (unknown <= LARGEST_UNKNOWN_CHANGE).then_some(size)
}

/// See [`GeneralizedNaRate::energy_ratio`]. The path has no kinetic energy where it turns in
/// the reactant well.
fn energy_ratios(system: &Reduced, surface: &Surface) -> Option<[f64; 2]> {
    let part = |own: &Contribution| {
        surface.sum(|p| match p.rate {
            Ok(rate) if p.branch.flux == own.branch.flux => rate,
            _ => 0.0,
        })
    };
    let largest = surface
        .paths
        .iter()
        .filter(|p| p.path.is_some() && p.rate.is_ok())
        .max_by(|a, b| part(a).total_cmp(&part(b)))?;
    let turn = largest
        .path
        .iter()
        .flatten()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let [reactant, product] = system.states(turn).map(|state| state[0]);
    let energy = 0.5 * (reactant + product)
        - rgsafemath_core::hypot_certified(0.5 * (reactant - product), system.coupling);
    let well = system.reactant_well()?;
    let floors = [well.value, system.lowest_product()];
    Some(floors.map(|floor| 2.0 * (energy - floor) / well.frequency))
}

/// 1 for a path without energy above both wells, and 0 far above one of them. The ratios are to the
/// zero-point energy, half a quantum.
fn without_energy(energy_ratios: Option<[f64; 2]>) -> f64 {
    energy_ratios.map_or(1.0, |[reactant, product]| {
        rgsafemath_core::exp_certified(-0.5 * reactant.max(product))
    })
}

/// See [`GeneralizedNaRate::relative_error`].
fn theory_error(
    energy_ratios: Option<[f64; 2]>,
    margin: f64,
    expansion_change: Option<f64>,
    hops_back: f64,
) -> f64 {
    LOW_ENERGY_ERROR * without_energy(energy_ratios)
        + CROSSOVER_ERROR / (margin * margin)
        + expansion_change.map_or(LARGEST_EXPANSION_CHANGE, f64::abs)
        + hops_back
}

/// Convert the best surface to the units of the model.
fn report(
    problem: &Problem,
    rules: &Rules,
    surface: Surface,
    evaluations: usize,
    Checks {
        mesh_error,
        distant,
        position_error,
        surface_change,
        hops_back,
        golden_limit,
    }: Checks,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let (system, mesh) = (&problem.system, &problem.mesh);
    let x_alpha = surface.x_alpha * system.length;
    if !surface.paths.iter().any(|p| p.rate.is_ok()) {
        return Err(GeneralizedNaRefusal::NoRate {
            x_alpha,
            refused: surface.refused,
        });
    }
    let share = surface.hopping_share(Contribution::is_unknown);
    if share > LARGEST_GAP && !distant {
        let mut branches: Vec<Branch> = Vec::new();
        for path in surface.paths.iter().filter(|p| p.is_unknown()) {
            // A branch has two paths when a projection holds one of them.
            if !branches.contains(&path.branch) {
                branches.push(path.branch);
            }
        }
        return Err(GeneralizedNaRefusal::NoMaximum {
            branches,
            share,
            x_alpha,
        });
    }
    let rate = surface.sum(|p| p.rate.unwrap_or(0.0));
    let ln_correlation = surface.ln_correlation();
    // At a distant surface, paths without a part in the rate decide the sign of `c(0)`.
    let positive = distant || ln_correlation < f64::INFINITY;
    if !(rate > 0.0 && positive) {
        return Err(GeneralizedNaRefusal::Cancelled { x_alpha });
    }
    let excess = return_excess(system, &surface);
    if let Some(frequency) = system.closed_frequency() {
        let remaining = rgsafemath_core::exp_certified(-2.0 * decay_of_return(&surface, frequency));
        if remaining > LARGEST_RETURN {
            return Err(GeneralizedNaRefusal::NoDecay {
                remaining,
                half_period: PI / frequency * system.time,
            });
        }
    }
    let before = problem.evaluations();
    let expansion_change = expansion_change(problem, rules, &surface, rate)?;
    let next_order = next_order(problem, &surface, rate);
    let crossover = surface.action_margin() < CLEAR_OF_CROSSOVER;
    let too_large = |size: f64| size.abs() > LARGEST_NEXT_ORDER && !(crossover && size < 0.0);
    if let Some(size) = next_order.filter(|&size| too_large(size)) {
        return Err(GeneralizedNaRefusal::TimeIntegral { next_order: size });
    }
    let evaluations = evaluations + problem.evaluations() - before;

    let ln_time = rgsafemath_core::ln_certified(system.time);
    let ln_scale = surface.ln_scale();
    let c0_total = rgsafemath_core::exp_certified(ln_correlation - 2.0 * ln_time);
    let energy_ratios = energy_ratios(system, &surface);
    let theory_error = theory_error(
        energy_ratios,
        surface.action_margin(),
        expansion_change,
        golden_limit.map_or(hops_back, |limit| limit.hops_error()),
    );
    let returned = excess.map_or(0.0, f64::abs);
    let mut time_error = next_order.map_or(LARGEST_TIME_ERROR, f64::abs);
    time_error = time_error.min(LARGEST_TIME_ERROR).max(returned);
    let correction = golden_limit.map(|limit| {
        let whole = limit.correction();
        let time_left = 0.5 * limit.time_change.abs();
        let more = LOW_ENERGY_ERROR - LOW_ENERGY_UNCORRECTED;
        let left = theory_error - more * without_energy(energy_ratios) + time_left;
        let taken = whole.signum() * (whole.abs() - left).max(0.0);
        if taken != 0.0 {
            time_error = time_left;
        }
        (taken, (whole - taken) / (1.0 + taken))
    });
    let (correction, correction_left) = correction.unzip();
    let ln_rate = ln_scale - ln_time
        + rgsafemath_core::ln_certified(rate)
        + rgsafemath_core::ln1p_certified(correction.unwrap_or(0.0));
    let rate_zr = normal("the rate", ln_rate)?;
    let part = |electronic: usize| {
        let share = surface.sum(|p| match p.rate {
            Ok(value) if p.branch.electronic() == electronic => value,
            _ => 0.0,
        });
        share / rate
    };
    let (frac_nn, frac_ne_en, frac_ee) = (part(0), part(1), part(2));
    let paths = surface
        .paths
        .iter()
        .map(|p| BranchPath {
            branch: p.branch,
            multiplicity: p.multiplicity,
            tau: p.sigma * system.time,
            action: p.action * system.hbar(),
            c0_zr: p.flux * rgsafemath_core::exp_certified(p.ln_weight - 2.0 * ln_time),
            rate_zr: p
                .rate
                .map(|rate| rate * rgsafemath_core::exp_certified(p.ln_weight - ln_time)),
            residual: p.residual,
        })
        .collect();
    let residuals = surface.paths.iter().map(|p| p.residual);
    Ok(GeneralizedNaRate {
        rate_zr,
        growth: None,
        growth_error: None,
        other_counts: None,
        other_change: None,
        other_way: None,
        levels: None,
        path_refusal: None,
        correction,
        correction_left,
        c0_total,
        x_alpha_star: x_alpha,
        crossing: system.centre(),
        rate_nn: frac_nn * rate_zr,
        rate_ne_en: frac_ne_en * rate_zr,
        rate_ee: frac_ee * rate_zr,
        frac_nn,
        frac_ne_en,
        frac_ee,
        neglected_fraction: surface.share(|p| p.rate.is_err()),
        unknown_fraction: surface.hopping_share(|p| p.rate.is_err() && p.is_unknown()),
        action_margin: surface.action_margin(),
        expansion_change,
        energy_ratio: energy_ratios.map(|[reactant, _]| reactant),
        product_energy_ratio: energy_ratios.map(|[_, product]| product),
        next_order,
        residual: residuals.fold(0.0, f64::max),
        paths,
        refused: surface.refused,
        elems_per_panel: mesh.elements,
        mesh_error,
        position_error,
        surface_change,
        time_error,
        theory_error,
        return_excess: excess,
        pot_evals: evaluations,
        hess_evals: evaluations,
        quad_nodes_per_instanton: mesh.ring_nodes(),
    })
}

/// Anharmonic change of `c(0)` at the paths, and the path and the node with its largest part.
#[derive(Default)]
struct AtPath<'a> {
    sum: f64,
    largest: Option<(f64, &'a Contribution, usize)>,
}

impl<'a> AtPath<'a> {
    fn add(&mut self, change: f64, own: &'a Contribution, node: usize) {
        self.sum += change;
        if self.largest.map_or(true, |(most, ..)| change.abs() > most) {
            self.largest = Some((change.abs(), own, node));
        }
    }
}

/// Estimated relative change of the `rate` of a surface by what the expansion around its
/// paths leaves out.
fn expansion_change(
    problem: &Problem,
    rules: &Rules,
    surface: &Surface,
    rate: f64,
) -> Result<Option<f64>, GeneralizedNaRefusal> {
    let mut total = 0.0;
    let mut largest: Option<(f64, &Contribution, Change)> = None;
    let mut unknown = 0.0;
    let mut at_path = AtPath::default();
    let mut unknown_at_path = AtPath::default();
    for own in surface.paths.iter().filter(|p| p.path.is_some()) {
        let same_pair = |p: &Contribution| p.rate.is_ok() && p.branch.flux == own.branch.flux;
        let part = |p: &Contribution| p.rate.map_or(0.0, |r| if same_pair(p) { r } else { 0.0 });
        let share = surface.sum(part) / rate;
        if own.rate.is_err() || share.abs() <= LARGEST_GAP {
            continue;
        }
        let Some(found) = problem.expansion_change(own, surface.x_alpha, rules) else {
            unknown += share.abs();
            let path = own.path.as_deref().unwrap_or_default();
            let found = problem.anharmonicity(&own.branch, surface.x_alpha, own.sigma, path, rules);
            if let Ok(found) = found {
                unknown_at_path.add(
                    share * rgsafemath_core::expm1_certified(found.ln_change),
                    own,
                    found.node,
                );
            }
            continue;
        };
        at_path.add(
            share * rgsafemath_core::expm1_certified(found.anharmonic),
            own,
            found.node,
        );
        let change = share * rgsafemath_core::expm1_certified(found.ln_rate);
        total += change;
        if largest.map_or(true, |(most, ..)| change.abs() > most) {
            largest = Some((change.abs(), own, found));
        }
    }
    let anharmonic = |change: f64, own: &Contribution, node: usize| {
        let steps = problem.mesh.steps();
        // The nodes nearest in time to the projection on a well.
        let place = match (2 * node + steps) / (2 * steps) % 4 {
            1 => Place::ReactantWell,
            3 => Place::ProductWell,
            _ => Place::Barrier,
        };
        let x = own.path.as_ref().map_or(f64::NAN, |path| path[node]);
        GeneralizedNaRefusal::Anharmonic {
            change,
            place,
            x: x * problem.system.length,
        }
    };
    // Without a minimum of c(0) nearby, its value at the path still shows such wells.
    for (parts, largest) in [
        (unknown_at_path, LARGEST_EXPANSION_CHANGE),
        (at_path, LARGEST_ANHARMONIC_CHANGE),
    ] {
        if let Some((_, own, node)) = parts.largest.filter(|_| parts.sum.abs() > largest) {
            return Err(anharmonic(parts.sum, own, node));
        }
    }
    if total.abs() <= LARGEST_EXPANSION_CHANGE {
        return Ok((unknown <= LARGEST_UNKNOWN_CHANGE).then_some(total));
    }
    // Only the width can be the reason without a like change of the minimum.
    let supports = |found: &Change| {
        let minimum = rgsafemath_core::expm1_certified(found.ln_minimum);
        minimum * total.signum() > LARGEST_EXPANSION_CHANGE
    };
    let Some((_, own, found)) = largest.filter(|(.., found)| supports(found)) else {
        return Ok(None);
    };
    if 2.0 * found.anharmonic / found.ln_minimum < 1.0 {
        return Err(GeneralizedNaRefusal::ImaginaryTime {
            change: total,
            path: own.sigma,
            minimum: found.sigma,
        });
    }
    Err(anharmonic(total, own, found.node))
}

/// `exp(ln_value)`, or an error with the logarithm when it is no normal number.
fn normal(what: &str, ln_value: f64) -> Result<f64, SiError> {
    let value = rgsafemath_core::exp_certified(ln_value);
    if value.is_normal() {
        Ok(value)
    } else {
        Err(SiError::value(format!(
            "{what} is exp({ln_value:.6}), outside the range of f64"
        )))
    }
}
