//! Nonadiabatic instanton rates from the golden rule to the Born--Oppenheimer limit.
//!
//! The rate between two coupled diabatic states is a flux correlation function
//! through a generalized dividing surface (Zarotiadis, Lawrence and Richardson,
//! J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454). Its flux operator
//! has a nuclear part, the flux of state 0 at `x = x_alpha` and of state 1 at
//! `x = -x_alpha`, and an electronic part, the transitions inside
//! `[-x_alpha, x_alpha]`. Two flux operators and the projections on reactants and
//! products give 36 branches. Each contributes
//! ```text
//! k Z_R = sqrt(2 pi hbar / -S'') c(0),
//! ```
//! where the action `S` of its stationary path has a maximum in the imaginary time
//! `tau` between the flux operators. The position `x_alpha` is that with the smallest sum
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
//! and their part of the rate is unknown. At weak coupling a distant surface then gives the
//! golden rule, see [`lobatto_generalized_na_rate`]. Otherwise the rate is refused.
//!
//! For a one-dimensional model the module also has two exact rates, the
//! Born--Oppenheimer instanton, and the Marcus, Eyring and golden-rule rates. The exact
//! scattering rate has the energies above the asymptotes, and the exact rate from the
//! flux-side correlation function has all energies.

mod biased;
mod bo_instanton;
mod boundary;
mod branch;
mod closed_ring;
mod exponential;
mod flux_side;
mod half_ring;
mod limits;
mod mat2;
mod model;
mod nested;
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
use half_ring::Mesh;
use model::Reduced;
use nested::Rules;
use reference_element::Element;
use stationary::Problem;
use surface::{Branches, Choice, Contribution, Grids, Surface};

use crate::error::SiError;

pub use biased::{biased_golden_rule_rate_zr, BiasedDoubleHarmonic};
pub use bo_instanton::{bo_instanton_1d, bo_instanton_1d_rate_zr};
pub use branch::{Branch, Flux};
pub use flux_side::{exact_two_channel_flux_side_rate, ExactFluxSideOptions, ExactFluxSideRate};
pub use limits::{eyring_tst_rate_zr, golden_rule_analytic_rate_zr, marcus_rate_zr};
pub use model::{GeneralizedNaModel, ZarotiadisDoubleHarmonic};
pub use refusal::{GeneralizedNaRefusal, NoRate, Refusal};
pub use scattering::{
    exact_two_channel_scattering_rate, two_channel_cumulative_reaction_prob, ExactScatteringOptions,
};
pub use surface::{
    FARTHER_SURFACES, LARGEST_ANHARMONIC_ACTION, LARGEST_EXCESS, LARGEST_HOP_EXPONENT,
    REFINEMENT_DEGREE, SURFACE_COST,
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
/// 14 to 17 % too large at this depth, and up to 37 % with other distances of the wells at
/// a temperature close to the crossover.
pub const LEAST_DEPTH: f64 = 1.6;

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
    /// Largest number of Newton steps for one path.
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
            max_newton_iters: 50,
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

/// Output of [`lobatto_generalized_na_rate`] and [`rpi_generalized_na_rate`].
#[derive(Debug, Clone)]
pub struct GeneralizedNaRate {
    /// Rate times the reactant partition function.
    pub rate_zr: f64,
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
    /// Largest [`BranchPath::residual`].
    pub residual: f64,
    /// Contributions at `x_alpha_star`.
    pub paths: Vec<BranchPath>,
    /// Branches without a value at `x_alpha_star`.
    pub refused: Vec<RefusedBranch>,
    /// Elements of a panel on the mesh of the result.
    pub elems_per_panel: usize,
    /// Relative difference to the rate with elements of twice the length, at the same
    /// position of the dividing surface. `None` for elements of degree 1, where the
    /// number of beads belongs to the method.
    pub mesh_error: Option<f64>,
    /// Largest relative change of the rate to the dividing surfaces at the distances
    /// [`FARTHER_SURFACES`] times this one. `None` when [`Self::unknown_fraction`] is small
    /// at this position.
    pub position_error: Option<f64>,
    /// Positions at which the diabatic potentials were evaluated, on all meshes.
    pub pot_evals: usize,
    /// Positions at which their second derivatives were evaluated. Every step uses
    /// them, so this is the same number.
    pub hess_evals: usize,
    /// Nodes of the ring on the mesh of the result.
    pub quad_nodes_per_instanton: usize,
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
/// When paths with an unknown rate, among them those of a maximum that is too close to the
/// path at rest, are more than 1 % of this `c(0)`, the solver looks for a distant
/// surface, at [`DISTANT_POSITIONS`] or on the given grid, where they do not matter. The exact
/// rate does not depend on the position, so the rate has to stay within 1 % at
/// [`FARTHER_SURFACES`] times the distance, while `c(0)` of the paths with an unknown rate
/// changes by a factor of 10 or more. What is left there is the golden rule, so the coupling
/// has to be weak ([`LARGEST_HOP_EXPONENT`], [`LARGEST_EXCESS`]).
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
/// - [`GeneralizedNaRefusal::Anharmonic`]: over the fluctuations of a path, the potentials
///   differ from their quadratic expansion by an action above
///   [`LARGEST_ANHARMONIC_ACTION`]. This happens at low temperature in biased wells that are
///   not harmonic. A symmetric model is not checked near the crossing.
/// - [`GeneralizedNaRefusal::NoRate`]: no branch with a rate.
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
        let Choice {
            surface,
            position_error,
            anharmonic_action,
        } = Branches::new(&mesh, symmetry, &rules).choose(&grids, opts.refine_xa)?;
        evaluations += mesh.evaluations();
        let checks = |mesh_error| Checks {
            mesh_error,
            position_error,
            anharmonic_action: (!model.is_symmetric()).then_some(anharmonic_action),
        };
        if opts.degree == 1 {
            return report(&system, &mesh.mesh, surface, evaluations, checks(None));
        }
        let halved = problem(2 * elements);
        let finer = Branches::new(&halved, symmetry, &rules).at(surface.x_alpha);
        evaluations += halved.evaluations();
        let change = if mesh.coarse.get() || halved.coarse.get() {
            f64::INFINITY
        } else {
            finer.rate_change(&surface)
        };
        if change <= LARGEST_MESH_ERROR {
            let checks = checks(Some(change));
            return report(&system, &halved.mesh, finer, evaluations, checks);
        }
        if 4 * elements > MOST_ELEMENTS {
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

/// Relative changes of a rate, as in [`GeneralizedNaRate`].
struct Checks {
    mesh_error: Option<f64>,
    position_error: Option<f64>,
    /// Action by which the potentials are not harmonic, `None` for a symmetric model. Those of
    /// the reference are flat behind their minima, and their rates are kept at any temperature.
    anharmonic_action: Option<f64>,
}

/// Convert the best surface to the units of the model.
fn report(
    system: &Reduced,
    mesh: &Mesh,
    surface: Surface,
    evaluations: usize,
    Checks {
        mesh_error,
        position_error,
        anharmonic_action,
    }: Checks,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let x_alpha = surface.x_alpha * system.length;
    if !surface.paths.iter().any(|p| p.rate.is_ok()) {
        return Err(GeneralizedNaRefusal::NoRate {
            x_alpha,
            refused: surface.refused,
        });
    }
    let share = surface.hopping_share(Contribution::is_unknown);
    if share > LARGEST_GAP && position_error.is_none() {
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
    if let Some(action) = anharmonic_action.filter(|&a| a > LARGEST_ANHARMONIC_ACTION) {
        return Err(GeneralizedNaRefusal::Anharmonic { action, x_alpha });
    }
    let rate = surface.sum(|p| p.rate.unwrap_or(0.0));
    let ln_correlation = surface.ln_correlation();
    // At a distant surface, paths without a part in the rate decide the sign of `c(0)`.
    let positive = position_error.is_some() || ln_correlation < f64::INFINITY;
    if !(rate > 0.0 && positive) {
        return Err(GeneralizedNaRefusal::Cancelled { x_alpha });
    }

    let ln_time = system.time.ln();
    let ln_scale = surface.ln_scale();
    let rate_zr = normal("the rate", ln_scale - ln_time + rate.ln())?;
    let c0_total = (ln_correlation - 2.0 * ln_time).exp();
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
            c0_zr: p.flux * (p.ln_weight - 2.0 * ln_time).exp(),
            rate_zr: p.rate.map(|rate| rate * (p.ln_weight - ln_time).exp()),
            residual: p.residual,
        })
        .collect();
    let relevant = |p: &&Contribution| {
        surface.known_share(|other| other.branch.flux == p.branch.flux) > LARGEST_GAP
    };
    let depths = surface.paths.iter().filter(relevant).map(|p| p.depth);
    let residuals = surface.paths.iter().map(|p| p.residual);
    Ok(GeneralizedNaRate {
        rate_zr,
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
        action_margin: depths.fold(f64::INFINITY, f64::min),
        residual: residuals.fold(0.0, f64::max),
        paths,
        refused: surface.refused,
        elems_per_panel: mesh.elements,
        mesh_error,
        position_error,
        pot_evals: evaluations,
        hess_evals: evaluations,
        quad_nodes_per_instanton: mesh.ring_nodes(),
    })
}

/// `exp(ln_value)`, or an error with the logarithm when it is no normal number.
fn normal(what: &str, ln_value: f64) -> Result<f64, SiError> {
    let value = ln_value.exp();
    if value.is_normal() {
        Ok(value)
    } else {
        Err(SiError::value(format!(
            "{what} is exp({ln_value:.6}), outside the range of f64"
        )))
    }
}
