//! All branches at one dividing surface, and the choice of the surface.

use super::branch::{Branch, Flux, Symmetry};
use super::nested::Rules;
use super::reference_element::Element;
use super::stationary::{Problem, Stationary};
use super::{
    energy_ratios, next_order, return_excess, LEAST_ENERGY_RATIO, GeneralizedNaRefusal, NoRate, PI,
    Refusal, RefusedBranch, FAR_FROM_CROSSOVER, LARGEST_COUPLING_CHANGE, LARGEST_DISAGREEMENT,
    LARGEST_GAP, LARGEST_NEAR_SPREAD, LARGEST_SUBSTITUTE_CHANGE, LARGEST_SURPLUS,
    LARGEST_TIME_ERROR, LEAST_DEPTH, NEAR_CROSSOVER,
};
use crate::error::SiError;
use crate::quad::{barycentric_weights, lagrange_cardinals};

/// Cost of a surface at the wells, added to `ln c(0)` in proportion to `x_alpha`.
///
/// The expansion around one path loses a part of `c(0)` that grows with the distance
/// between the surfaces of the two states. In the model of the reference with
/// `beta = 6` and a coupling of 1.5 it is 1 % at the crossing, 4 % at 0.17 and 12 % at
/// 0.43 of the distance to the wells, and more at a stronger coupling, where the sum
/// that is left hardly depends on the position. Without the cost, the surface would go
/// far out there. A minimum at weak coupling is sharp and hardly moves.
pub const SURFACE_COST: f64 = 0.3;

/// Degree of the polynomial through the cost around its smallest value.
pub const REFINEMENT_DEGREE: usize = 8;

/// Largest amount by which the cost at the minimum of the polynomial may exceed
/// the smallest value that was computed. The polynomial does not describe the cost
/// when it is larger, for example because a path ends between the nodes.
const RESOLVED_MINIMUM: f64 = 1e-9;

/// Positions, relative to that of a distant surface, at which its rate has to be the same.
///
/// The rate can pass a flat maximum close to the crossing. With wells that differ by 0.7 of
/// the reorganization energy, it is 10 % too large there and changes by 1 % over a quarter
/// of the position, so the farthest of these surfaces has to be well beyond.
pub const FARTHER_SURFACES: [f64; 3] = [1.25, 1.5, 2.0];

/// Action margin below which the rate near the crossing is compared with a distant one
/// although it is not replaced. The rate steps by up to a factor of 2 at [`NEAR_CROSSOVER`],
/// and the step has to be in the error on both of its sides.
const CROSSOVER_BAND: f64 = 3.0;

/// Smallest change of `ln c(0)` of the paths with an unknown rate between a distant surface
/// and the farthest one that it is compared with, a factor of 10.
const LEAST_SHIFT: f64 = std::f64::consts::LN_10;

/// Largest Landau--Zener exponent of the hop at a distant surface.
///
/// Such a surface leaves only the golden rule, which misses that a reaction path can hop
/// back. The rate can then depend neither on the position nor, relative to the square of the
/// coupling, on the coupling, and still be many times the exact one. For double wells and
/// bonds with an exponent below this limit it was 0.82 to 1.06 times the exact one.
pub const LARGEST_HOP_EXPONENT: f64 = 0.2;

/// Largest Landau--Zener exponent of the hop at a distant surface that stands in for one near
/// the crossing without a reliable rate.
///
/// It is above [`LARGEST_HOP_EXPONENT`] because the choice is then between this rate and none.
/// For biased wells with a coupling of 0.1 to 1.5 and an exponent of 0.2 to 0.5 the rate was
/// 0.84 to 1.08 times the exact one. Above it the rate is too small by up to 40 %. These are
/// the exponents on a mesh of 4 elements for each panel. The speed at the crossing is that over
/// one element, so with twice as many the exponent is up to a fifth smaller.
pub const LARGEST_SUBSTITUTE_EXPONENT: f64 = 0.5;

/// The same limit where the rate near the crossing is only in doubt, and for a surface near the
/// crossing that has the golden rule alone.
///
/// Between the two limits such a rate near the crossing was 1.07 to 1.10 times the exact one, and
/// the distant one 0.86 to 0.89 times.
pub const LARGEST_DOUBTFUL_EXPONENT: f64 = 0.45;

/// Largest coupling at a distant surface that stands in for one near the crossing, relative to
/// the diabatic barrier above the higher of the two wells.
///
/// With hardly a barrier a path stays near the crossing for a long time, and the expansion
/// counts too many hops. For biased wells the rate was up to 1.11 times the exact one below
/// this limit, and up to 1.52 times above it, where the exact rate was 1.01 to 1.21 times the
/// golden rule. A surface within [`LARGEST_HOP_EXPONENT`] and
/// [`LARGEST_COUPLING_CHANGE`](super::LARGEST_COUPLING_CHANGE) needs no barrier.
pub const LARGEST_SUBSTITUTE_COUPLING: f64 = 0.5;

/// Largest next order of the integral over real time by the different widths of the
/// branches, relative to the rate.
///
/// This is the limit of [`LARGEST_EXPANSION_CHANGE`](super::LARGEST_EXPANSION_CHANGE) for
/// the other parts of the next order. The spread is at most 0.07 for bonds with one branch
/// that is flat in time. For biased wells where the rate was 1.9 to 4.9 times the golden rule
/// it is 0.37 to 4.4.
const LARGEST_TIME_SPREAD: f64 = 0.2;

/// Next order by the different widths above which the rate near the crossing has to agree with
/// that of a distant surface, if one holds, as above [`FAR_FROM_CROSSOVER`].
///
/// For 8 wells and bonds with a clear energy and a margin below 2.5 the distant rate was 0.91 to
/// 1.01 times the exact one, and that near the crossing 1.12 to 1.21 times.
const NOTICEABLE_SPREAD: f64 = 0.01;

/// Surplus of the rate by the next order of the integral over time above which the rate near the
/// crossing has to agree with that of a distant surface, if one holds.
const NOTICEABLE_SURPLUS: f64 = 0.2;

/// Relative difference of the widths of two branches on the same path, by rounding.
const SAME_WIDTH: f64 = 1e-6;

/// Factor from the coupling to one where the rate is of second order in it.
pub(super) const WEAKER: f64 = 1e-3;

/// Positions of the dividing surface that the solver tries, in increasing order.
pub(super) struct Grids {
    pub(super) near: Vec<f64>,
    pub(super) distant: Vec<f64>,
}

/// The dividing surface of a rate.
#[derive(Debug, Clone)]
pub(super) struct Choice {
    pub(super) surface: Surface,
    /// Whether it is far from the crossing, where paths with an unknown rate may be a
    /// relevant part of `c(0)`.
    pub(super) distant: bool,
    /// Largest relative change of the rate to the [`FARTHER_SURFACES`] of a distant surface,
    /// and the change to the distant surface for one near the crossing.
    pub(super) position_error: Option<f64>,
    /// Relative change of the rate to the other surface, near the crossing or distant, when
    /// that one holds too.
    pub(super) surface_change: Option<f64>,
}

/// What the exact golden rule says about the rate of a surface that has only this rule, see
/// [`Branches::golden_limit`].
#[derive(Debug, Clone, Copy)]
pub(super) struct GoldenLimit {
    /// Rate of second order in the coupling at a surface far out, relative to that at this one.
    pub(super) farther: f64,
    /// Relative change of the rate far out by what its integral over time leaves out.
    pub(super) time_change: f64,
    /// Relative change of the rate by the orders of the coupling above the second.
    pub(super) coupling_change: f64,
    /// Landau--Zener exponent of the hop.
    pub(super) hop_exponent: f64,
}

impl GoldenLimit {
    /// Relative change of the rate to the best value that is known at weak coupling.
    ///
    /// The smaller number of hops counts: where the rate changes faster with the coupling than
    /// the exponent, the expansion counts too many of them.
    pub(super) fn correction(&self) -> f64 {
        let hops = self.coupling_change.min(self.hop_exponent);
        self.farther * (1.0 + self.time_change) * (1.0 + hops) / (1.0 + self.coupling_change) - 1.0
    }

    /// Error of the number of hops, half of the larger one.
    pub(super) fn hops_error(&self) -> f64 {
        0.5 * self.coupling_change.abs().max(self.hop_exponent)
    }
}

/// Contribution of one stationary path of a branch in reduced units.
#[derive(Debug, Clone)]
pub(super) struct Contribution {
    pub(super) branch: Branch,
    /// Number of branches with this value.
    pub(super) multiplicity: usize,
    pub(super) sigma: f64,
    pub(super) action: f64,
    /// `c(0)` and the rate are `flux` and `rate` times `exp(ln_weight)`.
    pub(super) ln_weight: f64,
    pub(super) flux: f64,
    /// It is zero until [`Surface::integrate_time`].
    pub(super) rate: Result<f64, NoRate>,
    /// See [`Fluctuation`](super::prefactor::Fluctuation).
    pub(super) response: f64,
    pub(super) curvature: f64,
    /// Action below the path at rest on the barrier, for a pair of nuclear flux operators
    /// with a maximum in `tau`. It is infinite for all others.
    pub(super) depth: f64,
    /// Distance from the stationary point in standard deviations of the fluctuations.
    pub(super) residual: f64,
    /// The path, for the branch that it is stationary for.
    pub(super) path: Option<Vec<f64>>,
}

impl Contribution {
    /// Whether the part of the rate from this path is unknown.
    ///
    /// A path that lies less than [`LEAST_DEPTH`] below the path at rest has no maximum of
    /// its own.
    pub(super) fn is_unknown(&self) -> bool {
        match self.rate {
            Ok(_) => self.depth < LEAST_DEPTH,
            Err(reason) => reason != NoRate::OneState,
        }
    }
}

/// Sum over the branches at one dividing surface.
#[derive(Debug, Clone)]
pub(super) struct Surface {
    pub(super) x_alpha: f64,
    pub(super) paths: Vec<Contribution>,
    pub(super) refused: Vec<RefusedBranch>,
}

impl Surface {
    /// Smallest [`Contribution::depth`] among the pairs of flux operators that matter.
    pub(super) fn action_margin(&self) -> f64 {
        let relevant = |p: &&Contribution| {
            self.known_share(|other| other.branch.flux == p.branch.flux) > LARGEST_GAP
        };
        let depths = self.paths.iter().filter(relevant).map(|p| p.depth);
        depths.fold(f64::INFINITY, f64::min)
    }

    /// Integrate the correlation function over real time, with one Gaussian for the sum over
    /// the paths with a rate.
    ///
    /// The value and the second derivative of this sum at `t = 0` are exact. A Gaussian for
    /// every branch has them too, but the one of a branch becomes infinitely wide where its
    /// own second derivative goes through zero, and the rate had a narrow peak there.
    ///
    /// The sum is no Gaussian when the second derivatives are too different. The paths whose
    /// part falls most slowly or grows then have no known rate, one pair of flux operators
    /// after the other, until the rest is one.
    fn integrate_time(&mut self) {
        while self.known().next().is_some() {
            let (width, integral) = self.time_width();
            if width > 0.0 && self.time_spread(width) <= LARGEST_TIME_SPREAD {
                for path in self.paths.iter_mut().filter(|p| p.rate.is_ok()) {
                    path.rate = Ok((path.flux - path.response / width) * integral);
                }
                return;
            }
            let slowest = self.known().map(|p| p.curvature);
            let slowest = slowest.fold(f64::NEG_INFINITY, f64::max);
            let limit = slowest - SAME_WIDTH * slowest.abs();
            for path in self.paths.iter_mut().filter(|p| p.rate.is_ok()) {
                if path.curvature >= limit {
                    path.rate = Err(NoRate::NoMaximum);
                }
            }
        }
    }

    /// Second derivative of minus the action by the imaginary time, as the mean over the
    /// paths with a rate, and the integral of the Gaussian in real time that it gives.
    pub(super) fn time_width(&self) -> (f64, f64) {
        let width = -self.sum(|p| p.flux * p.curvature) / self.sum(|p| p.flux);
        (width, (2.0 * PI / width).sqrt())
    }

    /// Next order of the integral of the paths with a rate over real time by the spread of
    /// their second derivatives `k` about the mean `K = width`.
    ///
    /// The integral of `exp(-k t^2 / 2)` is that of `exp(-K t^2 / 2)` times
    /// `1 - (k - K) / (2 K) + 3 (k - K)^2 / (8 K^2)`, and the mean of the second term is zero.
    fn time_spread(&self, width: f64) -> f64 {
        let square = |p: &Contribution| p.flux.abs() * (p.curvature / width + 1.0).powi(2);
        0.375 * self.sum(square) / self.sum(|p| p.flux).abs()
    }

    /// The paths that change the state.
    fn hopping(&self) -> impl Iterator<Item = &Contribution> + Clone {
        let stays = |p: &&Contribution| p.rate == Err(NoRate::OneState);
        self.paths.iter().filter(move |p| !stays(p))
    }

    /// The paths with a rate.
    fn known(&self) -> impl Iterator<Item = &Contribution> + Clone {
        self.paths.iter().filter(|p| p.rate.is_ok())
    }

    /// Largest exponent of the paths with a rate.
    ///
    /// The fluctuations inside the well of the product can be larger by more than the range
    /// of `f64`.
    pub(super) fn ln_scale(&self) -> f64 {
        largest_exponent(self.known())
    }

    /// Sum of `value * exp(ln_weight - ln_scale)` over all branches with a rate.
    pub(super) fn sum(&self, value: impl Fn(&Contribution) -> f64) -> f64 {
        scaled_sum(self.known(), value)
    }

    /// `ln` of the sum of `|c(0)|` over the paths without a rate that change the state.
    fn ln_unknown(&self) -> f64 {
        let unknown = self.hopping().filter(|p| p.rate.is_err());
        largest_exponent(unknown.clone())
            + rgsafemath_core::ln_certified(scaled_sum(unknown, |p| p.flux.abs()))
    }

    /// Whether branches without a value are missing from the rate.
    pub(super) fn is_unresolved(&self) -> bool {
        !self.refused.is_empty() && self.known().next().is_some()
    }

    /// Whether the number of Newton steps was too small for a branch. A finer mesh does not
    /// help then.
    pub(super) fn needs_steps(&self) -> bool {
        let short = |r: &RefusedBranch| matches!(r.reason, Refusal::NotConverged { .. });
        self.refused.iter().any(short)
    }

    /// Share of the paths that are `chosen` in the sum of `|c(0)|` of those with a rate.
    pub(super) fn known_share(&self, chosen: impl Fn(&Contribution) -> bool) -> f64 {
        self.sum(|p| if chosen(p) { p.flux.abs() } else { 0.0 }) / self.sum(|p| p.flux.abs())
    }

    /// `ln c(0)` with the paths that stay on one state, infinite when the sum is not
    /// positive.
    pub(super) fn ln_correlation(&self) -> f64 {
        let sum = scaled_sum(self.paths.iter(), |p| p.flux);
        if sum > 0.0 {
            largest_exponent(self.paths.iter()) + rgsafemath_core::ln_certified(sum)
        } else {
            f64::INFINITY
        }
    }

    /// `ln` of the rate in reduced units, `None` without a positive one.
    fn ln_rate(&self) -> Option<f64> {
        let rate = self.sum(|p| p.rate.unwrap_or(0.0));
        (rate > 0.0).then(|| self.ln_scale() + rgsafemath_core::ln_certified(rate))
    }

    /// Relative change of the rate from this surface to `other`. It is zero when neither
    /// has a rate, and infinite when one of them has none.
    pub(super) fn rate_change(&self, other: &Self) -> f64 {
        match (self.ln_rate(), other.ln_rate()) {
            (Some(before), Some(after)) => rgsafemath_core::expm1_certified(after - before).abs(),
            (None, None) => 0.0,
            _ => f64::INFINITY,
        }
    }

    /// Share in the sum of `|c(0)|` of the paths that are `chosen`.
    pub(super) fn share(&self, chosen: impl Fn(&Contribution) -> bool) -> f64 {
        let part = |p: &Contribution| if chosen(p) { p.flux.abs() } else { 0.0 };
        scaled_sum(self.paths.iter(), part) / scaled_sum(self.paths.iter(), |p| p.flux.abs())
    }

    /// The same share without the paths that stay on one state.
    ///
    /// Those have no part in the rate. They would hide a gap at weak coupling, where they
    /// are nearly all of `c(0)`.
    pub(super) fn hopping_share(&self, chosen: impl Fn(&Contribution) -> bool) -> f64 {
        let all = scaled_sum(self.hopping(), |p| p.flux.abs());
        if all > 0.0 {
            let part = |p: &Contribution| if chosen(p) { p.flux.abs() } else { 0.0 };
            scaled_sum(self.hopping(), part) / all
        } else {
            0.0
        }
    }

    /// Number of branches without a value, and whether the paths with an unknown part of the
    /// rate are a relevant part of `c(0)`.
    fn gaps(&self) -> (usize, bool) {
        let unclear = |p: &Contribution| p.rate != Err(NoRate::Held) && p.is_unknown();
        (
            self.refused.iter().map(|r| r.multiplicity).sum(),
            self.hopping_share(unclear) > LARGEST_GAP,
        )
    }

    fn refuse(&mut self, branch: Branch, multiplicity: usize, reason: Refusal) {
        self.refused.push(RefusedBranch {
            branch,
            multiplicity,
            reason,
        });
    }

    fn refuse_pair(&mut self, (flux, multiplicity): ([Flux; 2], usize), reason: &Refusal) {
        for branch in Branch::with_flux(flux) {
            self.refuse(branch, multiplicity, reason.clone());
        }
    }
}

fn largest_exponent<'a>(paths: impl Iterator<Item = &'a Contribution>) -> f64 {
    paths.map(|p| p.ln_weight).fold(f64::NEG_INFINITY, f64::max)
}

/// Sum of `value * exp(ln_weight)` over the branches of `paths`, divided by its largest
/// exponential.
fn scaled_sum<'a>(
    paths: impl Iterator<Item = &'a Contribution> + Clone,
    value: impl Fn(&Contribution) -> f64,
) -> f64 {
    let scale = largest_exponent(paths.clone());
    paths
        .map(|p| {
            p.multiplicity as f64 * value(p) * rgsafemath_core::exp_certified(p.ln_weight - scale)
        })
        .sum()
}

/// The branches of a problem.
pub(super) struct Branches<'a> {
    problem: &'a Problem<'a>,
    /// Pairs of flux operators that are not equal by symmetry.
    pairs: Vec<([Flux; 2], usize)>,
    symmetry: Symmetry,
    rules: &'a Rules,
}

impl<'a> Branches<'a> {
    pub(super) fn new(problem: &'a Problem<'a>, symmetry: Symmetry, rules: &'a Rules) -> Self {
        Self {
            problem,
            pairs: Flux::pairs(symmetry),
            symmetry,
            rules,
        }
    }

    /// Evaluate all branches at `x_alpha`.
    ///
    /// The four branches of a pair of flux operators differ in the diabatic states
    /// that the projections keep. Behind the dividing surface the two states of a
    /// projection add up to the unit matrix, and the share of the state of the
    /// other well changes slowly along the path. The path is therefore that of the
    /// branch with the states of the wells, and the other three are factors in its
    /// prefactor. An action of their own diverges where such a share grows as fast
    /// as the spring energy, which is no property of the rate.
    ///
    /// Every pair has its own `sigma` at the maximum of its action. A pair without a
    /// maximum counts in `c(0)` at the mean `sigma` of the others and has no rate.
    ///
    /// Two nuclear flux operators on one state also have a path that stays on this
    /// state, where the projection on the other well holds it on the dividing
    /// surface. It has no change of the electronic state, so it dominates `c(0)` at
    /// small coupling and pushes the surface away from the crossing. Its time
    /// integral vanishes. At a coupling that leaves hardly a barrier, such a path visits
    /// the other state on its way, and its part of the rate is unknown.
    pub(super) fn at(&self, x_alpha: f64) -> Surface {
        let mut out = Surface {
            x_alpha,
            paths: Vec::new(),
            refused: Vec::new(),
        };
        let present = |flux: [Flux; 2]| !Branch::of_wells(flux).vanishes(x_alpha);
        let pairs = || {
            self.pairs
                .iter()
                .copied()
                .filter(|&(flux, _)| present(flux))
        };
        let mut without_maximum = Vec::new();
        for pair in pairs() {
            let own = Branch::of_wells(pair.0);
            let bounds = own.bounds(x_alpha);
            let seed = self.problem.seed(&own, &bounds);
            match self.problem.summit(&own, &bounds, &seed) {
                Ok(Some(top)) => self.add_pair(&mut out, pair, &top, Ok(())),
                Ok(None) | Err(Refusal::Free) => without_maximum.push(pair),
                Err(reason) => out.refuse_pair(pair, &reason),
            }
        }
        out.integrate_time();
        let common = self.common_time(&out);
        for pair in without_maximum {
            let own = Branch::of_wells(pair.0);
            let bounds = own.bounds(x_alpha);
            let seed = self.problem.seed(&own, &bounds);
            match self.problem.rest(&own, &bounds, common, seed) {
                Ok(path) => self.add_pair(&mut out, pair, &path, Err(NoRate::NoMaximum)),
                Err(reason) => out.refuse_pair(pair, &reason),
            }
        }
        for (flux, multiplicity) in pairs() {
            let Some(branch) = Branch::on_one_state(flux) else {
                continue;
            };
            let other_well = if branch.own_states()[0] { 3 } else { 1 };
            let bounds = branch.bounds(x_alpha);
            let seed = self.problem.seed(&branch, &bounds);
            let found = self
                .problem
                .rest(&branch, &bounds, common, seed)
                .and_then(|path| Ok((self.problem.excursions(&branch, &path)?, path)));
            match found {
                Ok((excursions, path)) if path.held[other_well] => {
                    let reason = if excursions > 0.5 {
                        NoRate::Held
                    } else {
                        NoRate::OneState
                    };
                    let value = (Err(reason), f64::INFINITY);
                    self.add(&mut out, (branch, multiplicity), &path, value, 1.0);
                }
                // The path has left the surface on the way to that of the pair.
                Ok(_) => {}
                Err(reason) => out.refuse(branch, multiplicity, reason),
            }
        }
        out
    }

    /// Mean `sigma` of the paths with a rate. It is 1/2 for a symmetric model,
    /// where every path has a mirror image.
    fn common_time(&self, surface: &Surface) -> f64 {
        let weight = |p: &Contribution| p.rate.map_or(0.0, |_| p.flux.abs());
        let total = surface.sum(weight);
        if self.symmetry == Symmetry::Reflection || total == 0.0 {
            0.5
        } else {
            surface.sum(|p| weight(p) * p.sigma) / total
        }
    }

    /// Add the four branches of a pair of flux operators on their common path.
    ///
    /// The branch with one state at all vertices also has an amplitude without any change
    /// of the state. It belongs to the path that stays on this state and has no part in the
    /// rate, but it does not become smaller with the coupling. Only the rest counts here.
    fn add_pair(
        &self,
        surface: &mut Surface,
        (flux, multiplicity): ([Flux; 2], usize),
        point: &Stationary,
        rate: Result<(), NoRate>,
    ) {
        let own = Branch::of_wells(flux);
        let rate = match self.problem.crosses(point) {
            Ok(true) => rate,
            Ok(false) => Err(NoRate::OneWell),
            Err(reason) => {
                surface.refuse_pair((flux, multiplicity), &reason);
                return;
            }
        };
        let depth = if rate.is_ok() && own.electronic() == 0 {
            self.problem.depth(point, &own.bounds(surface.x_alpha))
        } else {
            f64::INFINITY
        };
        for branch in Branch::with_flux(flux) {
            let part = if Branch::on_one_state(flux) == Some(branch) {
                self.problem.excursions(&branch, point)
            } else {
                Ok(1.0)
            };
            match part {
                Ok(part) => self.add(surface, (branch, multiplicity), point, (rate, depth), part),
                Err(reason) => surface.refuse(branch, multiplicity, reason),
            }
        }
    }

    /// Add `part` of the value of a branch at `point`.
    fn add(
        &self,
        surface: &mut Surface,
        (branch, multiplicity): (Branch, usize),
        point: &Stationary,
        (rate, depth): (Result<(), NoRate>, f64),
        part: f64,
    ) {
        match self
            .problem
            .fluctuation(&branch, surface.x_alpha, point, self.rules)
        {
            Ok(value) => surface.paths.push(Contribution {
                branch,
                multiplicity,
                sigma: point.ring.sigma,
                action: value.action,
                ln_weight: value.ln_weight + rgsafemath_core::ln_certified(part),
                flux: value.flux,
                rate: rate.map(|()| 0.0),
                response: value.response,
                curvature: value.curvature,
                depth,
                residual: point.residual,
                path: (branch == point.branch).then(|| point.ring.path.clone()),
            }),
            Err(reason) => surface.refuse(branch, multiplicity, reason),
        }
    }

    /// `ln c(0)` with [`SURFACE_COST`].
    fn cost(&self, surface: &Surface) -> f64 {
        let half = 0.5 * self.problem.system.span();
        surface.ln_correlation() + SURFACE_COST * surface.x_alpha / half
    }

    /// A surface with fewer gaps comes first, then the one with the smaller cost. The
    /// sum over fewer branches is no upper bound.
    fn precedes(&self, surface: &Surface, other: &Surface) -> bool {
        match surface.gaps().cmp(&other.gaps()) {
            std::cmp::Ordering::Equal => self.cost(surface) < self.cost(other),
            order => order.is_lt(),
        }
    }

    /// Surfaces at increasing positions.
    ///
    /// They end where a path with a relevant part of `c(0)` slides off the dividing
    /// surface. The sum misses this part from there on.
    fn outwards(&self, positions: impl Iterator<Item = f64>) -> Vec<Surface> {
        let mut out: Vec<Surface> = Vec::new();
        for x in positions {
            let next = self.at(x);
            let held = |surface: &Surface| surface.hopping_share(|p| p.rate == Err(NoRate::Held));
            if held(&next) == 0.0 && out.last().is_some_and(|last| held(last) > LARGEST_GAP) {
                break;
            }
            out.push(next);
        }
        out
    }

    /// The surface of the rate: that with the smallest cost, or a distant one when paths
    /// with an unknown rate are a relevant part of `c(0)` there, when the maximum of the
    /// action is so flat, or the widths in real time are so different, that the integral over
    /// time is too large, or when the rate differs from that of the distant one by more than
    /// [`LARGEST_DISAGREEMENT`] far from the crossover.
    pub(super) fn choose(&self, grids: &Grids, refine: bool) -> Result<Choice, SiError> {
        let near = self.best(&grids.near, refine)?;
        let gap = near.hopping_share(Contribution::is_unknown) > LARGEST_GAP;
        let margin = near.action_margin();
        let spread = self.spread(&near);
        let surplus = if gap { 0.0 } else { self.surplus(&near) };
        let unreliable = gap
            || margin < NEAR_CROSSOVER
            || spread > LARGEST_NEAR_SPREAD
            || surplus > LARGEST_SURPLUS;
        let noticeable = spread > NOTICEABLE_SPREAD || surplus > NOTICEABLE_SURPLUS;
        let compared = margin > FAR_FROM_CROSSOVER || noticeable;
        let limit = if unreliable {
            LARGEST_SUBSTITUTE_EXPONENT
        } else if noticeable {
            LARGEST_DOUBTFUL_EXPONENT
        } else {
            LARGEST_HOP_EXPONENT
        };
        let distant = (unreliable || compared || margin < CROSSOVER_BAND)
            .then(|| self.distant(&grids.distant, limit))
            .flatten();
        let mut change = None;
        if let Some(distant) = distant {
            let rates = near.ln_rate().zip(distant.surface.ln_rate());
            let differ = |(near, far): (f64, f64)| {
                (near - far).abs() > rgsafemath_core::ln_certified(LARGEST_DISAGREEMENT)
            };
            if unreliable || (compared && rates.is_none_or(differ)) {
                let holds = !gap && !compared && !near.is_unresolved();
                let rates = rates.filter(|_| holds);
                return Ok(Choice {
                    surface_change: rates
                        .map(|(near, far)| rgsafemath_core::expm1_certified(near - far)),
                    ..distant
                });
            }
            if !distant.surface.is_unresolved() {
                change = rates.map(|(near, far)| rgsafemath_core::expm1_certified(far - near));
            }
        }
        Ok(Choice {
            surface: near,
            distant: false,
            position_error: change.map(f64::abs),
            surface_change: change,
        })
    }

    /// Estimated part of the rate that hops back, relative to it, at a surface that has only
    /// the golden rule: no pair of nuclear flux operators matters there.
    pub(super) fn hops_back(&self, surface: &Surface) -> f64 {
        if surface.action_margin() < f64::INFINITY {
            return 0.0;
        }
        0.5 * self.hop_exponent(surface)
    }

    /// First surface of `grid` with the golden rule, from which on the rate stays the same.
    ///
    /// The exact rate does not depend on the position of the surface. When the sum over the
    /// paths with a rate does not either, the part that is missing cannot depend on it. The
    /// paths with an unknown rate have a `c(0)` that changes by orders of magnitude over the
    /// same distance, so they have no part in the rate. When they are few, nothing is missing.
    ///
    /// A branch without a value would be in none of these sums. Without a surface where each
    /// one has a value, there and at the farther positions, the result is the first one that
    /// is [unresolved](Surface::is_unresolved).
    ///
    /// The exponent of the hop is at most `limit`. The other limits for the golden rule are wider
    /// too when it is above [`LARGEST_HOP_EXPONENT`].
    fn distant(&self, grid: &[f64], limit: f64) -> Option<Choice> {
        let mut unresolved = None;
        let found = grid.iter().filter(|&&x| x > 0.0).find_map(|&x| {
            let surface = self.at(x);
            let shallow = surface.known_share(Contribution::is_unknown);
            if !(shallow <= LARGEST_GAP && self.is_golden(&surface, limit)) {
                return None;
            }
            let mut largest = 0.0_f64;
            let mut shift = 0.0;
            let mut missing = surface.is_unresolved().then(|| surface.clone());
            for farther in FARTHER_SURFACES {
                let other = self.at(farther * x);
                largest = largest.max(surface.rate_change(&other));
                if largest > LARGEST_GAP {
                    return None;
                }
                shift = (other.ln_unknown() - surface.ln_unknown()).abs();
                if missing.is_none() && other.is_unresolved() {
                    missing = Some(other);
                }
            }
            let position_error = Some(largest);
            if let Some(surface) = missing {
                unresolved.get_or_insert(Choice {
                    surface,
                    distant: true,
                    position_error,
                    surface_change: None,
                });
                return None;
            }
            let few = surface.hopping_share(Contribution::is_unknown) <= LARGEST_GAP;
            (few || shift >= LEAST_SHIFT).then_some(Choice {
                surface,
                distant: true,
                position_error,
                surface_change: None,
            })
        });
        found.or(unresolved)
    }

    /// Whether the rate of a distant surface is that of the golden rule and holds, with an
    /// exponent of the hop up to `limit`.
    fn is_golden(&self, surface: &Surface, limit: f64) -> bool {
        let exponent = self.hop_exponent(surface);
        if exponent > limit {
            return false;
        }
        let change = self.coupling_change(surface);
        let system = &self.problem.system;
        let golden = exponent <= LARGEST_HOP_EXPONENT && change <= LARGEST_COUPLING_CHANGE;
        golden
            || limit > LARGEST_HOP_EXPONENT
                && change <= LARGEST_SUBSTITUTE_CHANGE
                && system.coupling <= LARGEST_SUBSTITUTE_COUPLING * system.barrier()
                && !self.is_cold(surface)
    }

    /// Whether the path has so little energy that the rate is too small.
    fn is_cold(&self, surface: &Surface) -> bool {
        let energies = energy_ratios(&self.problem.system, surface);
        energies.is_some_and(|[reactant, product]| reactant.max(product) < LEAST_ENERGY_RATIO)
    }

    /// Next order of the integral over real time by the different widths of the branches. It is
    /// zero where it does not show that the rate is too large.
    ///
    /// Close to the crossover the limit is [`NEAR_CROSSOVER`]. For a path with little energy the
    /// rate of a distant surface is too small, down to 0.77 times the exact one, and that near
    /// the crossing is the better one at every spread.
    fn spread(&self, surface: &Surface) -> f64 {
        let without_rate = surface.known().next().is_none();
        if without_rate || surface.action_margin() < NEAR_CROSSOVER || self.is_cold(surface) {
            return 0.0;
        }
        surface.time_spread(surface.time_width().0)
    }

    /// Part of the rate by which the next order of the integral over time shows it to be too
    /// large, and zero where it does not show this.
    ///
    /// The correlation function of a path whose action has a flat maximum in the imaginary time
    /// falls faster in real time than its Gaussian. The next order is a term of an expansion in
    /// the inverse of the energy of the path, so it counts only for one with an energy above both
    /// wells. With less energy the rate can be too small where this term is negative.
    fn surplus(&self, surface: &Surface) -> f64 {
        let energies = energy_ratios(&self.problem.system, surface);
        if energies.is_none_or(|[r, p]| r.min(p) < LEAST_ENERGY_RATIO) {
            return 0.0;
        }
        let rate = surface.sum(|p| p.rate.unwrap_or(0.0));
        let size = (rate > 0.0).then(|| next_order(self.problem, surface, rate));
        size.flatten().map_or(0.0, |size| (-size).max(0.0))
    }

    /// Why the rate of a surface near the crossing does not hold although every relevant path
    /// has one.
    ///
    /// A surface near the crossing can be so far out that no pair of nuclear flux operators
    /// matters. It then has the golden rule, as a distant one, and the wider limits for the
    /// coupling.
    pub(super) fn doubt(&self, surface: &Surface) -> Option<GeneralizedNaRefusal> {
        let gap = surface.hopping_share(Contribution::is_unknown) > LARGEST_GAP;
        if gap || surface.known().next().is_none() {
            return None;
        }
        let spread = self.spread(surface);
        if spread > LARGEST_NEAR_SPREAD {
            return Some(GeneralizedNaRefusal::TimeSpread { spread });
        }
        let surplus = self.surplus(surface);
        if surplus > LARGEST_SURPLUS {
            return Some(GeneralizedNaRefusal::TimeIntegral {
                next_order: -surplus,
            });
        }
        if surface.action_margin() < f64::INFINITY {
            return None;
        }
        let (hop_exponent, change) = (self.hop_exponent(surface), self.coupling_change(surface));
        let strong = hop_exponent > LARGEST_DOUBTFUL_EXPONENT || change > LARGEST_SUBSTITUTE_CHANGE;
        strong.then_some(GeneralizedNaRefusal::StrongCoupling {
            hop_exponent,
            change,
        })
    }

    /// Largest Landau--Zener exponent of the paths with two electronic flux operators, which
    /// carry the golden rule, and infinite when none has a rate.
    fn hop_exponent(&self, surface: &Surface) -> f64 {
        surface
            .known()
            .filter(|p| p.branch.electronic() == 2)
            .filter_map(|p| Some(self.problem.hop_exponent(p.path.as_ref()?)))
            .reduce(f64::max)
            .unwrap_or(f64::INFINITY)
    }

    /// Relative change of the rate by the orders of the coupling above the second, infinite
    /// when it is unknown.
    ///
    /// A path that stays near the crossing for a long time, as in a reaction with hardly a
    /// barrier, has more than two hops at a coupling that is weak for a fast passage. The
    /// expansion counts too many of them. Their number does not depend on the position.
    fn coupling_change(&self, surface: &Surface) -> f64 {
        let weaker = self.weaker();
        let second_order = Branches::new(&weaker, self.symmetry, self.rules).at(surface.x_alpha);
        self.problem
            .ring_evaluations
            .set(weaker.ring_evaluations.get());
        higher_orders(surface, &second_order).map_or(f64::INFINITY, f64::abs)
    }

    /// The problem with a coupling so weak that the rate is of second order in it.
    fn weaker(&self) -> Problem<'a> {
        let mut weaker = self.problem.clone();
        weaker.system.coupling *= WEAKER;
        weaker
    }

    /// The golden rule beside a surface that has only this rule: no pair of nuclear flux
    /// operators matters there. `None` for the others, and where the coupling is too strong
    /// ([`LARGEST_COUPLING_CHANGE`]) or no surface of `grid` from there on has a rate.
    ///
    /// The rate of second order goes to a limit with the distance from the crossing. Halfway to
    /// the wells it can still be 3 % above it. The farthest surface with a rate stands for it.
    pub(super) fn golden_limit(&self, surface: &Surface, grid: &[f64]) -> Option<GoldenLimit> {
        if surface.action_margin() < f64::INFINITY {
            return None;
        }
        let weaker = self.weaker();
        let branches = Branches::new(&weaker, self.symmetry, self.rules);
        let found = || {
            let own = branches.at(surface.x_alpha);
            let coupling_change = higher_orders(surface, &own)?;
            if coupling_change.abs() > LARGEST_COUPLING_CHANGE {
                return None;
            }
            let farther = grid.iter().rev().filter(|&&x| x >= surface.x_alpha);
            let mut found = farther.map(|&x| branches.at(x));
            let far = found.find(|far| far.ln_rate().is_some() && !far.is_unresolved())?;
            Some(GoldenLimit {
                farther: rgsafemath_core::exp_certified(far.ln_rate()? - own.ln_rate()?),
                time_change: branches.time_change(&far)?,
                coupling_change,
                hop_exponent: self.hop_exponent(surface),
            })
        };
        let limit = found();
        self.problem
            .ring_evaluations
            .set(weaker.ring_evaluations.get());
        limit
    }

    /// Relative change of the rate by what its integral over time leaves out: the return of the
    /// correlation function of closed wells, and otherwise the next order up to its limit.
    fn time_change(&self, surface: &Surface) -> Option<f64> {
        if let Some(excess) = return_excess(&self.problem.system, surface) {
            return Some(-excess);
        }
        let rate = surface.sum(|p| p.rate.unwrap_or(0.0));
        let change = next_order(self.problem, surface, rate)?;
        Some(change.clamp(-LARGEST_TIME_ERROR, LARGEST_TIME_ERROR))
    }

    /// Surface with the smallest cost.
    ///
    /// With `refine`, a polynomial through the cost at Lobatto nodes between the
    /// neighbours of the best grid value gives the zero of its derivative. The
    /// zero of a derivative is known to the rounding error, a minimum that is
    /// found from values alone only to its square root.
    fn best(&self, grid: &[f64], refine: bool) -> Result<Surface, SiError> {
        let mut tried = self.outwards(grid.iter().copied());
        let mut best = 0;
        for i in 1..tried.len() {
            if self.precedes(&tried[i], &tried[best]) {
                best = i;
            }
        }
        if !refine {
            return Ok(tried.swap_remove(best));
        }
        let usable = |i: usize| tried[i].gaps() == tried[best].gaps();
        let low = if best > 0 && usable(best - 1) {
            best - 1
        } else {
            best
        };
        let high = if best + 1 < tried.len() && usable(best + 1) {
            best + 1
        } else {
            best
        };
        if low == high {
            return Ok(tried.swap_remove(best));
        }
        let element = Element::new(REFINEMENT_DEGREE)?;
        let (from, to) = (grid[low], grid[high]);
        let place = |t: f64| 0.5 * (from + to) + 0.5 * (to - from) * t;
        let nodes = &element.nodes[1..REFINEMENT_DEGREE];
        let inner = self.outwards(nodes.iter().map(|&t| place(t)));
        let values: Vec<f64> = std::iter::once(&tried[low])
            .chain(&inner)
            .chain(std::iter::once(&tried[high]))
            .map(|surface| self.cost(surface))
            .collect();
        let complete =
            inner.len() == nodes.len() && inner.iter().all(|s| s.gaps() == tried[best].gaps());
        let mut chosen = tried.swap_remove(best);
        for surface in inner {
            if self.precedes(&surface, &chosen) {
                chosen = surface;
            }
        }
        if !complete || values.iter().any(|v| !v.is_finite()) {
            return Ok(chosen);
        }
        let at = polynomial_minimum(&element, &values)?;
        if at.abs() == 1.0 {
            return Ok(chosen);
        }
        let lowest = self.at(place(at));
        let accepted = lowest.gaps() == chosen.gaps()
            && self.cost(&lowest) <= self.cost(&chosen) + RESOLVED_MINIMUM;
        Ok(if accepted { lowest } else { chosen })
    }
}

/// Relative change of the rate of a surface to that of second order in the coupling.
fn higher_orders(surface: &Surface, second_order: &Surface) -> Option<f64> {
    let (rate, limit) = (surface.ln_rate()?, second_order.ln_rate()?);
    Some(rgsafemath_core::expm1_certified(
        rate - limit + 2.0 * rgsafemath_core::ln_certified(WEAKER),
    ))
}

/// Position in `[-1, 1]` of the smallest value of the polynomial through
/// `values` at the nodes of `element`.
fn polynomial_minimum(element: &Element, values: &[f64]) -> Result<f64, SiError> {
    let n = element.nodes.len();
    let weights = barycentric_weights(&element.nodes)?;
    let slopes: Vec<f64> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| element.derivative[i * n + j] * (values[j] - values[0]))
                .sum()
        })
        .collect();
    let interpolate = |data: &[f64], x: f64| -> Result<f64, SiError> {
        let cardinals = lagrange_cardinals(&element.nodes, &weights, x)?;
        Ok(cardinals.iter().zip(data).map(|(c, v)| c * v).sum())
    };
    let mut best = if values[n - 1] < values[0] { 1.0 } else { -1.0 };
    let mut smallest = values[0].min(values[n - 1]);
    for i in 0..n - 1 {
        if !(slopes[i] < 0.0 && slopes[i + 1] >= 0.0) {
            continue;
        }
        let (mut a, mut b) = (element.nodes[i], element.nodes[i + 1]);
        while b - a > 2.0 * f64::EPSILON {
            let middle = 0.5 * (a + b);
            if middle <= a || middle >= b {
                break;
            }
            if interpolate(&slopes, middle)? < 0.0 {
                a = middle;
            } else {
                b = middle;
            }
        }
        let value = interpolate(values, b)?;
        if value < smallest {
            (best, smallest) = (b, value);
        }
    }
    Ok(best)
}
