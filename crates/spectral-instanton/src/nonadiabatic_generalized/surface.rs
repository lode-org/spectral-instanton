//! All branches at one dividing surface, and the choice of the surface.

use super::branch::{Branch, Flux, Symmetry};
use super::nested::Rules;
use super::reference_element::Element;
use super::stationary::{Problem, Stationary};
use super::{
    NoRate, Refusal, RefusedBranch, DISTANT_POSITION, LARGEST_COUPLING_CHANGE, LARGEST_DISTANT_GAP,
    LARGEST_GAP, LEAST_DEPTH, NEAR_CROSSOVER,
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

/// Factor from the coupling to one where the rate is of second order in it.
const WEAKER: f64 = 1e-3;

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
    pub(super) rate: Result<f64, NoRate>,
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
    /// Largest share of paths with an unknown part of the rate.
    pub(super) largest_gap: f64,
}

impl Surface {
    /// `ln` of the rate, when all paths that matter have one.
    fn ln_rate(&self) -> Option<f64> {
        let rate = self.sum(|p| p.rate.unwrap_or(0.0));
        let known = self.hopping_share(Contribution::is_unknown) <= self.largest_gap;
        (known && rate > 0.0).then(|| self.ln_scale() + rate.ln())
    }

    /// Smallest [`Contribution::depth`] among the pairs of flux operators that matter.
    pub(super) fn action_margin(&self) -> f64 {
        let relevant = |p: &&Contribution| {
            self.hopping_share(|other| other.branch.flux == p.branch.flux) > LARGEST_GAP
        };
        let depths = self.paths.iter().filter(relevant).map(|p| p.depth);
        depths.fold(f64::INFINITY, f64::min)
    }

    /// Largest exponent of the contributions.
    pub(super) fn ln_scale(&self) -> f64 {
        self.paths
            .iter()
            .map(|p| p.ln_weight)
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Sum of `value * exp(ln_weight - ln_scale)` over all branches.
    pub(super) fn sum(&self, value: impl Fn(&Contribution) -> f64) -> f64 {
        let scale = self.ln_scale();
        self.paths
            .iter()
            .map(|p| p.multiplicity as f64 * value(p) * (p.ln_weight - scale).exp())
            .sum()
    }

    /// `ln c(0)`, infinite when the sum is not positive.
    fn ln_correlation(&self) -> f64 {
        let sum = self.sum(|p| p.flux);
        if sum > 0.0 {
            self.ln_scale() + sum.ln()
        } else {
            f64::INFINITY
        }
    }

    /// Relative change of the rate from this surface to `other`. It is zero when neither
    /// has a rate, and infinite when one of them has none.
    pub(super) fn rate_change(&self, other: &Self) -> f64 {
        let rate = |surface: &Self| surface.sum(|p| p.rate.unwrap_or(0.0));
        let (before, after) = (rate(self), rate(other));
        if before > 0.0 && after > 0.0 {
            let ln_ratio = other.ln_scale() - self.ln_scale() + (after / before).ln();
            ln_ratio.exp_m1().abs()
        } else if before > 0.0 || after > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    }

    /// Share in the sum of `|c(0)|` of the paths that are `chosen`.
    pub(super) fn share(&self, chosen: impl Fn(&Contribution) -> bool) -> f64 {
        let part = |p: &Contribution| if chosen(p) { p.flux.abs() } else { 0.0 };
        self.sum(part) / self.sum(|p| p.flux.abs())
    }

    /// The same share without the paths that stay on one state.
    ///
    /// Those have no part in the rate. They would hide a gap at weak coupling, where they
    /// are nearly all of `c(0)`.
    pub(super) fn hopping_share(&self, chosen: impl Fn(&Contribution) -> bool) -> f64 {
        let part = |wanted: &dyn Fn(&Contribution) -> bool| {
            self.sum(|p| match p.rate {
                Err(NoRate::OneState) => 0.0,
                _ if wanted(p) => p.flux.abs(),
                _ => 0.0,
            })
        };
        let all = part(&|_| true);
        if all > 0.0 {
            part(&chosen) / all
        } else {
            0.0
        }
    }

    /// Number of branches without a value, and whether the pairs of flux operators
    /// without a clear maximum are a relevant part of `c(0)`.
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
            largest_gap: LARGEST_GAP,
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
                Ok(None) => without_maximum.push(pair),
                Err(reason) => out.refuse_pair(pair, &reason),
            }
        }
        let common = self.common_time(&out);
        for pair in without_maximum {
            let own = Branch::of_wells(pair.0);
            let bounds = own.bounds(x_alpha);
            let seed = self.problem.seed(&own, &bounds);
            match self.problem.relax(&own, &bounds, common, seed) {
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
                .relax(&branch, &bounds, common, seed)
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
                ln_weight: value.ln_weight + part.ln(),
                flux: value.flux,
                rate: rate.and_then(|()| value.rate.ok_or(NoRate::NoMaximum)),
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

    /// The surface to use in place of `near` close to the crossover.
    ///
    /// The action of a pair of nuclear flux operators has a flat maximum in `tau` there, and
    /// its integral over time is too large. A distant surface has no such pair. It only
    /// holds while the rate is of second order in the coupling. At a stronger one its
    /// rate still does not depend on the position, but it is too small.
    pub(super) fn beyond_crossover(&self, near: &Surface) -> Option<Surface> {
        if near.action_margin() >= NEAR_CROSSOVER {
            return None;
        }
        near.ln_rate()?;
        let x_alpha = DISTANT_POSITION * 0.5 * self.problem.system.span();
        let distant = Surface {
            largest_gap: LARGEST_DISTANT_GAP,
            ..self.at(x_alpha)
        };
        let mut weaker = self.problem.clone();
        weaker.system.coupling *= WEAKER;
        let second_order = Branches::new(&weaker, self.symmetry, self.rules).at(x_alpha);
        let before = second_order.ln_rate()? - 2.0 * WEAKER.ln();
        self.problem
            .ring_evaluations
            .set(weaker.ring_evaluations.get());
        let change = (distant.ln_rate()? - before).exp_m1();
        (change.abs() <= LARGEST_COUPLING_CHANGE).then_some(distant)
    }

    /// Surface with the smallest cost.
    ///
    /// With `refine`, a polynomial through the cost at Lobatto nodes between the
    /// neighbours of the best grid value gives the zero of its derivative. The
    /// zero of a derivative is known to the rounding error, a minimum that is
    /// found from values alone only to its square root.
    pub(super) fn best(&self, grid: &[f64], refine: bool) -> Result<Surface, SiError> {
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
