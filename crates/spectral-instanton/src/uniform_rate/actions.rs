//! The rate near the crossover from the action as a function of the energy.
//!
//! `ln A` of the orbits is continued to the crossover as a polynomial in the
//! distance from it. That needs a period that grows steadily from the top of the
//! barrier down. On a barrier that is narrower than its parabola at the top the
//! period first falls and then comes back, so that orbits exist above the crossover
//! too, and a deep one can carry the rate there. The polynomial has nothing of it.
//!
//! The action `W` between the turning points is a function of the energy on every
//! barrier. At the depth `ε` below the top it is zero at `ε = 0` with the slope
//! `β_c`, and each orbit gives its value and, as the slope, the period `β`. The rate
//! is the integral of `e^{βε} / (1 + e^{W(ε) - t(ε)})`, with `t` the logarithm of
//! what the modes across the path make of the orbit there. Far above the top it goes
//! to one with any `t`. A positive `t`, of modes that are softer along the orbits, moves
//! the barrier under the energies instead, see [`lowered`].

use super::{CrossoverBar, CrossoverFamily, CrossoverRate, OwnOrbit};
use super::{FAMILY, NEXT_ORDER_MARGIN, TAKEN_LIMIT};
use crate::error::SiError;
use crate::linalg::solve;
use crate::quad::{gauss_legendre_rule, QuadratureRule};
use crate::spectral::PI;
use lowered::Lowered;

mod colder;
mod lowered;
#[cfg(test)]
pub(crate) use colder::ColderBar;
pub(crate) use colder::{ColderRate, NoColderRate};

/// Largest bar of a rate. A barrier-top rate with a larger one is refused too.
const LARGEST_BAR: f64 = 3.0;
/// Multiple of its distance from the rate over the energies that the bar of a rate
/// from the fit gets.
const DISTANCE_MARGIN: f64 = 2.0;
/// The action of the orbits falls below the barrier by `c (ρ-1)²/ρ`, with a steady `c`
/// on a barrier of the usual shape. Above this `c` at the first orbit, together with
/// this growth of it down to the second, the integral over a lowered barrier was 0.4 to
/// 0.5 too low, on both of two barriers. One of 1739 random ones is beyond the two.
const FAST_FALL: f64 = 30.0;
const FAST_GROWTH: f64 = 1.1;
const NODES: usize = 16;
/// Exponent below the largest one at which the integral ends.
const NEGLIGIBLE: f64 = 45.0;
const MOST_PANELS: usize = 100_000;

/// The action at one depth. Depths are in units of `1/β_c`.
#[derive(Clone, Copy, Debug)]
struct Knot {
    depth: f64,
    action: f64,
    /// `β/β_c` of the orbit, the slope of the action.
    ratio: f64,
    /// `t`.
    across: f64,
}

impl Knot {
    /// The part of `t` from modes that are softer than at the saddle.
    fn softened(&self) -> f64 {
        self.across.max(0.0)
    }
}

/// The action through the top, which is the first knot, and the orbits.
#[derive(Clone, Debug)]
struct Actions {
    knots: Vec<Knot>,
    /// Coefficients of `ε^{3/2}` and `ε²` down to the first orbit, in place of the
    /// cubic. A jump of the third derivative at the top gives such an action.
    tip: Option<[f64; 2]>,
    /// Whether `t` is positive at an orbit.
    softens: bool,
}

impl Actions {
    /// The curve, and at each orbit the second derivative of the action.
    fn through(orbits: &[OwnOrbit]) -> Result<(Self, Vec<f64>), SiError> {
        let top = Knot {
            depth: 0.0,
            action: 0.0,
            ratio: 1.0,
            across: 0.0,
        };
        let mut knots = vec![top];
        for orbit in orbits {
            let (ratio, gap) = (orbit.ratio, orbit.action_gap);
            let depth = gap * (orbit.slope + (1.0 + ratio) / (ratio * (ratio - 1.0)));
            knots.push(Knot {
                depth,
                action: ratio * depth - gap,
                ratio,
                across: 0.0,
            });
        }
        let steady = |pair: &[Knot]| pair[1].depth > pair[0].depth && pair[1].ratio > pair[0].ratio;
        if !knots.windows(2).all(steady) {
            return Err(SiError::runtime(
                "the period of the orbits does not grow with their depth below the barrier top",
            ));
        }
        let mut curvatures = Vec::with_capacity(orbits.len());
        for (i, orbit) in orbits.iter().enumerate() {
            let curvature = curvature(&knots, i + 1)?;
            knots[i + 1].across = orbit.ln_kappa
                - orbit.action_gap
                - orbit.ratio.ln()
                - 0.5 * (2.0 * PI / curvature).ln();
            curvatures.push(curvature);
        }
        let actions = Self {
            softens: knots.iter().any(|knot| knot.across > 0.0),
            knots,
            tip: None,
        };
        Ok((actions, curvatures))
    }

    fn with_a_kink(&self) -> Self {
        let Knot {
            depth,
            action,
            ratio,
            ..
        } = self.knots[1];
        let (value, slope) = (action - depth, ratio - 1.0);
        let half = 0.5 * depth;
        Self {
            tip: Some([
                (2.0 * value - slope * depth) / (half * depth.sqrt()),
                (slope * depth - 1.5 * value) / (half * depth),
            ]),
            ..self.clone()
        }
    }

    fn without(&self, orbit: usize) -> Self {
        let mut rest = self.clone();
        rest.knots.remove(orbit + 1);
        rest
    }

    fn moved(&self, orbit: usize, ln_kappa: f64) -> Self {
        let mut moved = self.clone();
        moved.knots[orbit + 1].across += ln_kappa;
        moved
    }

    /// Slope of `t` down to the first orbit, and above the top too.
    fn growth(&self) -> f64 {
        self.knots[1].across / self.knots[1].depth
    }

    /// `W - t`, with `next` the first knot that is not above `depth`.
    fn at(&self, depth: f64, next: usize) -> f64 {
        let Some(below) = self.knots.get(next) else {
            let [before, last] = [next - 2, next - 1].map(|i| self.knots[i]);
            let past = depth - last.depth;
            let bend = (last.ratio - before.ratio) / (last.depth - before.depth);
            let action = last.action + past * (last.ratio + 0.5 * bend * past);
            return action - last.across;
        };
        let above = self.knots[next - 1];
        let width = below.depth - above.depth;
        let s = (depth - above.depth) / width;
        let across = above.across + s * (below.across - above.across);
        if let (Some([kink, square]), 1) = (self.tip, next) {
            return depth * (1.0 + kink * depth.sqrt() + square * depth) - across;
        }
        let far = 1.0 - s;
        let action = far * far * ((1.0 + 2.0 * s) * above.action + s * width * above.ratio)
            + s * s * ((3.0 - 2.0 * s) * below.action - far * width * below.ratio);
        action - across
    }

    /// The part of `t` from modes that are stiffer than at the saddle.
    fn stiffened(&self, depth: f64, next: usize) -> f64 {
        let part = |knot: &Knot| knot.across.min(0.0);
        let above = &self.knots[next - 1];
        let Some(below) = self.knots.get(next) else {
            return part(above);
        };
        let s = (depth - above.depth) / (below.depth - above.depth);
        part(above) + s * (part(below) - part(above))
    }

    /// Slope of the exponent at the top, and above it too.
    fn opens(&self) -> Result<f64, SiError> {
        let growth = self.growth();
        if self.softens && growth > 0.0 {
            return Ok((1.0 + 2.0 * growth).sqrt().recip());
        }
        if growth < 1.0 {
            return Ok(1.0 - growth);
        }
        Err(SiError::runtime(
            "the modes across the path change faster with the energy than the action",
        ))
    }

    /// `ln κ` at `β/β_c = ratio`.
    fn ln_kappa(&self, ratio: f64, rule: &QuadratureRule) -> Result<f64, SiError> {
        self.ln_kappa_and_rest(ratio, f64::INFINITY, rule)
            .map(|(ln_kappa, _)| ln_kappa)
    }

    /// The same, and how much of the rate comes from energies deeper than `split`.
    fn ln_kappa_and_rest(
        &self,
        ratio: f64,
        split: f64,
        rule: &QuadratureRule,
    ) -> Result<(f64, f64), SiError> {
        let mut terms: Vec<f64> = vec![above_the_top(ratio, self.opens()?, rule).ln()];
        let mut lowered = self.softens.then(|| Lowered::new(self));
        let mut lead = terms[0];
        let mut above = usize::MAX;
        let (mut depth, mut next) = (0.0_f64, 1);
        for _ in 0..MOST_PANELS {
            let mut end = depth + depth.sqrt().max(1.0);
            let knot = self.knots.get(next).map(|knot| knot.depth);
            let ends_at_knot = knot.is_some_and(|knot| end >= knot);
            end = knot.filter(|_| ends_at_knot).unwrap_or(end);
            if depth >= split {
                above = above.min(terms.len());
            }
            let ends_at_split = depth < split && end >= split;
            let ends_at_knot = ends_at_knot && (!ends_at_split || end == split);
            if ends_at_split {
                end = split;
            }
            if let Some(lowered) = &mut lowered {
                lowered.reach(end)?;
            }
            let half = 0.5 * (end - depth);
            let mut largest = f64::NEG_INFINITY;
            for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                let at = depth + half * (1.0 + node);
                let action = match &lowered {
                    Some(lowered) => lowered.action(at) - self.stiffened(at, next),
                    None => self.at(at, next),
                };
                let blocked = action.max(0.0) + (-action.abs()).exp().ln_1p();
                let term = ratio * at - blocked + (weight * half).ln();
                largest = largest.max(term);
                terms.push(term);
            }
            if largest.is_nan() {
                break;
            }
            lead = lead.max(largest);
            if knot.is_none() && largest < lead - NEGLIGIBLE {
                let add = |terms: &[f64]| -> f64 { terms.iter().map(|t| (t - lead).exp()).sum() };
                let sum = add(&terms);
                let rest = add(&terms[above.min(terms.len())..]);
                return Ok((ratio.ln() + lead + sum.ln(), rest / sum));
            }
            next += usize::from(ends_at_knot);
            depth = end;
        }
        Err(SiError::runtime(
            "the integral over the energies below the barrier top has no end",
        ))
    }
}

/// The second derivative of the action at `knots[at]`, from the polynomial of the
/// fifth degree through the values and slopes of it and its neighbours.
fn curvature(knots: &[Knot], at: usize) -> Result<f64, SiError> {
    let first = (at - 1).min(knots.len().saturating_sub(3));
    let near = &knots[first..(first + 3).min(knots.len())];
    let here = knots[at];
    let width = (near.iter().map(|knot| (knot.depth - here.depth).abs())).fold(0.0, f64::max);
    let size = 2 * near.len();
    let (mut rows, mut right) = (vec![], vec![]);
    for knot in near {
        let x = (knot.depth - here.depth) / width;
        rows.extend((0..size).map(|k| x.powi(k as i32)));
        right.push(knot.action);
        rows.extend((0..size).map(|k| k as f64 * x.powi(k.max(1) as i32 - 1)));
        right.push(knot.ratio * width);
    }
    let bend = 2.0 * solve(&rows, size, &right)?[2] / (width * width);
    if bend > 0.0 && bend.is_finite() {
        return Ok(bend);
    }
    Err(SiError::runtime(
        "the period of the orbits near the crossover does not grow steadily with their depth",
    ))
}

/// `∫ e^{-ratio u} / (1 + e^{-opens u}) du` over the energies `u` above the top.
fn above_the_top(ratio: f64, opens: f64, rule: &QuadratureRule) -> f64 {
    let mut reflected = 0.0;
    for panel in 0..40 {
        for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
            let v = f64::from(panel) + 0.5 * (1.0 + node);
            reflected += 0.5 * weight * (-(ratio / opens + 1.0) * v).exp() / (1.0 + (-v).exp());
        }
    }
    1.0 / ratio - reflected / opens
}

impl CrossoverFamily {
    /// The rate from the action as a function of the energy. It holds on a barrier
    /// that is narrower than its parabola at the top too. The bar can be wide:
    /// [`CrossoverRate::beside`] and [`CrossoverRate::is_narrow`] decide on that.
    pub(crate) fn over_energies(&self, beta: f64) -> Result<CrossoverRate, SiError> {
        let ratio = self.ratio(beta)?;
        let (actions, curvatures) = Actions::through(&self.orbits)?;
        // The share of the barrier that the modes across the path take away, as in
        // `CrossoverFamily::stiffened`.
        let taken = -2.0 * actions.growth() / ratio.min(1.0);
        if taken > TAKEN_LIMIT {
            return Err(SiError::runtime(
                "a mode across the path is much stiffer along the orbits than at the saddle",
            ));
        }
        let rule = gauss_legendre_rule(NODES)?;
        let ln_kappa = actions.ln_kappa(ratio, &rule)?;
        let change = |other: Actions| -> Result<f64, SiError> {
            Ok((other.ln_kappa(ratio, &rule)? - ln_kappa).abs())
        };
        let continuation = change(actions.with_a_kink())?;
        let (mut dropped, mut squares) = (0.0_f64, 0.0);
        for (i, orbit) in self.orbits.iter().enumerate() {
            dropped = dropped.max(change(actions.without(i))?);
            squares += change(actions.moved(i, orbit.bar - orbit.tolerance))?.powi(2);
        }
        let tolerance = self.orbits.iter().map(|o| o.tolerance).fold(0.0, f64::max);
        // The slope of `t` is under the integral, and its square stands for what the
        // second order of the zero-point energy leaves open.
        let colder = (self.orbits.iter()).take_while(|orbit| orbit.ratio < ratio);
        let at = colder.count().min(self.orbits.len() - 1);
        let [above, below] = [at, at + 1].map(|i| actions.knots[i]);
        let growth = (below.across - above.across) / (below.depth - above.depth);
        let push = 0.5 * growth * growth / curvatures[at];
        let hottest = self.orbits.iter().take(2);
        let next_order = hottest.map(|o| o.next_order.abs()).fold(0.0, f64::max);
        let bar = CrossoverBar {
            next_order: NEXT_ORDER_MARGIN * next_order,
            continuation,
            orbits: dropped,
            zero_point_push: push * ((ratio - 1.0) / FAMILY[0]).clamp(0.0, 1.0),
            numerical: self.largest_bar().max(tolerance + squares.sqrt()),
        };
        if !(ln_kappa.is_finite() && bar.total().is_finite()) {
            return Err(SiError::runtime(
                "the orbits below the crossover leave ln κ open",
            ));
        }
        Ok(CrossoverRate {
            ln_kappa,
            bar,
            zero_point_push: 0.0,
            neighbours_plain: None,
        })
    }
}

impl CrossoverFamily {
    /// Whether the orbits fall away from the top of the barrier much faster than its
    /// shape there says, see [`FAST_FALL`].
    pub(crate) fn falls_fast(&self) -> bool {
        let fall = |from: f64| {
            let orbit = self.orbits.iter().find(|orbit| orbit.is_at(1.0 + from))?;
            Some(orbit.action_gap * orbit.ratio / (orbit.ratio - 1.0).powi(2))
        };
        match (fall(FAMILY[0]), fall(FAMILY[1])) {
            (Some(first), Some(second)) => first > FAST_FALL && second > FAST_GROWTH * first,
            _ => false,
        }
    }
}

impl CrossoverRate {
    /// Whether the bar lets the rate stand where no other one is beside it.
    pub(crate) fn is_narrow(&self) -> bool {
        self.bar.total() <= LARGEST_BAR
    }

    /// This rate, from a fit or an orbit, beside `other`, which is
    /// [`CrossoverFamily::over_energies`]. The one with the smaller bar holds, after
    /// this one got the distance between the two into its own.
    ///
    /// Both estimate what the zero-point energy across the path does in the second
    /// order. Where a mode softens, `is_lowered`, the barrier under `other` has that
    /// already, and only the distance between the two estimates is left open. Such a
    /// rate stays with a wide bar too, where the one of this rate is wider still.
    pub(crate) fn beside(self, mut other: Self, is_lowered: bool) -> (Self, bool) {
        let [push, own] = [other, self].map(|rate| rate.bar.zero_point_push);
        if is_lowered {
            other.bar.zero_point_push = (push - own).abs();
        }
        let is_narrow = other.is_narrow();
        if !is_narrow && !is_lowered {
            return (self, false);
        }
        let mut apart = self;
        apart.bar.continuation += DISTANCE_MARGIN * (self.ln_kappa - other.ln_kappa).abs();
        if apart.bar.total() <= other.bar.total() {
            return (if is_narrow { apart } else { self }, false);
        }
        if !is_lowered {
            // Both leave out the same effect here, and the larger estimate holds.
            other.bar.zero_point_push = push.max(own);
        }
        other.neighbours_plain = self.neighbours_plain;
        (other, true)
    }
}

#[cfg(test)]
pub(crate) mod tests;
