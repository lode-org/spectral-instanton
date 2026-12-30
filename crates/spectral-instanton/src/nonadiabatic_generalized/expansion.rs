//! How much the rate changes when the expansion around a path gets the terms it leaves out.
//!
//! The path of a pair of flux operators is stationary in the imaginary time, and its rate
//! takes `c(0)` and the width in real time from there. Two things are left out. The
//! fluctuations around the path depend on the time too, so `c(0)` has its minimum at
//! another one, which can be far away when the action is flat. And the potentials are not
//! harmonic over the fluctuations. With both, `ln c(0)` is
//! ```text
//! L(sigma) = ln w(sigma) + d(sigma),
//! ```
//! where `w` is the weight of the path that is relaxed at the time `sigma` and `d` is
//! [`Anharmonicity::ln_change`]. The rate at the minimum of `L`, with the second derivative
//! of `L` for the width, is compared with the one of the path.
//!
//! The width is the weaker part. Close to the crossover, and at a temperature so low that
//! `c(0)` hardly depends on the time, it comes from a small second derivative.

use super::nested::Rules;
use super::prefactor::Fluctuation;
use super::stationary::Problem;
use super::surface::Contribution;
use super::{Refusal, PI};

#[cfg(doc)]
use super::anharmonic::Anharmonicity;
use rgsafemath_core::ln_certified;

/// Distance of the times in the differences of `L`, in units of the whole time.
const TIME_STEP: f64 = 0.02;

/// Distance of the times in the differences of the second derivative of the action, and its
/// largest part of the time on one state.
const ORDER_STEP: f64 = 0.01;
const ORDER_PART: f64 = 0.1;

/// Largest relative change of these differences with twice the distance. They change more
/// where the path of a close time is another one.
const ORDER_CHANGE: f64 = 0.2;

/// Smallest distance of a time from both ends, where a path has no time on one state.
const TIME_MARGIN: f64 = 0.02;

/// Change of the rate of one path.
#[derive(Debug, Clone, Copy)]
pub(super) struct Change {
    pub(super) ln_rate: f64,
    /// The part of it from the value of `c(0)`, without the width.
    pub(super) ln_minimum: f64,
    /// Time where `c(0)` has its minimum.
    pub(super) sigma: f64,
    /// Anharmonic part of `ln c(0)` at the path, and the node with the largest part.
    pub(super) anharmonic: f64,
    pub(super) node: usize,
}

/// `L` and the parts of the prefactor at one time.
struct Point {
    ln_weight: f64,
    anharmonic: f64,
    node: usize,
    value: Fluctuation,
    path: Vec<f64>,
}

impl Point {
    fn total(&self) -> f64 {
        self.ln_weight + self.anharmonic
    }
}

impl Problem<'_> {
    /// `None` when `c(0)` has no minimum that is reached from the path without a vertex
    /// on the dividing surface.
    pub(super) fn expansion_change(
        &self,
        own: &Contribution,
        x_alpha: f64,
        rules: &Rules,
    ) -> Option<Change> {
        let at = |sigma: f64, from: &[f64]| self.at_time(own, x_alpha, sigma, from, rules);
        let start = at(own.sigma, own.path.as_ref()?)?;
        let (ln_start, anharmonic, node) = (start.ln_weight, start.anharmonic, start.node);
        let before = gaussian(
            start.value.flux,
            start.value.response,
            -start.value.curvature,
        )?;

        let mut sigma = own.sigma;
        let mut low = at(sigma - TIME_STEP, &start.path)?;
        let mut high = at(sigma + TIME_STEP, &start.path)?;
        let mut middle = start;
        loop {
            if high.total() < middle.total() {
                sigma += TIME_STEP;
                let next = at(sigma + TIME_STEP, &high.path)?;
                low = std::mem::replace(&mut middle, std::mem::replace(&mut high, next));
            } else if low.total() < middle.total() {
                sigma -= TIME_STEP;
                let next = at(sigma - TIME_STEP, &low.path)?;
                high = std::mem::replace(&mut middle, std::mem::replace(&mut low, next));
            } else {
                break;
            }
        }
        let slope = (high.total() - low.total()) / (2.0 * TIME_STEP);
        let curvature =
            (low.total() + high.total() - 2.0 * middle.total()) / (TIME_STEP * TIME_STEP);
        let shift = -slope / curvature;
        let part = |of: fn(&Fluctuation) -> f64| {
            let change = (of(&high.value) - of(&low.value)) / (2.0 * TIME_STEP);
            of(&middle.value) + shift * change
        };
        let after = gaussian(part(|v| v.flux), part(|v| v.response), curvature)?;
        let ln_minimum = middle.total() + 0.5 * slope * shift - ln_start;
        Some(Change {
            ln_rate: ln_minimum + ln_certified(after / before),
            ln_minimum,
            sigma: sigma + shift,
            anharmonic,
            node,
        })
    }

    /// Third and fourth derivative of minus the action of a path by the imaginary time.
    ///
    /// They are differences of the second derivative of the relaxed path. `None` when a path
    /// close in time has a vertex on the dividing surface or is not the same path. A change
    /// below `tolerance` does not count, for each in its own unit.
    pub(super) fn higher_derivatives(
        &self,
        own: &Contribution,
        x_alpha: f64,
        tolerance: [f64; 2],
    ) -> Option<[f64; 2]> {
        let bounds = own.branch.bounds(x_alpha);
        let path = own.path.as_ref()?;
        let second = |sigma: f64| -> Option<f64> {
            let point = self.relax(&own.branch, &bounds, sigma, path.clone()).ok()?;
            (!point.held.contains(&true)).then_some(-point.curvature)
        };
        let h = ORDER_STEP.min(ORDER_PART * own.sigma.min(1.0 - own.sigma));
        let middle = second(own.sigma)?;
        let differences = |h: f64| -> Option<[f64; 2]> {
            let (low, high) = (second(own.sigma - h)?, second(own.sigma + h)?);
            Some([
                (high - low) / (2.0 * h),
                (high + low - 2.0 * middle) / (h * h),
            ])
        };
        let (near, far) = (differences(h)?, differences(2.0 * h)?);
        let smooth = (0..2)
            .all(|i| (near[i] - far[i]).abs() <= (ORDER_CHANGE * near[i].abs()).max(tolerance[i]));
        smooth.then_some(near)
    }

    fn at_time(
        &self,
        own: &Contribution,
        x_alpha: f64,
        sigma: f64,
        from: &[f64],
        rules: &Rules,
    ) -> Option<Point> {
        if !(TIME_MARGIN..=1.0 - TIME_MARGIN).contains(&sigma) {
            return None;
        }
        let find = || -> Result<Option<Point>, Refusal> {
            let bounds = own.branch.bounds(x_alpha);
            let point = self.relax(&own.branch, &bounds, sigma, from.to_vec())?;
            if point.held.contains(&true) {
                return Ok(None);
            }
            let value = self.fluctuation(&own.branch, x_alpha, &point, rules)?;
            let path = point.ring.path;
            let found = self.anharmonicity(&own.branch, x_alpha, sigma, &path, rules)?;
            Ok(Some(Point {
                ln_weight: value.ln_weight,
                anharmonic: found.ln_change,
                node: found.node,
                value,
                path,
            }))
        };
        find().ok().flatten()
    }
}

/// Rate of a Gaussian in real time. `curvature` is the second derivative of `ln c(0)`.
fn gaussian(flux: f64, response: f64, curvature: f64) -> Option<f64> {
    let rate = (flux - response / curvature) * (2.0 * PI / curvature).sqrt();
    (curvature > 0.0 && rate > 0.0).then_some(rate)
}
