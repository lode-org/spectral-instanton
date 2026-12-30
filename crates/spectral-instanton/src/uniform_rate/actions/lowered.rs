//! The action of a barrier that the modes across the path lower.
//!
//! The width of a barrier at each depth `D` below its top gives the action,
//! `W(ε) = 2/π ∫ √(ε - D) ω(D) dD` with `ω = 1/√D` for a parabola. A mode that is
//! softer away from the saddle takes some of its zero-point energy off the barrier
//! there. Where that lowers it by `δ(D)`, `W` falls by `1/π ∫ δω/√(ε - D) dD` in the
//! first order, and this is `t`. Both integrals can be turned round,
//! `ω(D) = W'(0)/√D + ∫ W''(ε)/√(D - ε) dε` and `δω(D) = ∫ t'(ε)/√(D - ε) dε`, and the
//! action of the lowered barrier is `2/π ∫ √(ε - D - δ) ω dD`. A large `t` does not
//! fall below zero in it, as `W - t` does.

use super::{Actions, Knot};
use crate::error::SiError;
use crate::spectral::PI;

/// Step of `√D`.
const STEP: f64 = 0.005;

/// A slice of the barrier between two depths.
struct Slice {
    /// `D + δ`.
    depth: f64,
    /// `2/π ω dD`.
    width: f64,
}

pub(super) struct Lowered<'a> {
    actions: &'a Actions,
    slices: Vec<Slice>,
}

impl<'a> Lowered<'a> {
    pub(super) fn new(actions: &'a Actions) -> Self {
        Self {
            actions,
            slices: vec![],
        }
    }

    /// Adds the slices that an action down to `depth` needs.
    pub(super) fn reach(&mut self, depth: f64) -> Result<(), SiError> {
        loop {
            let root = STEP * (self.slices.len() as f64 + 0.5);
            let at = root * root;
            if at >= depth {
                return Ok(());
            }
            let (width, area) = self.width(at);
            if !(width > 0.0) {
                return Err(SiError::runtime(
                    "the orbits near the crossover leave the barrier no width below its top",
                ));
            }
            self.slices.push(Slice {
                depth: at + area / width,
                width: 4.0 / PI * width * root * STEP,
            });
        }
    }

    /// Depth at which the lowered barrier has the turning points that the barrier
    /// itself has at `depth`.
    pub(super) fn moved(&self, depth: f64) -> f64 {
        let (width, area) = self.width(depth);
        depth + area / width
    }

    /// The action at a depth within the reach.
    pub(super) fn action(&self, depth: f64) -> f64 {
        let below = |slice: &Slice| (depth - slice.depth).max(0.0).sqrt() * slice.width;
        self.slices.iter().map(below).sum()
    }

    /// `ω` and `δω` at the depth `at`.
    fn width(&self, at: f64) -> (f64, f64) {
        let knots = &self.actions.knots;
        let (mut width, mut area) = (knots[0].ratio / at.sqrt(), 0.0);
        let (mut bend, mut growth) = (0.0, 0.0);
        for (i, above) in knots.iter().enumerate() {
            if above.depth >= at {
                break;
            }
            let from = (at - above.depth).sqrt();
            let below = knots.get(i + 1);
            let to = below.map_or(0.0, |below| (at - below.depth).max(0.0).sqrt());
            let reach = 2.0 * (from - to);
            match (below, self.actions.tip) {
                (Some(below), Some([kink, square])) if i == 0 => {
                    let end = below.depth.min(at);
                    width += 1.5 * kink * (end / at).sqrt().asin() + 2.0 * square * reach;
                }
                (Some(below), _) => {
                    let [first, change] = bends(above, below);
                    let moment = from * from * reach - 2.0 / 3.0 * (from.powi(3) - to.powi(3));
                    width += first * reach + change * moment;
                }
                (None, _) => width += bend * reach,
            }
            if let Some(below) = below {
                let depth = below.depth - above.depth;
                bend = (below.ratio - above.ratio) / depth;
                growth = (below.softened() - above.softened()) / depth;
            } else {
                growth = growth.max(0.0);
            }
            area += growth * reach;
        }
        (width, area)
    }
}

/// The second derivative of the cubic between two knots at the upper one, and how it
/// changes with the depth.
fn bends(above: &Knot, below: &Knot) -> [f64; 2] {
    let depth = below.depth - above.depth;
    let mean = (below.action - above.action) / depth;
    let first = (6.0 * mean - 4.0 * above.ratio - 2.0 * below.ratio) / depth;
    let last = (2.0 * above.ratio + 4.0 * below.ratio - 6.0 * mean) / depth;
    [first, (last - first) / depth]
}
