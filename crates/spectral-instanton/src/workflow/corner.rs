//! Whether the surface has a corner near a turning point of an orbit.
//!
//! The rate of an orbit has the width of its peak over the energies from the
//! curvature of the action at the orbit. Beside a corner that curvature changes
//! within the peak, and [`crate::uniform_rate::growth_beside_a_corner`] corrects the width.
//! On a smooth barrier the same correction makes the rate worse, so it needs a sign.

use std::f64::consts::PI;

use crate::uniform_rate::path_of;
use crate::{ColdRate, ColdSystem, Pes, SiError};

/// Least change of the curvature at a corner, over the largest curvature beside it.
const LEAST: f64 = 0.1;
/// Places along a line are in parts of the way from the saddle to the turning point. A
/// jump on the path counts from here on.
const NEAR: f64 = 0.8;
/// The forces past the path start here, with this distance and this many intervals.
const FROM: f64 = 0.98;
const STEP: f64 = 0.01;
const INTERVALS: u32 = 7;
/// How often the interval with the largest change is divided. The step shrinks by a
/// factor of 32 in all, and with it every change but that at a corner.
const DIVISIONS: usize = 5;
/// Step of the forces beside a jump on the path, as small as the last one above.
const BESIDE: f64 = 3.0e-4;
/// A change that grows by more than this while the step shrinks is noise.
const GROWS: f64 = 2.0;

/// The line from the saddle through a turning point.
struct Line {
    from: Vec<f64>,
    way: Vec<f64>,
}

impl Line {
    fn through(turn: &[f64], saddle: &[f64]) -> Self {
        Self {
            from: saddle.to_vec(),
            way: turn.iter().zip(saddle).map(|(a, b)| a - b).collect(),
        }
    }

    /// Where along the line `x` is.
    fn place(&self, x: &[f64]) -> f64 {
        let square: f64 = self.way.iter().map(|way| way * way).sum();
        let part = |(way, (x, from)): (&f64, (&f64, &f64))| way * (x - from);
        let ahead: f64 = self
            .way
            .iter()
            .zip(x.iter().zip(&self.from))
            .map(part)
            .sum();
        ahead / square
    }

    /// The curvatures along the line between the points `from + (first + i·step)·way`.
    fn curvatures<P: Pes>(
        &self,
        pes: &mut P,
        from: &[f64],
        first: f64,
        step: f64,
        intervals: u32,
    ) -> Result<Vec<f64>, SiError> {
        let d = self.way.len();
        let xs: Vec<f64> = (0..=intervals)
            .map(|i| first + f64::from(i) * step)
            .flat_map(|s| from.iter().zip(&self.way).map(move |(x, way)| x + s * way))
            .collect();
        let got = pes.evaluate(&xs, intervals as usize + 1, d, 1);
        let gradient = (got.gradient)
            .ok_or_else(|| SiError::runtime("the surface returned no forces beside the path"))?;
        let along: Vec<f64> = gradient
            .chunks_exact(d)
            .map(|force| force.iter().zip(&self.way).map(|(a, b)| a * b).sum())
            .collect();
        Ok(along
            .windows(2)
            .map(|two| (two[1] - two[0]) / step)
            .collect())
    }

    /// Whether the curvature changes at `x`, where the path has a jump.
    fn changes_at<P: Pes>(&self, pes: &mut P, x: &[f64]) -> Result<bool, SiError> {
        let found = self.curvatures(pes, x, -1.5 * BESIDE, BESIDE, 3)?;
        let largest = found[0].abs().max(found[2].abs());
        Ok((found[2] - found[0]).abs() >= LEAST * largest)
    }

    /// Whether there is a corner next to the turning point, mostly past it.
    fn has_a_corner<P: Pes>(&self, pes: &mut P) -> Result<bool, SiError> {
        // The corner lies in one interval, and the two beside that have it whole.
        let largest_change = |curvatures: &[f64]| {
            (curvatures
                .windows(3)
                .map(|three| (three[2] - three[0]).abs()))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0))
        };
        let found = self.curvatures(pes, &self.from, FROM, STEP, INTERVALS)?;
        let least = LEAST
            * found
                .iter()
                .fold(0.0_f64, |most, value| most.max(value.abs()));
        let (at, first) = largest_change(&found);
        let (mut start, mut step, mut change) = (FROM + at as f64 * STEP, STEP, first);
        for _ in 0..DIVISIONS {
            if change < least {
                return Ok(false);
            }
            step *= 0.5;
            let found = self.curvatures(pes, &self.from, start, step, 6)?;
            let (at, left) = largest_change(&found);
            start += at as f64 * step;
            change = left;
        }
        Ok(change >= least && change <= GROWS * first)
    }
}

/// Whether there is a corner near a turning point of the orbit of `rate`: where the
/// determinant found a jump of the curvature on the path, and else on the straight line
/// on from the turning points. That takes 4 forces for a jump and up to 43 for a line.
pub(super) fn is_near<P: Pes>(
    pes: &mut P,
    system: &ColdSystem<'_>,
    rate: &ColdRate,
) -> Result<bool, SiError> {
    let path = path_of(rate)?;
    let lines = [0.0, PI].map(|end| Line::through(&path.at_mapped(end), system.x_ts));
    for share in &rate.curvature_jumps {
        let x = path.at_mapped(path.map.forward(share * PI)?);
        let [one, other] = [&lines[0], &lines[1]].map(|line| (line.place(&x), line));
        let (place, line) = if one.0 >= other.0 { one } else { other };
        if place >= NEAR && line.changes_at(pes, &x)? {
            return Ok(true);
        }
    }
    for line in &lines {
        if line.has_a_corner(pes)? {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::super::crossover::Formula;
    use super::super::meeting::tests::Cornered;
    use super::*;
    use crate::uniform_rate::growth_beside_a_corner;
    use crate::PesDeriv;

    /// The orbit turns just past the corner.
    #[allow(clippy::unreadable_literal)]
    const PAST: Cornered = Cornered {
        height: 0.02479763038643274,
        width: 0.8180312105963925,
        strength: 0.6870757007407922,
        corner: 1.0628757666277504,
        kelvin: 315_775.024_804_07 / 1587.70995257043,
        levels_off: true,
        ends: f64::INFINITY,
    };
    /// The run gives this row no uniform rate.
    #[allow(clippy::unreadable_literal)]
    const REFUSED: Cornered = Cornered {
        height: 0.01645547468425486,
        width: 0.6893034211608953,
        strength: 10.481404609863645,
        corner: 0.6654454394698028,
        kelvin: 315_775.024_804_07 / 1207.4229539818552,
        levels_off: false,
        ends: 0.82,
    };
    const REASON: &str = "the surface has a corner near the turning point of the orbit";

    #[test]
    fn the_rate_beside_a_corner_has_the_width_of_the_whole_peak() {
        let report = PAST.run(true);
        let row = &report.results[0];
        let growth = growth_beside_a_corner(row.orbit.meeting).expect("a correction");
        let best = row.recommended.as_ref().expect("a recommendation");
        assert!(best.reason.starts_with(REASON), "{}", best.reason);
        assert_eq!((best.formula, row.status), (Formula::Uniform, "ok"));
        let bar = best.bar.expect("a bar");
        let miss = (best.ln_kappa - PAST.exact()).abs();
        assert!(miss < bar, "{miss} against {bar}");
        let uniform = row.uniform.as_ref().expect("a uniform rate");
        assert!(uniform.bar.next_order.expect("a part") > growth.abs());
        assert!(uniform.plain_without_corner);
    }

    #[test]
    fn a_smooth_barrier_has_no_corner() {
        let smooth = Cornered {
            strength: 0.0,
            ..PAST
        };
        let report = smooth.run(true);
        let row = &report.results[0];
        assert!(growth_beside_a_corner(row.orbit.meeting).is_some());
        let best = row.recommended.as_ref().expect("a recommendation");
        assert!(!best.reason.starts_with(REASON), "{}", best.reason);
    }

    #[test]
    fn a_row_without_a_uniform_rate_keeps_the_next_order_in_its_bar() {
        let report = REFUSED.run(true);
        let row = &report.results[0];
        let growth = growth_beside_a_corner(row.orbit.meeting).expect("a correction");
        let uniform = row.uniform.as_ref().expect("an attempt");
        assert!(uniform.refusal.is_some());
        let own = uniform.own.as_ref().expect("the orbit of the row");
        let along = own.next_order.abs() + own.next_order_here.abs();
        assert!(along > growth.abs());
        let best = row.recommended.as_ref().expect("a recommendation");
        let bar = best.bar.expect("a bar");
        assert!(bar >= best.ln_kappa.abs() + along, "{bar}");
    }

    /// Curvature 1 along the line up to `at`, and `1 + jump` from there on, with
    /// `noise` in the force that changes its sign from call to call.
    struct Bent {
        at: f64,
        jump: f64,
        noise: f64,
    }

    impl Pes for Bent {
        fn evaluate(&mut self, xs: &[f64], n: usize, _d: usize, _order: u8) -> PesDeriv {
            let gradient = |(i, x): (usize, &f64)| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                x + self.jump * (x - self.at).max(0.0) + sign * self.noise
            };
            PesDeriv {
                energy: vec![0.0; n],
                gradient: Some(xs[..n].iter().enumerate().map(gradient).collect()),
                hessian: None,
            }
        }
    }

    #[test]
    fn only_a_jump_of_the_curvature_near_the_turning_point_is_a_corner() {
        let line = Line::through(&[1.0], &[0.0]);
        let found = |at: f64, jump: f64, noise: f64| {
            line.has_a_corner(&mut Bent { at, jump, noise })
                .expect("an answer")
        };
        assert!(found(1.013, 0.5, 0.0));
        assert!(found(1.013, -0.5, 0.0));
        assert!(!found(1.013, 0.05, 0.0));
        assert!(!found(1.2, 0.5, 0.0));
        assert!(!found(1.013, 0.0, 0.0));
        assert!(!found(1.013, 0.0, 1.0e-3));
        let mut path = Bent {
            at: 0.9,
            jump: 0.5,
            noise: 0.0,
        };
        assert!(line.changes_at(&mut path, &[0.9]).expect("an answer"));
        assert!(!line.changes_at(&mut path, &[0.8]).expect("an answer"));
    }
}
