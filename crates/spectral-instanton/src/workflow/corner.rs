//! Whether the surface has a corner near a turning point of an orbit.
//!
//! The rate of an orbit has the width of its peak over the energies from the
//! curvature of the action at the orbit. Beside a corner that curvature changes
//! within the peak, and [`crate::uniform_rate::beside_a_corner`] corrects the width.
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
