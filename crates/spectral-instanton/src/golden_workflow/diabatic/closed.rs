//! Products in two or three coordinates that a barrier closes.
//!
//! The levels of the coupled coordinates sit around the reactant and end before the barrier, and the
//! instanton and the integral over the time have only the first pass. All of them take such a
//! product for an open one. The barrier is the lowest pass of the product over the whole surface.
//! The system crosses it with its other vibrations, so their zero-point energy counts on both sides.

use super::Diabatic;
use crate::golden_workflow::line_check::Line;
use crate::golden_workflow::lowest_pass::{Product, WayOut};
use crate::golden_workflow::KCAL_MOL;
use crate::linalg::eigvalsh;
use crate::nonadiabatic_lobatto::{mass_weighted, row_major, LobattoGoldenRate};

/// Highest pass that is looked for, above the lowest level of the reactant, in hartree. Behind a
/// higher one only the straight line through the hop is left.
const HIGHEST: f64 = 0.2;

/// For three coordinates without a rate from the outgoing waves, and for more. Nothing shows what
/// comes back there.
const SENDS_BACK: &str = "the product turns up again behind the crossing, so a part of the system \
    comes back. The rate is that of the first pass, and nothing says how far it is from the exact \
    one. In known cases it was up to 1.33 times too high and up to 25 % too low";

impl Diabatic {
    /// Why no rate of the first pass is the rate of these states. `paths` have a part of the rate, with
    /// their wells. Without one the reactant starts from its lowest level at the crossings of the
    /// file.
    pub(super) fn closed_by_a_pass(&self, paths: &[(usize, &LobattoGoldenRate)]) -> Option<String> {
        let zero_point = |well: usize| 0.5 * self.frequencies[well].iter().sum::<f64>();
        let reactant = &self.states[0];
        let levels = self.minima().enumerate();
        let levels = levels.map(|(well, place)| reactant.energy(place) + zero_point(well));
        let lowest = levels.fold(f64::INFINITY, f64::min);
        let starts: Vec<(usize, &[f64], f64)> = match paths {
            [] => {
                let wells = 0..self.frequencies.len();
                let all = wells.flat_map(|well| {
                    let crossings = self.crossings.iter();
                    crossings.map(move |crossing| (well, &crossing[..], lowest))
                });
                all.collect()
            }
            _ => {
                let own = paths.iter().map(|(well, path)| {
                    let energy = reactant.energy(path.orbit.turning_reactant());
                    let hop = path.orbit.hop();
                    let across = self.zero_point_across(*well, hop).unwrap_or(0.0);
                    (*well, hop, (energy + across).max(lowest))
                });
                own.collect()
            }
        };
        let ends = starts.into_iter().filter_map(|(well, hop, level)| {
            let minimum = self.minimum(well);
            let product = Product {
                surface: &self.states[1],
                masses: &self.masses,
                widths: self.widths(well)?,
            };
            match product.way_out(minimum, hop, lowest + HIGHEST) {
                WayOut::Open => None,
                WayOut::Behind(pass) => Some(pass.energy + pass.across - level),
                WayOut::NotFound => {
                    let line = Line::new(self, minimum, hop).ok()?;
                    let barrier = line.closing_barrier(level);
                    barrier.or(line.sends_back().then_some(0.0))
                }
            }
        });
        // Not positive where the system passes over the barrier.
        let highest = ends.max_by(f64::total_cmp)?;
        if !(highest > 0.0) {
            return (self.masses.len() > 2).then(|| SENDS_BACK.to_string());
        }
        let from = match paths {
            [] => "the lowest level of the reactant",
            _ => "the energy of the path",
        };
        Some(format!(
            "a barrier of {:.1} kcal/mol above {from} closes the product. The rate is that of the \
             first pass and leaves out what comes back from the barrier and what goes through it, so \
             it can be wrong by many powers of ten",
            highest / KCAL_MOL
        ))
    }

    /// The same for a product that is open and turns up again on the lines from the wells to the hops
    /// of the `paths`, where the coordinates are too many for a search over the whole surface.
    pub(super) fn sends_back_on_lines(
        &self,
        paths: &[(usize, &LobattoGoldenRate)],
    ) -> Option<String> {
        let sends_back = paths.iter().any(|(well, path)| {
            let line = Line::new(self, self.minimum(*well), path.orbit.hop());
            line.is_ok_and(|line| line.sends_back())
        });
        sends_back.then(|| SENDS_BACK.to_string())
    }

    /// Mass-weighted Hessian of the reactant in this well, row-major.
    fn curvatures(&self, well: usize) -> Option<Vec<f64>> {
        let hessian = self.states[0].hessian(self.minimum(well));
        Some(row_major(&mass_weighted(&hessian, &self.masses).ok()?))
    }

    /// Width of the lowest level of a well along each coordinate, mass-weighted.
    fn widths(&self, well: usize) -> Option<Vec<f64>> {
        let own = self.curvatures(well)?;
        let diagonal = own.iter().step_by(self.masses.len() + 1);
        let widths = diagonal.map(|curvature| curvature.sqrt().recip().sqrt());
        let widths: Vec<f64> = widths.collect();
        widths
            .iter()
            .all(|width| width.is_finite())
            .then_some(widths)
    }

    /// Zero-point energy of the vibrations of a well across the straight line to `hop`.
    fn zero_point_across(&self, well: usize, hop: &[f64]) -> Option<f64> {
        let d = self.masses.len();
        let way = hop.iter().zip(self.minimum(well)).zip(&self.masses);
        let way: Vec<f64> = way.map(|((x, start), m)| (x - start) * m.sqrt()).collect();
        let length = rgsafemath_core::blue_norm2(&way);
        let keep =
            |i: usize, k: usize| f64::from(u8::from(i == k)) - way[i] / length * (way[k] / length);
        let own = self.curvatures(well)?;
        let across = (0..d * d).map(|cell| {
            let (i, k) = (cell / d, cell % d);
            let parts = (0..d * d).map(|other| {
                let (a, b) = (other / d, other % d);
                keep(i, a) * own[other] * keep(b, k)
            });
            parts.sum::<f64>()
        });
        let curvatures = eigvalsh(&across.collect::<Vec<_>>(), d).ok()?;
        // The lowest one is the line itself, without a curvature.
        let zero_points = curvatures[1..].iter().map(|own| 0.5 * own.max(0.0).sqrt());
        Some(zero_points.sum()).filter(|sum: &f64| sum.is_finite())
    }
}
