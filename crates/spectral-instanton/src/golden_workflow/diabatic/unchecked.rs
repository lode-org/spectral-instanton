//! Error of an instanton in several coordinates that has no exact rate beside it.
//!
//! The straight line from the minimum to the hop has an exact rate, and the instanton over it shows
//! what steepest descent misses there. The other coordinates add two things that the line does not
//! see. The rate has the harmonic partition function of the reactant, and the next order at the
//! minimum shows what that leaves out. And the curvatures at the hop couple the coordinates: with
//! quadratic surfaces the integral over the time is known, in all coordinates and on the line. The
//! error is the sum of the ratio on the line and of both differences between all coordinates and the
//! line, without a number that is chosen. Of 133 rates of random models in two coordinates, which
//! are known from a grid, it held 129, and the farthest was outside by a factor of 1.4.

use rgsafemath_core::{blue_norm2, exact_dot_f64, exp_certified, ln_certified};

use super::{Diabatic, Found};
use crate::diabatic_states::Polynomial;
use crate::golden_workflow::correlation::Correlation;
use crate::golden_workflow::line_check::Line;
use crate::nonadiabatic_lobatto::{mass_weighted, per_root_mass, row_major};

const ESTIMATED: &str = "no exact rate is known, so the error bar is an estimate";
const NO_LINE: &str = "the straight line to the hop has no exact rate to compare with";

/// The parts of the error, each with what it comes from.
pub(super) struct Estimate([(f64, &'static str); 3]);

impl Estimate {
    /// Error of `ln k`.
    pub fn log_error(&self) -> f64 {
        self.0.iter().map(|(part, _)| part.abs()).sum()
    }

    /// Whether `reason` is the [`Self::warning`] of an estimate.
    pub fn is_warning(reason: &str) -> bool {
        reason.starts_with(ESTIMATED)
    }

    pub fn warning(&self) -> String {
        let size = |part: &(f64, &str)| part.0.abs();
        let largest = self.0.iter().max_by(|a, b| size(a).total_cmp(&size(b)));
        let (part, origin) = largest.expect("an estimate has three parts");
        format!(
            "{ESTIMATED} and can be too small. Its largest part, a factor of {:.2}, is {origin}",
            exp_certified(part.abs())
        )
    }
}

impl Diabatic {
    /// The error of a row whose rate is that of one path, from the instanton over the exact rate
    /// `on_line` of each path, or what is missing for it. This is for one well and for several
    /// coordinates, because with one the line is the whole model.
    pub(super) fn estimate(
        &self,
        paths: &[Found],
        counts: impl Fn(&Found) -> bool,
        on_line: &[Option<f64>],
        beta: f64,
    ) -> Result<Estimate, &'static str> {
        let own = paths.iter().zip(on_line);
        let mut own = own.filter(|(path, _)| counts(path) && !path.repeats && path.rate.is_some());
        let only = own.next().filter(|_| own.next().is_none());
        let only = only.and_then(|(path, ratio)| Some((path, &path.solved()?.orbit, *ratio)));
        let (path, orbit, ratio) = only.ok_or("the rate is not that of one path")?;
        let ratio = ratio.ok_or(NO_LINE)?;
        let (minimum, hop) = (self.minimum(path.well), orbit.hop());

        let line = Line::new(self, minimum, hop).map_err(|_| NO_LINE)?;
        let anharmonic = |states: &Self| {
            if states.states[0].degree() <= 2 {
                return Some(0.0);
            }
            states
                .over_time(0, beta)
                .ok()?
                .ln_anharmonic_partition()
                .ok()
        };
        let reactant = anharmonic(self).zip(anharmonic(line.states()));
        let reactant = reactant.map(|(all, on_line)| all - on_line);
        let reactant = reactant.ok_or(
            "the next order of the partition function of the reactant is not known at its minimum",
        )?;

        let way = hop.iter().zip(minimum).zip(&self.masses);
        let way: Vec<f64> = way
            .map(|((x, start), mass)| (x - start) * mass.sqrt())
            .collect();
        let length = blue_norm2(&way);
        let direction: Vec<f64> = way.iter().map(|part| part / length).collect();
        let time = beta - orbit.tau();
        let at_hop = |direction| self.log_ratio_at(hop, direction, time, beta);
        let coupled = at_hop(None).zip(at_hop(Some(&direction)));
        let coupled = coupled.map(|(all, on_line)| all - on_line);
        let coupled = coupled
            .ok_or("the quadratic surfaces at the hop have no integral over the time that ends")?;

        let parts = [
            (
                ln_certified(ratio),
                "the instanton over the exact rate on the straight line to the hop",
            ),
            (
                reactant,
                "the anharmonic part of the reactant beside the straight line to the hop",
            ),
            (
                coupled,
                "the coupling of the other coordinates to the straight line to the hop",
            ),
        ];
        let known = parts.iter().all(|(part, _)| part.is_finite());
        known
            .then_some(Estimate(parts))
            .ok_or("one of its parts is not a number")
    }

    /// `ln` of the instanton over the first pass of the integral over the time, for the quadratic
    /// surfaces that the states have at the hop: in all coordinates, or along one `direction` in
    /// mass-weighted coordinates. `time` is that of the path.
    fn log_ratio_at(
        &self,
        hop: &[f64],
        direction: Option<&[f64]>,
        time: f64,
        beta: f64,
    ) -> Option<f64> {
        let surface = |state: &Polynomial| -> Option<(f64, Vec<f64>, Vec<f64>)> {
            let local = state.local(hop);
            let hessian = row_major(&mass_weighted(&local.hessian, &self.masses).ok()?);
            let gradient = per_root_mass(&local.gradient, &self.masses);
            let Some(direction) = direction else {
                return Some((local.energy, gradient, hessian));
            };
            let rows = hessian.chunks(direction.len());
            let turned: Vec<f64> = rows.map(|row| exact_dot_f64(row, direction)).collect();
            let slope = exact_dot_f64(&gradient, direction);
            Some((
                local.energy,
                vec![slope],
                vec![exact_dot_f64(&turned, direction)],
            ))
        };
        let surfaces = [surface(&self.states[0])?, surface(&self.states[1])?];
        let surfaces = surfaces.each_ref().map(|(e, g, h)| (*e, &g[..], &h[..]));
        Correlation::new(surfaces, beta)
            .ok()?
            .log_over_first_pass(time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_is_the_sum_of_the_parts_and_the_warning_names_the_largest_one() {
        let estimate = Estimate([(0.1, "one"), (-0.3, "two"), (0.2, "three")]);
        assert!((estimate.log_error() - 0.6).abs() < 1e-15);
        assert!(estimate.warning().ends_with("a factor of 1.35, is two"));
    }
}
