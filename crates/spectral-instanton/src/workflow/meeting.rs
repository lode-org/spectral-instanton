//! Rates of an orbit that is about to meet another one.
//!
//! Beside a sharp corner of the barrier the period can have an extremum in the energy.
//! Two orbits meet there, and the plain rate grows without limit while the exact one
//! stays smooth. The uniform rate and its bar have this from
//! [`crate::OwnOrbit::new`] on. The plain rate stays as it is and says so.

use super::crossover::{integrated_formula, Formula};
use super::{RateRecord, UNCERTAIN};
use crate::uniform_rate::{growth_at_a_meeting, SMALL_GROWTH};

pub(super) fn mark(rows: &mut [RateRecord]) {
    for row in rows {
        let growth = growth_at_a_meeting(row.orbit.meeting);
        let plain =
            (row.ln_kappa).filter(|_| growth > SMALL_GROWTH && integrated_formula(row).is_none());
        let Some(plain) = plain else {
            continue;
        };
        // The integral over a soft direction leaves the growth in the rate, and only the
        // uniform rate puts it into the bar.
        let measured = (row.uniform.as_ref()).is_some_and(|own| own.ln_kappa.is_some());
        let moved = (row.recommended.as_ref())
            .filter(|best| best.formula == Formula::DirectionIntegrated && !measured)
            .map(|best| best.ln_kappa);
        let alone = row.recommended.is_none() || moved.is_some();
        let plain = moved.unwrap_or(plain);
        let which = if alone { "this rate" } else { "the plain rate" };
        row.warn(&format!(
            "{which} is uncertain: its orbit is about to meet another one. The plain rate grows \
             without limit there and the exact one does not. Without that growth ln kappa is \
             {:.3} in place of {plain:.3}",
            plain - growth
        ));
        if alone && row.status == "ok" {
            row.status = UNCERTAIN;
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::crossover::{tests::row, Formula, Recommendation};
    use super::super::tests::{measurement_row, proton, report_of};
    use super::super::{run_generic, Geometry, KbConvention, WorkflowCommand, WorkflowReport};
    use super::*;
    use crate::{converged_1d_scattering, Pes, PesDeriv, SiError, KB_DEFAULT};

    /// `H exp(-q² - f)` of one hydrogen atom with `q = x / L`, and beyond the corner
    /// at `q = a`, with `p = q - a`, `f = c p² / (1 + p²)`, or `f = c p²` where it does
    /// not level off.
    #[derive(Clone, Copy)]
    pub(in super::super) struct Cornered {
        pub height: f64,
        pub width: f64,
        pub strength: f64,
        pub corner: f64,
        pub kelvin: f64,
        pub levels_off: bool,
        /// The surface has no numbers from this `q` on.
        pub ends: f64,
    }

    /// Two orbits meet on both. The first has its rate from the orbit of the row, and
    /// the second from those next to the crossover. At 158.9127 K the two of the first
    /// lie so close together that the orbit has no plain rate.
    const FAR: Cornered = Cornered {
        height: 0.007_699_497_045_925_516,
        width: 0.689_867_941_831_534_9,
        strength: 24.948_031_727_976_13,
        corner: 0.871_022_844_429_080_4,
        kelvin: 158.920_680_857_664_48,
        levels_off: true,
        ends: f64::INFINITY,
    };
    const NEAR: Cornered = Cornered {
        height: 0.015_236_754_001_381_704,
        width: 0.495_858_192_438_364_76,
        strength: 1.061_507_830_074_788,
        corner: 0.443_463_282_337_821_1,
        kelvin: 315_775.024_804_07 / 826.539_695_035_250_8,
        levels_off: true,
        ends: f64::INFINITY,
    };
    /// Only an orbit next to that of the row is close enough to another one.
    const BESIDE: Cornered = Cornered {
        height: 0.006_824_675_105_564_807,
        width: 0.533_066_035_109_675,
        strength: 1.431_399_780_819_544_4,
        corner: 0.699_579_878_860_01,
        kelvin: 315_775.024_804_07 / 1_475.554_332_866_326_8,
        levels_off: true,
        ends: f64::INFINITY,
    };
    /// The orbit is close enough to another one for the bar and not for the rate.
    const SMALL: Cornered = Cornered {
        height: 0.019_025_477_777_791_84,
        width: 0.485_021_236_876_065_96,
        strength: 23.544_226_930_354_423,
        corner: 0.759_822_720_004_796_2,
        kelvin: 315_775.024_804_07 / 830.695_031_542_286_8,
        levels_off: true,
        ends: f64::INFINITY,
    };
    const MASS: f64 = 1.008 * 1_822.888_486;

    impl Cornered {
        fn at(&self, x: f64) -> [f64; 3] {
            let q = x / self.width;
            if q >= self.ends {
                return [f64::NAN; 3];
            }
            let p = (q - self.corner).max(0.0);
            let level = f64::from(u8::from(self.levels_off));
            let s = 1.0 + level * p * p;
            let bent = f64::from(u8::from(q > self.corner)) * self.strength;
            let [f, f1, f2] = [
                p * p / s,
                2.0 * p / (s * s),
                (2.0 - 6.0 * level * p * p) / s.powi(3),
            ]
            .map(|part| bent * part);
            let slope = 2.0 * q + f1;
            let value = self.height * (-q * q - f).exp();
            [
                value,
                -slope * value / self.width,
                (slope * slope - 2.0 - f2) * value / (self.width * self.width),
            ]
        }

        pub fn run(&self, uniform: bool) -> WorkflowReport {
            let geometry = Geometry {
                symbols: vec!["H".to_string()],
                coordinates_bohr: vec![0.0],
                masses_au: vec![MASS],
                cell_angstrom: [0.0; 9],
                periodic_axes: [false; 3],
                fixed: vec![false],
            };
            let mut config = proton("");
            config.kb_convention = KbConvention::default();
            config.uniform = Some(uniform);
            config.temperatures = vec![self.kelvin];
            let mut report = report_of(measurement_row("ok", None));
            report.results.clear();
            let (command, mut pes) = (WorkflowCommand::Rate, *self);
            run_generic(
                &config,
                command,
                &geometry,
                self.height,
                &mut pes,
                &mut report,
            );
            report
        }

        pub fn exact(&self) -> f64 {
            let beta = 1.0 / (KB_DEFAULT * self.kelvin);
            let value = |x: f64| self.at(x)[0];
            converged_1d_scattering(&value, MASS, beta, 0.0, 0.0, self.height, 8.0)
                .expect("an exact rate")
                .ln_kappa
        }
    }

    impl Pes for Cornered {
        fn evaluate(&mut self, xs: &[f64], n: usize, _d: usize, order: u8) -> PesDeriv {
            let found: Vec<_> = xs[..n].iter().map(|x| self.at(*x)).collect();
            let all = |at: usize| found.iter().map(|value| value[at]).collect();
            PesDeriv {
                energy: all(0),
                gradient: (order >= 1).then(|| all(1)),
                hessian: (order >= 2).then(|| all(2)),
            }
        }

        fn has_directional_second_derivative(&self) -> bool {
            false
        }

        fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
            Ok(vec![self.at(x[0])[2] * v[0]])
        }
    }

    #[test]
    fn a_rate_where_two_orbits_meet_is_uncertain_or_has_a_bar_for_it() {
        for (barrier, of_the_row) in [(FAR, true), (NEAR, false)] {
            let exact = barrier.exact();
            let alone = &barrier.run(false).results[0];
            let plain = alone.ln_kappa.expect("a plain rate");
            let growth = growth_at_a_meeting(alone.orbit.meeting);
            assert!(growth > SMALL_GROWTH, "{growth}");
            assert!(plain - exact > 100.0 * alone.stopping_bar.total.expect("a bar"));
            assert_eq!(alone.status, UNCERTAIN);
            let warning = alone.warning.as_ref().expect("a warning");
            assert!(warning.contains("this rate is uncertain"), "{warning}");
            assert!(warning.contains(&format!("{:.3}", plain - growth)));

            let both = &barrier.run(true).results[0];
            assert_eq!((both.ln_kappa, both.status), (Some(plain), "ok"));
            let warning = both.warning.as_ref().expect("a warning");
            assert!(warning.contains("the plain rate is uncertain"), "{warning}");
            let best = both.recommended.as_ref().expect("a recommendation");
            let bar = best.bar.expect("a bar");
            assert_eq!(best.formula, Formula::Uniform);
            let miss = (best.ln_kappa - exact).abs();
            assert!(miss < bar, "{} against {exact}, bar {bar}", best.ln_kappa);
            let uniform = both.uniform.as_ref().expect("a uniform rate");
            assert_eq!(uniform.bar.orbits == Some(0.0), of_the_row);
            assert!(uniform.bar.next_order.expect("a part") > growth);
        }
    }

    #[test]
    fn a_small_growth_of_the_plain_rate_is_in_the_bar_and_moves_no_rate() {
        let row = &SMALL.run(true).results[0];
        let growth = growth_at_a_meeting(row.orbit.meeting);
        assert!(growth > 0.1 && growth < SMALL_GROWTH, "{growth}");
        let own = row.uniform.as_ref().expect("a uniform rate");
        assert_eq!(own.bar.orbits, Some(0.0));
        assert!(own.bar.next_order.expect("a part") > growth);
        let miss = own.ln_kappa.expect("a rate") - SMALL.exact();
        assert!(miss.abs() < 0.1, "{miss}");
    }

    #[test]
    fn the_bar_stays_where_only_a_neighbour_is_about_to_meet_another_orbit() {
        let row = &BESIDE.run(true).results[0];
        assert!(row.orbit.meeting.expect("a ratio") < 1.0);
        assert!(!row
            .warning
            .as_ref()
            .is_some_and(|text| text.contains("uncertain")));
        let part = row.uniform.as_ref().and_then(|own| own.bar.next_order);
        assert!(part.expect("a part") > 0.35, "{part:?}");
    }

    #[test]
    fn only_a_plain_rate_that_grows_by_enough_loses_its_ok() {
        let marked = |meeting, best: Option<Formula>| {
            let mut row = row(5.0, 5.0);
            row.bend = None;
            row.orbit.meeting = meeting;
            row.recommended = best.map(|formula| Recommendation {
                formula,
                ln_kappa: 4.0,
                bar: Some(1.0),
                reason: String::new(),
                zero_point_push: 0.0,
                numerical: 0.0,
            });
            mark(std::slice::from_mut(&mut row));
            (row.status, row.warning)
        };
        for meeting in [None, Some(-20.0), Some(0.9), Some(1.6)] {
            for best in [
                None,
                Some(Formula::Uniform),
                Some(Formula::DirectionIntegrated),
            ] {
                assert_eq!(marked(meeting, best), ("ok", None), "{meeting:?}");
            }
        }
        let (status, warning) = marked(Some(1.0_f64.exp().powi(2)), None);
        assert_eq!(status, UNCERTAIN);
        assert!(warning
            .expect("a warning")
            .contains("4.000 in place of 5.000"));
        let (status, warning) = marked(Some(1.7), Some(Formula::Uniform));
        assert_eq!(status, "ok");
        assert!(warning.expect("a warning").starts_with("the plain rate"));
        let over_the_direction = Some(Formula::DirectionIntegrated);
        let (status, warning) = marked(Some(1.0_f64.exp().powi(2)), over_the_direction);
        assert_eq!(status, UNCERTAIN);
        assert!(warning
            .expect("a warning")
            .contains("3.000 in place of 4.000"));
    }
}
