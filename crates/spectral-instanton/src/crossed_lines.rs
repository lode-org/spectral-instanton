//! Two crossing lines with a weak constant coupling.
//!
//! One coordinate `x` with the mass `m` moves on
//! ```text
//! V_0(x) = F_0 x,    V_1(x) = F_1 x,    F_0 F_1 < 0.
//! ```
//! The transmission by the golden rule at a fixed energy is an Airy function, so it is a
//! reference for an instanton at a fixed energy. Every diabatic crossing looks like this
//! close to the crossing point. There is no bound reactant, and energies count from the
//! crossing.
//!
//! Everything is in atomic units.

use std::f64::consts::PI;

use rgsafemath_core::{exact_sum_f64, exp_certified, gamma, ln_certified};

use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::nonadiabatic_lobatto::LobattoGoldenSeed;
use crate::pes::{Pes, PesDeriv};

/// Relative change of the Airy integral between two step widths that is accepted.
const CONVERGED: f64 = 1e-12;
const MAX_HALVINGS: usize = 12;
/// `sigma s^2` where the Airy integral ends.
const DECAYED_EXPONENT: f64 = 40.0;

/// The logarithm of an exact quantity.
#[derive(Clone, Copy, Debug)]
pub struct ExactLog {
    pub log: f64,
    /// Estimated error of `log`.
    pub error: f64,
}

/// `Ai(z) = exp(log_scale) value`.
#[derive(Clone, Copy, Debug)]
struct ScaledAiry {
    log_scale: f64,
    value: f64,
    /// Estimated error of `value`.
    error: f64,
}

/// The integral over the line `t = s + i sigma`,
/// ```text
/// Ai(z) = exp(sigma^3 / 3 - z sigma) / pi
///         int_0^inf exp(-sigma s^2) cos(s^3 / 3 + (z - sigma^2) s) ds.
/// ```
/// `sigma = sqrt(z)` is the saddle, where the exponential is all of the decay of `Ai`. The
/// integrand is even and analytic, so the trapezoidal rule converges exponentially.
fn airy(z: f64) -> Result<ScaledAiry, SiError> {
    let sigma = if z > 1.0 {
        z.sqrt()
    } else {
        1.0 / (1.0 + z.abs()).sqrt()
    };
    let end = (DECAYED_EXPONENT / sigma).sqrt();
    let phase = |s: f64| (s * s / 3.0 + z - sigma * sigma) * s;
    let integral = |steps: usize| {
        let width = end / steps as f64;
        let (mut terms, mut bounds) = (vec![0.5 * width], vec![0.0]);
        for j in 1..=steps {
            let s = j as f64 * width;
            let size = width * exp_certified(-sigma * s * s);
            terms.push(size * phase(s).cos());
            bounds.push(size * (1.0 + DECAYED_EXPONENT + phase(s).abs()));
        }
        (exact_sum_f64(&terms), gamma(8) * exact_sum_f64(&bounds))
    };
    let mut steps = 32;
    let (mut value, _) = integral(steps);
    for _ in 0..MAX_HALVINGS {
        steps *= 2;
        let (finer, rounding) = integral(steps);
        let change = (finer - value).abs();
        value = finer;
        if change <= CONVERGED * value.abs() + rounding {
            return Ok(ScaledAiry {
                log_scale: (sigma * sigma / 3.0 - z) * sigma,
                value: value / PI,
                error: (change + rounding) / PI,
            });
        }
    }
    Err(SiError::coarse("the integral of Ai did not converge"))
}

/// `ln Ai^2(z)`, and NaN where the integral does not converge.
pub(crate) fn ln_airy_square(z: f64) -> f64 {
    airy(z).map_or(f64::NAN, |airy| {
        2.0 * (airy.log_scale + ln_certified(airy.value.abs()))
    })
}

/// A potential that is a straight line through the origin.
#[derive(Clone, Copy, Debug)]
pub struct Line {
    slope: f64,
}

impl Pes for Line {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        PesDeriv {
            energy: xs.iter().map(|x| self.slope * x).collect(),
            gradient: (deriv >= 1).then(|| vec![self.slope; n_geom * n_dof]),
            hessian: (deriv >= 2).then(|| vec![0.0; n_geom * n_dof * n_dof]),
        }
    }
}

/// The two lines and the mass.
#[derive(Clone, Copy, Debug)]
pub struct CrossedLines {
    mass: f64,
    slopes: [f64; 2],
}

impl CrossedLines {
    /// Lines with the slopes of the reactant and of the product, of opposite sign.
    pub fn new(mass: f64, slopes: [f64; 2]) -> Result<Self, SiError> {
        if !(mass.is_finite() && mass > 0.0) {
            return Err(SiError::value("the mass has to be positive"));
        }
        if !slopes.iter().all(|slope| slope.is_finite()) || slopes[0] * slopes[1] >= 0.0 {
            return Err(SiError::value(
                "the two slopes have to be finite and of opposite sign",
            ));
        }
        Ok(Self { mass, slopes })
    }

    /// `(F^4 / (2 m dF^2))^(1/3)` with `F^2 = |F_0 F_1|` and `dF = |F_0 - F_1|`, the energy
    /// that the argument of the Airy function counts in.
    fn energy_unit(&self) -> f64 {
        let [reactant, product] = self.slopes;
        let ratio = reactant * product / (reactant - product);
        (ratio * ratio / (2.0 * self.mass)).cbrt()
    }

    /// Both lines with a constant coupling.
    pub fn pair(&self, beta: f64, coupling: f64) -> Result<DiabaticPair<Line, Line>, SiError> {
        let [reactant, product] = self.slopes.map(|slope| Line { slope });
        DiabaticPair::new(reactant, product, coupling, 1.0, vec![self.mass], beta)
    }

    /// The hop at the crossing, with the times for which both paths turn there.
    pub fn crossing_seed(&self, beta: f64) -> LobattoGoldenSeed {
        let [reactant, product] = self.slopes.map(f64::abs);
        LobattoGoldenSeed {
            hop: vec![0.0],
            tau: beta * product / (reactant + product),
            reactant: vec![0.0],
            reactant_energy_override: Some(0.0),
            turning_reactant: None,
            turning_product: None,
        }
    }

    /// `beta` of the path at `energy` without its prefactor, and one of the same size at the
    /// crossing.
    pub fn leading_beta(&self, energy: f64) -> f64 {
        let depth = -energy / self.energy_unit();
        2.0 * depth.max(0.4).sqrt() / self.energy_unit()
    }

    /// Logarithm of the exact cumulative probability of the golden rule,
    /// ```text
    /// N(E) = 4 pi^2 Delta^2 (2 m / (F dF))^(2/3) Ai^2(-E / unit),
    /// ```
    /// with `unit = (F^4 / (2 m dF^2))^(1/3)`. It oscillates above the crossing, and it is refused
    /// where it is zero to rounding.
    pub fn log_exact_probability(&self, energy: f64, coupling: f64) -> Result<ExactLog, SiError> {
        if !energy.is_finite() || !coupling.is_finite() || coupling == 0.0 {
            return Err(SiError::value(
                "the energy and the coupling have to be finite and the coupling not zero",
            ));
        }
        let airy = airy(-energy / self.energy_unit())?;
        let error = 2.0 * airy.error / airy.value.abs();
        if error.is_nan() || error > 1e-3 {
            return Err(SiError::runtime(
                "the exact probability is zero to rounding at this energy",
            ));
        }
        let [reactant, product] = self.slopes;
        let mean = (reactant * product).abs().sqrt();
        let scale = 2.0 * self.mass / (mean * (reactant - product).abs());
        let terms = [
            2.0 * ln_certified(2.0 * PI * coupling.abs()),
            2.0 / 3.0 * ln_certified(scale),
            2.0 * airy.log_scale,
            2.0 * ln_certified(airy.value.abs()),
        ];
        let size: f64 = terms.iter().map(|term| term.abs()).sum();
        Ok(ExactLog {
            log: exact_sum_f64(&terms),
            error: error + gamma(16) * size,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nonadiabatic_lobatto::{lobatto_golden_rule_rate, LobattoGoldenOptions, ReactantCheck};

    /// DLMF 9.2 at zero, and `mpmath.airyai` in 30 digits.
    const AIRY: [(f64, f64); 7] = [
        (0.0, 0.355_028_053_887_817_2),
        (0.5, 0.231_693_606_480_833_49),
        (1.0, 0.135_292_416_312_881_42),
        (2.0, 0.034_924_130_423_274_38),
        (10.0, 1.104_753_255_289_868_6e-10),
        (-1.0, 0.535_560_883_292_352_1),
        (-5.0, 0.350_761_009_024_114_3),
    ];

    #[test]
    fn the_airy_function_has_its_known_values() {
        for (z, expected) in AIRY {
            let got = airy(z).unwrap();
            let value = got.log_scale.exp() * got.value;
            assert!(
                (value / expected - 1.0).abs() < 1e-13,
                "Ai({z}) = {value}, not {expected}"
            );
            assert!(got.error < 1e-12 * got.value.abs(), "{z}: {:e}", got.error);
        }
        let far = airy(400.0).unwrap();
        let log = far.log_scale + far.value.ln();
        // The first two terms of the asymptotic series.
        let zeta = 2.0 / 3.0 * 8000.0;
        let expected =
            -zeta - 0.5 * PI.ln() - 0.25 * 400.0_f64.ln() - 2.0_f64.ln() - 5.0 / 72.0 / zeta;
        assert!((log - expected).abs() < 1e-7, "{log} {expected}");
    }

    fn lines() -> CrossedLines {
        CrossedLines::new(1836.0, [0.03, -0.05]).unwrap()
    }

    /// `k Z = int N(E) exp(-beta E) dE / 2 pi` in closed form.
    fn log_thermal_flux(lines: &CrossedLines, beta: f64, coupling: f64) -> f64 {
        let unit = lines.energy_unit();
        let [reactant, product] = lines.slopes;
        let mean = (reactant * product).abs().sqrt();
        let scale = 2.0 * lines.mass / (mean * (reactant - product).abs());
        let reduced = beta * unit;
        (2.0 * PI * coupling * coupling * unit).ln() + 2.0 / 3.0 * scale.ln()
            - (2.0 * (PI * reduced).sqrt()).ln()
            + reduced.powi(3) / 12.0
    }

    /// The transform of the exact probability is a check of its scale.
    #[test]
    fn the_exact_probability_has_the_exact_thermal_transform() {
        let lines = lines();
        let (unit, coupling) = (lines.energy_unit(), 1e-4);
        let beta = 1.5 / unit;
        let width = 0.01 * unit;
        let terms: Vec<f64> = (-4000..1200)
            .filter_map(|j| {
                let energy = -(j as f64) * width;
                let exact = lines.log_exact_probability(energy, coupling).ok()?;
                Some((exact.log - beta * energy).exp() * width / (2.0 * PI))
            })
            .collect();
        let sum = exact_sum_f64(&terms).ln();
        let expected = log_thermal_flux(&lines, beta, coupling);
        assert!((sum - expected).abs() < 1e-6, "{sum} {expected}");
    }

    /// The action of two lines is exact, and so is their thermal instanton. Both the hop and
    /// the time are off in the second start.
    #[test]
    fn the_thermal_instanton_of_two_lines_is_exact() {
        let lines = lines();
        let options = LobattoGoldenOptions {
            hop_held: true,
            reactant_check: ReactantCheck::NoReactant,
            ..LobattoGoldenOptions::default()
        };
        for reduced in [0.5, 1.5, 4.0] {
            let beta = reduced / lines.energy_unit();
            for (hop, time) in [(0.0, 1.0), (0.05, 1.1)] {
                let mut seed = lines.crossing_seed(beta);
                (seed.hop[0], seed.tau) = (hop, time * seed.tau);
                let mut pair = lines.pair(beta, 1e-4).unwrap();
                let got = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
                let expected = log_thermal_flux(&lines, beta, 1e-4);
                assert!(
                    (got.log_rate - expected).abs() < 1e-8,
                    "{reduced} {hop}: {} {expected}",
                    got.log_rate
                );
                assert!(got.error.total().unwrap() < 1e-5);
            }
        }
    }

    #[test]
    fn slopes_of_the_same_sign_are_refused() {
        assert!(CrossedLines::new(1.0, [0.1, 0.2]).is_err());
        assert!(CrossedLines::new(1.0, [0.1, 0.0]).is_err());
        assert!(CrossedLines::new(-1.0, [0.1, -0.2]).is_err());
    }
}
