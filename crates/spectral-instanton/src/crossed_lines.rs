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

use rgsafemath_core::{exact_sum_f64, exp_certified, expm1_certified, gamma, ln_certified};

use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::nonadiabatic_lobatto::LobattoGoldenSeed;
use crate::pes::{Pes, PesDeriv};
use crate::quad::gauss_legendre_rule;

/// Relative change of the Airy integral between two step widths that is accepted.
const CONVERGED: f64 = 1e-12;
const MAX_HALVINGS: usize = 12;
/// `sigma s^2` where the Airy integral ends.
const DECAYED_EXPONENT: f64 = 40.0;
/// `-z` from which `Ai(z)` is its asymptotic series. The integral is `exp(-sqrt(-z))` times as
/// large as `Ai` and loses that part of its digits, and the smallest term of the series is
/// `exp(-4/3 (-z)^(3/2))` of the first.
const OSCILLATING: f64 = 16.0;
/// Largest error of the phase of `Ai` in radians.
const MAX_PHASE_ERROR: f64 = 1e-3;

/// Widths from the crossing where the middle of an interval has the mean of the probability of
/// Landau and Zener to 1e-4.
const FAR: f64 = 20.0;
/// Points for the mean closer to the crossing.
const ROOT_POINTS: usize = 16;

/// Largest change of the phase over one step through the crossing at a finite coupling, and how far
/// beyond its turning points the two states are uncoupled, in units of the square of the momentum.
const STEP_PHASE: f64 = 0.1;
const UNCOUPLED: f64 = 60.0;
/// Action of a barrier between which the passage goes over from the solution to the orbit. Below
/// it the solution loses its digits, and the orbit has an error of about `0.1 / action`.
const LONG_ORBIT: [f64; 2] = [7.0, 10.0];
/// Gauss points for this action.
const ORBIT_POINTS: usize = 48;

/// The logarithm of an exact quantity.
#[derive(Clone, Copy, Debug)]
pub struct ExactLog {
    pub log: f64,
    /// Estimated error of `log`.
    pub error: f64,
}

/// `Ai(z) = exp(log_scale) value`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaledAiry {
    pub log_scale: f64,
    pub value: f64,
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
///
/// Far below zero this is a large factor times a small integral, and there [`oscillating_airy`]
/// is used.
pub(crate) fn airy(z: f64) -> Result<ScaledAiry, SiError> {
    if z <= -OSCILLATING {
        oscillating_airy(-z)
    } else {
        airy_integral(z)
    }
}

/// `Ai(-x)` for a large `x` by its asymptotic series, DLMF 9.7.9,
/// ```text
/// Ai(-x) = (cos(zeta - pi/4) P + sin(zeta - pi/4) Q) / (sqrt(pi) x^(1/4)),    zeta = 2/3 x^(3/2),
/// ```
/// with the even terms `u_k / zeta^k` in `P` and the odd ones in `Q`, each with alternating signs.
fn oscillating_airy(x: f64) -> Result<ScaledAiry, SiError> {
    let zeta = 2.0 / 3.0 * x * x.sqrt();
    let phase_error = gamma(4) * zeta;
    if phase_error.is_nan() || phase_error > MAX_PHASE_ERROR {
        return Err(SiError::coarse(
            "the golden-rule probability oscillates so fast this far above the crossing that \
             rounding hides its phase",
        ));
    }
    let mut parts = [vec![1.0], vec![]];
    let (mut term, mut k) = (1.0_f64, 1_usize);
    while term > 0.1 * f64::EPSILON {
        let order = k as f64;
        term *= (6.0 * order - 5.0) * (6.0 * order - 3.0) * (6.0 * order - 1.0)
            / (216.0 * order * (2.0 * order - 1.0) * zeta);
        parts[k % 2].push(if k % 4 < 2 { term } else { -term });
        k += 1;
    }
    let [even, odd] = parts.map(|terms| exact_sum_f64(&terms));
    let (sin, cos) = (zeta - 0.25 * PI).sin_cos();
    let amplitude = 1.0 / (PI.sqrt() * x.sqrt().sqrt());
    Ok(ScaledAiry {
        log_scale: 0.0,
        value: amplitude * (cos * even + sin * odd),
        error: amplitude * (phase_error + gamma(16)),
    })
}

fn airy_integral(z: f64) -> Result<ScaledAiry, SiError> {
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

/// `ln B(d)` with `B(d) = 2 pi d^(2 d + 1) exp(-2 d) / Gamma(1 + d)^2`, the factor of a hop below
/// the crossing. It is `2 pi d` for a small `d` and 1 for a large one.
pub(crate) fn ln_hop(d: f64) -> f64 {
    (2.0 * PI).ln() + (2.0 * d + 1.0) * d.ln() - 2.0 * d - 2.0 * libm::lgamma(1.0 + d)
}

/// Action of the orbit on the lower adiabatic surface of two lines, in the units of
/// [`LinearCrossing::passage`].
fn lowered_action(z: f64, g: f64) -> Result<f64, SiError> {
    let depth = -0.5 * z;
    if depth <= g {
        return Ok(0.0);
    }
    let end = (depth * depth - g * g).sqrt();
    let rule = gauss_legendre_rule(ORBIT_POINTS)?;
    let parts = rule.nodes.iter().zip(&rule.weights).map(|(node, weight)| {
        let u = 0.5 * (1.0 + node);
        let height = depth - (end * (1.0 - u * u)).hypot(g);
        4.0 * weight * end * u * (2.0 * height.max(0.0)).sqrt()
    });
    Ok(parts.sum())
}

/// `ln x` of [`LinearCrossing::passage`] from the equation itself.
fn ln_passage(z: f64, g: f64) -> f64 {
    let end = (UNCOUPLED + z.max(0.0) + 2.0 * g).sqrt();
    let steps = (2.0 * end * (UNCOUPLED + 2.0 * g) / STEP_PHASE).ceil();
    let step = 2.0 * end / steps;
    // The adiabatic state is `(1, r)` up to its norm, and the other one is `(r*, 1)`. The imaginary
    // part of `r` is the next order in the change of `s`, with opposite signs at the two ends.
    let detuning = z - end * end;
    let real = g / (0.5 * detuning.abs() + (0.25 * detuning * detuning - g * g).sqrt());
    let imaginary = 2.0 * end * real / (detuning + 2.0 * g * real).powi(2);
    let norm = 1.0 - real * real - imaginary * imaginary;
    // `a` and `b` with their real and imaginary parts.
    let mut a = [1.0, 0.0];
    let mut b = [real, imaginary];
    let mut log = 0.0;
    for i in 0..steps as usize {
        let u = (i as f64 + 0.5) * step - end;
        // The mean over the step.
        let half = 0.5 * (z - u * u - step * step / 12.0);
        let square = g * g - half * half;
        let root = square.abs().sqrt() * step;
        let (even, odd) = if square > 0.0 {
            (root.cosh(), root.sinh())
        } else {
            (root.cos(), root.sin())
        };
        let odd = if root > 1e-9 { odd / root } else { 1.0 } * step;
        let (turn, hop) = (half * odd, g * odd);
        [a, b] = [
            [
                even * a[0] + turn * a[1] + hop * b[1],
                even * a[1] - turn * a[0] - hop * b[0],
            ],
            [
                even * b[0] - turn * b[1] - hop * a[1],
                even * b[1] + turn * b[0] + hop * a[0],
            ],
        ];
        let size = a[0].hypot(a[1]);
        if size > 1e100 {
            log += size.ln();
            [a, b] = [a, b].map(|state| state.map(|part| part / size));
        }
    }
    let out = [
        b[0] - real * a[0] - imaginary * a[1],
        b[1] - real * a[1] + imaginary * a[0],
    ];
    2.0 * (log + out[0].hypot(out[1]).ln() - norm.ln())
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

/// The mass and the slopes at a crossing of two lines, as the probabilities contain them. The
/// slopes can have the same sign or opposite ones.
#[derive(Clone, Copy, Debug)]
pub struct LinearCrossing {
    mass: f64,
    /// `F = sqrt(|F_0 F_1|)`.
    mean: f64,
    /// `dF = |F_0 - F_1|`.
    difference: f64,
}

impl LinearCrossing {
    /// A crossing with the geometric mean and the difference of the slopes.
    pub fn new(mass: f64, mean: f64, difference: f64) -> Result<Self, SiError> {
        if ![mass, mean, difference]
            .iter()
            .all(|value| value.is_finite() && *value > 0.0)
        {
            return Err(SiError::value(
                "the mass, the mean and the difference of the slopes have to be positive",
            ));
        }
        Ok(Self {
            mass,
            mean,
            difference,
        })
    }

    /// `(F^4 / (2 m dF^2))^(1/3)`, the energy that the argument of the Airy function counts in.
    pub fn energy_unit(&self) -> f64 {
        let ratio = self.mean * self.mean / self.difference;
        (ratio * ratio / (2.0 * self.mass)).cbrt()
    }

    /// Logarithm of `4 pi^2 Delta^2 (2 m / (F dF))^(2/3)`.
    fn log_scale(&self, coupling: f64) -> f64 {
        2.0 * ln_certified(2.0 * PI * coupling.abs())
            + 2.0 / 3.0 * ln_certified(2.0 * self.mass / (self.mean * self.difference))
    }

    /// Probability of the golden rule at `energy` from the crossing, for both passages
    /// together. It is that of [`CrossedLines::log_exact_probability`], and zero where the
    /// Airy function is.
    pub fn weak_coupling_probability(&self, energy: f64, coupling: f64) -> Result<f64, SiError> {
        let airy = airy(-energy / self.energy_unit())?;
        let scale = exp_certified(self.log_scale(coupling) + 2.0 * airy.log_scale);
        Ok(scale * airy.value * airy.value)
    }

    /// `ln` of [`Self::weak_coupling_probability`].
    pub(crate) fn ln_weak_coupling_probability(
        &self,
        energy: f64,
        coupling: f64,
    ) -> Result<f64, SiError> {
        let airy = airy(-energy / self.energy_unit())?;
        Ok(self.log_scale(coupling) + 2.0 * (airy.log_scale + ln_certified(airy.value.abs())))
    }

    /// `ln x + W` and `W` at any coupling, where `T = x / (1 + x)` is the probability to pass at
    /// `energy` and `W` the action of the orbit below the top of the lower adiabatic surface, zero
    /// above it. `x` becomes [`Self::weak_coupling_probability`] at a weak coupling.
    ///
    /// In units of the momentum the two states of opposite slopes follow
    /// ```text
    /// i a' = s/2 a + g b,    i b' = -g a - s/2 b,    s = z - u^2,
    /// ```
    /// with `z` the energy in [`Self::energy_unit`], and `|a|^2 - |b|^2` is conserved. The top is at
    /// `z = -2 g`. `x` is `|b|^2` at the end for the adiabatic state with `b = 0` at the start.
    pub(crate) fn passage(&self, energy: f64, coupling: f64) -> Result<[f64; 2], SiError> {
        let z = energy / self.energy_unit();
        let g = exp_certified(0.5 * self.log_scale(coupling)) / (2.0 * PI);
        let action = lowered_action(z, g)?;
        let share = ((action - LONG_ORBIT[0]) / (LONG_ORBIT[1] - LONG_ORBIT[0])).clamp(0.0, 1.0);
        let mut sum = 0.0;
        if share < 1.0 {
            sum += (1.0 - share) * (ln_passage(z, g) + action);
        }
        if share > 0.0 {
            // What the golden rule of the orbit misses, times the factor of a strong hop.
            let depth = -z;
            let d = 0.5 * g * g / depth.sqrt();
            let orbit = 4.0 / 3.0 * depth * depth.sqrt();
            let airy = airy(depth)?;
            let rest = 2.0 * (airy.log_scale + ln_certified(airy.value))
                + orbit
                + ln_certified(4.0 * PI * depth.sqrt());
            sum += share * (ln_hop(d) + rest);
        }
        Ok([sum, action])
    }

    /// Probability of Landau and Zener for the two passages of the crossing,
    /// ```text
    /// 1 - exp(-4 pi Delta^2 / (dF v)),    v = sqrt(2 E / m),
    /// ```
    /// at any coupling. It is zero at and below the crossing.
    pub fn landau_zener_probability(&self, energy: f64, coupling: f64) -> f64 {
        if energy <= 0.0 {
            return 0.0;
        }
        let velocity = (2.0 * energy / self.mass).sqrt();
        -expm1_certified(-4.0 * PI * coupling * coupling / (self.difference * velocity))
    }

    /// Mean of [`Self::landau_zener_probability`] over `width` around `energy`. At a weak
    /// coupling the probability is an inverse root of the energy close to the crossing, and the
    /// value in the middle of an interval there is not its mean.
    pub fn mean_landau_zener_probability(
        &self,
        energy: f64,
        width: f64,
        coupling: f64,
    ) -> Result<f64, SiError> {
        if energy > FAR * width {
            return Ok(self.landau_zener_probability(energy, coupling));
        }
        let [low, high] = [-0.5, 0.5].map(|side| (energy + side * width).max(0.0).sqrt());
        let half = 0.5 * (high - low);
        if half == 0.0 {
            return Ok(0.0);
        }
        // The root of the energy is the variable.
        let rule = gauss_legendre_rule(ROOT_POINTS)?;
        let terms: Vec<f64> = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(node, weight)| {
                let root = low + half * (1.0 + node);
                2.0 * half * weight * root * self.landau_zener_probability(root * root, coupling)
            })
            .collect();
        Ok(exact_sum_f64(&terms) / width)
    }

    /// Logarithm of `k Z = int N(E) exp(-beta E) dE / 2 pi` with the probability of the golden
    /// rule. The action of two lines is exact, so this is the thermal instanton.
    pub fn log_thermal_flux(&self, beta: f64, coupling: f64) -> f64 {
        let unit = self.energy_unit();
        let reduced = beta * unit;
        exact_sum_f64(&[
            self.log_scale(coupling),
            ln_certified(unit / (4.0 * PI)),
            -0.5 * ln_certified(PI * reduced),
            reduced.powi(3) / 12.0,
        ])
    }

    /// Mean energy from the crossing of the flux at `beta`, which is that of the thermal
    /// instanton. It falls without end with the temperature.
    pub fn thermal_energy(&self, beta: f64) -> f64 {
        let unit = self.energy_unit();
        0.5 / beta - 0.25 * unit * (unit * beta).powi(2)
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

    fn crossing(&self) -> LinearCrossing {
        let [reactant, product] = self.slopes;
        LinearCrossing {
            mass: self.mass,
            mean: (reactant * product).abs().sqrt(),
            difference: (reactant - product).abs(),
        }
    }

    /// [`LinearCrossing::energy_unit`].
    fn energy_unit(&self) -> f64 {
        self.crossing().energy_unit()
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
        let LinearCrossing {
            mass,
            mean,
            difference,
        } = self.crossing();
        let scale = 2.0 * mass / (mean * difference);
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

    /// `mpmath.airyai` in 40 digits, on both sides of the start of the asymptotic series. The last
    /// one is next to a zero.
    const OSCILLATING_AIRY: [(f64, f64); 10] = [
        (-10.0, 0.040_241_238_486_443_19),
        (-15.9, -0.226_693_950_298_588_13),
        (-16.0, -0.143_057_931_669_099_7),
        (-16.1, -0.036_852_200_363_437_863),
        (-30.0, -0.087_968_188_456_842_16),
        (-100.0, 0.176_753_393_239_552_9),
        (-1032.5, 0.095_104_142_378_151),
        (-2e4, -0.018_490_642_668_563_353),
        (-1e6, -0.002_191_261_141_343_057_4),
        (-1_028.527_182_637_553_3, 3.501_468_959_784_996e-13),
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
        for (z, expected) in OSCILLATING_AIRY {
            let got = airy(z).unwrap();
            let [value, error] = [got.value, got.error].map(|own| got.log_scale.exp() * own);
            assert!(
                (value - expected).abs() < error,
                "Ai({z}) = {value}, not {expected}"
            );
            assert!(error < 1e-6 * z.abs().powf(-0.25), "{z}: {error:e}");
        }
        assert!(airy(-1e12).is_err());
        let far = airy(400.0).unwrap();
        let log = far.log_scale + far.value.ln();
        // The first two terms of the asymptotic series.
        let zeta = 2.0 / 3.0 * 8000.0;
        let expected =
            -zeta - 0.5 * PI.ln() - 0.25 * 400.0_f64.ln() - 2.0_f64.ln() - 5.0 / 72.0 / zeta;
        assert!((log - expected).abs() < 1e-7, "{log} {expected}");
    }

    /// `z`, `g` and `ln x` by an adaptive solver of order 8 from another library, at 1e-12.
    const PASSAGES: [[f64; 3]; 7] = [
        [-3.0, 1.0, -3.928_24],
        [-1.5, 0.3, -3.749_71],
        [0.0, 0.3, -0.506_946],
        [0.0, 1.0, 4.699_233],
        [0.0, 2.0, 13.906_66],
        [1.0, 0.3, 0.381_047],
        [1.5, 1.0, 6.295_041],
    ];

    #[test]
    fn a_passage_of_two_coupled_lines_has_its_known_values() {
        for [z, g, expected] in PASSAGES {
            let got = ln_passage(z, g);
            assert!((got - expected).abs() < 1e-4, "{z} {g}: {got} {expected}");
        }
    }

    /// The golden rule at every energy, and the orbit with the factor of its hop far below the top.
    /// The step between the two ways to a passage is less than a hundredth.
    #[test]
    fn a_passage_has_both_of_its_limits() {
        let lines = LinearCrossing::new(1.0, 1.0, 2.0).unwrap();
        let unit = lines.energy_unit();
        for z in [-6.0, -4.0, -3.4, -2.0, 0.0, 1.0] {
            let depth = f64::max(-z, 0.0);
            let [passage, action] = lines.passage(z * unit, 1e-3).unwrap();
            let golden = lines.ln_weak_coupling_probability(z * unit, 1e-3).unwrap();
            assert!(
                (action - 4.0 / 3.0 * depth.powf(1.5)).abs() < 2e-3,
                "{action}"
            );
            assert!((passage - action - golden).abs() < 1e-3, "{z}: {passage}");
        }
        for g in [0.3_f64, 1.0, 2.0] {
            // Just below, inside and just above the change from one to the other.
            let at = |action: f64| {
                let (mut low, mut high) = (-20.0, -2.0 * g);
                for _ in 0..60 {
                    let middle = 0.5 * (low + high);
                    if lowered_action(middle, g).unwrap() > action {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                low
            };
            let z = at(LONG_ORBIT[1]);
            let solution = ln_passage(z, g) + LONG_ORBIT[1];
            let coupling = g / (0.5 * lines.log_scale(1.0)).exp() * 2.0 * PI;
            let orbit = lines.passage(z * unit, coupling).unwrap()[0];
            assert!((solution - orbit).abs() < 0.03, "{g}: {solution} {orbit}");
        }
    }

    /// There is no step where the series takes over from the integral.
    #[test]
    fn both_forms_of_the_airy_function_agree() {
        for j in 0..=80 {
            let x = OSCILLATING - 4.0 + 0.1 * f64::from(j);
            let integral = airy_integral(-x).unwrap();
            let integral = integral.log_scale.exp() * integral.value;
            let series = oscillating_airy(x).unwrap().value;
            assert!(
                (series - integral).abs() < 1e-13,
                "{x}: {series} {integral}"
            );
        }
    }

    fn lines() -> CrossedLines {
        CrossedLines::new(1836.0, [0.03, -0.05]).unwrap()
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
        let expected = lines.crossing().log_thermal_flux(beta, coupling);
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
                let expected = lines.crossing().log_thermal_flux(beta, 1e-4);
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

    /// The flux of the thermal instanton has its mean energy as the slope by `beta`.
    #[test]
    fn the_flux_has_its_mean_energy_as_its_slope() {
        let crossing = lines().crossing();
        let beta = 2.0 / crossing.energy_unit();
        let step = 1e-4 * beta;
        let [low, high] = [-step, step].map(|step| crossing.log_thermal_flux(beta + step, 1e-4));
        let energy = crossing.thermal_energy(beta);
        let slope = (low - high) / (2.0 * step);
        assert!((slope / energy - 1.0).abs() < 1e-6, "{slope} {energy}");
    }

    /// High above the crossing the golden rule oscillates around the weak limit of Landau and
    /// Zener, for slopes of either sign.
    #[test]
    fn the_mean_of_the_golden_rule_is_the_weak_limit_of_landau_and_zener() {
        for difference in [0.08, 0.02] {
            let mean = 0.0015_f64.sqrt();
            let crossing = LinearCrossing::new(1836.0, mean, difference).unwrap();
            let unit = crossing.energy_unit();
            let energies = (0..20_000).map(|j| (40.0 + 0.002 * j as f64) * unit);
            let (mut golden, mut classical) = (0.0, 0.0);
            for energy in energies {
                golden += crossing.weak_coupling_probability(energy, 1e-6).unwrap();
                classical += crossing.landau_zener_probability(energy, 1e-6);
            }
            let ratio = golden / classical;
            assert!((ratio - 1.0).abs() < 2e-3, "{difference}: {ratio}");
        }
        let crossing = lines().crossing();
        let [wide, fine] = [1usize, 1000].map(|parts| {
            let width = 1e-3 / parts as f64;
            let means = (0..parts).map(|j| {
                let middle = (j as f64 + 0.5) * width;
                crossing
                    .mean_landau_zener_probability(middle, width, 1e-4)
                    .unwrap()
            });
            means.sum::<f64>() / parts as f64
        });
        assert!((wide / fine - 1.0).abs() < 1e-3, "{wide} {fine}");
        assert_eq!(crossing.landau_zener_probability(0.0, 1e-4), 0.0);
        let log = lines().log_exact_probability(-0.002, 1e-4).unwrap().log;
        let linear = crossing.weak_coupling_probability(-0.002, 1e-4).unwrap();
        assert!((linear.ln() - log).abs() < 1e-11);
        assert!(LinearCrossing::new(1.0, 0.0, 1.0).is_err());
    }
}
