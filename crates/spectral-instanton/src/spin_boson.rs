//! Spin-boson model of electron transfer at weak coupling.
//!
//! Two electronic states share a bath of `f` harmonic modes with the frequencies
//! `w_j`. In mass-weighted coordinates their energies are
//! ```text
//! V_0(q) = sum_j w_j^2 (q_j + xi_j)^2 / 2
//! V_1(q) = sum_j w_j^2 (q_j - xi_j)^2 / 2 - epsilon.
//! ```
//! `S_j = 2 w_j xi_j^2` is the Huang--Rhys factor of a mode at `hbar = 1`,
//! `lambda = sum_j w_j S_j` the reorganization energy and `epsilon` the driving
//! force. The model is integrable, so the golden-rule rate of the instanton has an
//! exact value to be compared with, and Marcus theory gives the classical one.
//!
//! Everything is in atomic units.

use std::f64::consts::PI;

use rgsafemath_core::{exact_sum_f64, exp_certified, expm1_certified, gamma, ln_certified};

use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::nonadiabatic_lobatto::LobattoGoldenSeed;
use crate::pes::{Pes, PesDeriv};
use crate::quad::{gauss_legendre_rule, QuadratureRule};

/// Nodes of a panel of the time integral.
const PANEL_NODES: usize = 16;
/// Modulus of the integrand, relative to its value at the start, below which the
/// time integral ends.
const DECAYED: f64 = 1e-12;
/// Relative change of the time integral between two panel widths that is accepted.
const CONVERGED: f64 = 1e-10;
const MAX_HALVINGS: usize = 8;

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

/// The two harmonic states and their bath.
#[derive(Clone, Debug)]
pub struct SpinBoson {
    omega: Vec<f64>,
    huang_rhys: Vec<f64>,
    driving_force: f64,
}

/// Golden-rule rate from the integral over real time.
#[derive(Clone, Copy, Debug)]
pub struct ExactGoldenRate {
    pub log_rate: f64,
    /// Estimated error of `log_rate`: the change with the width of the panels, the
    /// modulus at which the integral ends and the rounding of the exponent.
    pub error: f64,
}

/// One harmonic state: the well at `-side * xi`.
#[derive(Clone, Debug)]
pub struct HarmonicWell {
    stiffness: Vec<f64>,
    centre: Vec<f64>,
    minimum: f64,
}

impl Pes for HarmonicWell {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = Vec::with_capacity(n_geom * n_dof);
        for x in xs.chunks_exact(n_dof) {
            let mut value = self.minimum;
            for ((x, centre), stiffness) in x.iter().zip(&self.centre).zip(&self.stiffness) {
                let force = stiffness * (x - centre);
                value += 0.5 * force * (x - centre);
                gradient.push(force);
            }
            energy.push(value);
        }
        let hessian = (deriv >= 2).then(|| {
            let mut block = vec![0.0; n_dof * n_dof];
            for (j, stiffness) in self.stiffness.iter().enumerate() {
                block[j * (n_dof + 1)] = *stiffness;
            }
            block.repeat(n_geom)
        });
        PesDeriv {
            energy,
            gradient: (deriv >= 1).then_some(gradient),
            hessian,
        }
    }
}

/// `exp(f(s - i t))` of the bath at one product time `s`, up to `exp(f(s))`.
///
/// ```text
/// f(z) = epsilon z - sum_j S_j (1 - e^{-w_j z}) (1 - e^{-w_j (beta - z)}) / (1 - e^{-beta w_j})
/// ```
/// is the logarithm of the thermal trace of both propagators. Each mode enters with
/// `up = S e^{-w s} / (1 - e^{-beta w})` and `down = S e^{-w (beta - s)} / (1 - e^{-beta w})`.
struct Correlation<'a> {
    omega: &'a [f64],
    driving_force: f64,
    /// `up + down` of every mode.
    sum: Vec<f64>,
    /// `up - down` of every mode.
    difference: Vec<f64>,
}

impl Correlation<'_> {
    /// Real part of the integrand and its modulus at the time `t`.
    fn at(&self, t: f64) -> (f64, f64) {
        let (mut decay, mut phase) = (0.0, -self.driving_force * t);
        for ((omega, sum), difference) in self.omega.iter().zip(&self.sum).zip(&self.difference) {
            decay += 2.0 * sum * (0.5 * omega * t).sin().powi(2);
            phase += difference * (omega * t).sin();
        }
        let modulus = exp_certified(-decay);
        (modulus * phase.cos(), modulus)
    }

    /// Curvature `f''(s)`.
    fn curvature(&self) -> f64 {
        let terms = self.omega.iter().zip(&self.sum);
        terms.map(|(omega, sum)| omega * omega * sum).sum()
    }

    /// Integral from zero until the modulus stays below [`DECAYED`] over a panel, or
    /// `None` when it has not at the time `last`.
    fn integral(&self, rule: &QuadratureRule, width: f64, last: f64) -> Option<f64> {
        let mut panels = Vec::new();
        let mut start = 0.0;
        while start < last {
            let (mut panel, mut largest) = (0.0, 0.0_f64);
            for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                let (value, modulus) = self.at(start + 0.5 * width * (1.0 + node));
                panel += 0.5 * width * weight * value;
                largest = largest.max(modulus);
            }
            panels.push(panel);
            if largest < DECAYED {
                return Some(exact_sum_f64(&panels));
            }
            start += width;
        }
        None
    }
}

impl SpinBoson {
    /// Bath with the Debye spectral density
    /// `J(w) = (lambda / 2) w w_c / (w^2 + w_c^2)` in the discretization
    /// `w_j = w_c tan((j - 1/2) pi / (2 f))` with equal shares of `lambda`.
    ///
    /// This is the model of Richardson, J. Chem. Phys. 143, 134116 (2015),
    /// doi:10.1063/1.4932362, Eqs. (40) and (41).
    pub fn debye(
        modes: usize,
        reorganization_energy: f64,
        cutoff: f64,
        driving_force: f64,
    ) -> Result<Self, SiError> {
        if modes == 0 {
            return Err(SiError::value("the bath needs at least one mode"));
        }
        if !positive(reorganization_energy) || !positive(cutoff) {
            return Err(SiError::value(
                "the reorganization energy and the cutoff frequency have to be positive",
            ));
        }
        if !driving_force.is_finite() {
            return Err(SiError::value("the driving force is not finite"));
        }
        let f = modes as f64;
        let omega: Vec<f64> = (0..modes)
            .map(|j| cutoff * ((j as f64 + 0.5) * PI / (2.0 * f)).tan())
            .collect();
        let share = reorganization_energy / f;
        Ok(Self {
            huang_rhys: omega.iter().map(|omega| share / omega).collect(),
            omega,
            driving_force,
        })
    }

    pub fn modes(&self) -> usize {
        self.omega.len()
    }

    pub fn reorganization_energy(&self) -> f64 {
        let terms = self.omega.iter().zip(&self.huang_rhys);
        terms.map(|(omega, factor)| omega * factor).sum()
    }

    /// Fraction of `beta` that the classical crossing point gives to the product.
    fn classical_split(&self) -> f64 {
        0.5 - 0.5 * self.driving_force / self.reorganization_energy()
    }

    /// Logarithm of the classical (Marcus) rate
    /// `delta^2 sqrt(pi beta / lambda) exp(-beta (lambda - epsilon)^2 / (4 lambda))`.
    pub fn log_marcus_rate(&self, beta: f64, coupling: f64) -> f64 {
        let lambda = self.reorganization_energy();
        let gap = lambda - self.driving_force;
        2.0 * ln_certified(coupling.abs()) + 0.5 * ln_certified(PI * beta / lambda)
            - beta * gap * gap / (4.0 * lambda)
    }

    fn half_shift(&self) -> Vec<f64> {
        let terms = self.omega.iter().zip(&self.huang_rhys);
        terms
            .map(|(omega, factor)| (0.5 * factor / omega).sqrt())
            .collect()
    }

    /// Both surfaces with a constant coupling.
    pub fn pair(
        &self,
        beta: f64,
        coupling: f64,
    ) -> Result<DiabaticPair<HarmonicWell, HarmonicWell>, SiError> {
        let well = |side: f64, minimum: f64| HarmonicWell {
            stiffness: self.omega.iter().map(|omega| omega * omega).collect(),
            centre: self.half_shift().iter().map(|shift| side * shift).collect(),
            minimum,
        };
        let masses = vec![1.0; self.modes()];
        DiabaticPair::new(
            well(-1.0, 0.0),
            well(1.0, -self.driving_force),
            coupling,
            1.0,
            masses,
            beta,
        )
    }

    /// Start of the path at the classical crossing point of lowest energy.
    pub fn crossing_seed(&self, beta: f64) -> LobattoGoldenSeed {
        let shift = self.half_shift();
        let split = self.classical_split();
        LobattoGoldenSeed {
            hop: shift
                .iter()
                .map(|shift| (2.0 * split - 1.0) * shift)
                .collect(),
            tau: beta * (1.0 - split),
            reactant: shift.iter().map(|shift| -shift).collect(),
            reactant_energy_override: Some(0.0),
            turning_reactant: None,
            turning_product: None,
        }
    }

    fn correlation(&self, beta: f64, s: f64) -> Correlation<'_> {
        let factor = |time: f64| -> Vec<f64> {
            let modes = self.omega.iter().zip(&self.huang_rhys);
            modes
                .map(|(omega, factor)| {
                    factor * exp_certified(-omega * time) / -expm1_certified(-beta * omega)
                })
                .collect()
        };
        let (up, down) = (factor(s), factor(beta - s));
        let pairs = || up.iter().zip(&down);
        Correlation {
            omega: &self.omega,
            driving_force: self.driving_force,
            sum: pairs().map(|(up, down)| up + down).collect(),
            difference: pairs().map(|(up, down)| up - down).collect(),
        }
    }

    /// The product time where `f` of [`Correlation`] has its minimum. The integrand has
    /// no phase to first order there, so its integral loses no digits.
    fn stationary_time(&self, beta: f64) -> Result<f64, SiError> {
        // It rises from minus to plus infinity, since `f` is convex.
        let slope = |s: f64| -> f64 {
            let modes = self.correlation(beta, s);
            let terms = self.omega.iter().zip(&modes.difference);
            self.driving_force - terms.map(|(omega, part)| omega * part).sum::<f64>()
        };
        let (mut low, mut high, mut step) = (0.0, beta, beta);
        while slope(low) > 0.0 {
            low -= step;
            step *= 2.0;
        }
        step = beta;
        while slope(high) < 0.0 {
            high += step;
            step *= 2.0;
        }
        loop {
            let middle = 0.5 * (low + high);
            if !middle.is_finite() {
                return Err(SiError::runtime("the bath has no stationary product time"));
            }
            if middle <= low || middle >= high {
                return Ok(middle);
            }
            if slope(middle) < 0.0 {
                low = middle;
            } else {
                high = middle;
            }
        }
    }

    /// Exact golden-rule rate of the bath, `delta^2` times the integral of
    /// `exp(f(s - i t))` over all real times `t`.
    ///
    /// A finite bath returns to its start after a long time. The integral ends at the
    /// first decay, as for the continuous bath that the modes stand for. A bath whose
    /// integrand does not decay within half a period of its slowest mode has no rate
    /// and is refused.
    pub fn exact_rate(&self, beta: f64, coupling: f64) -> Result<ExactGoldenRate, SiError> {
        if !positive(beta) || !positive(coupling.abs()) {
            return Err(SiError::value(
                "beta has to be positive, and the coupling finite and not zero",
            ));
        }
        let s = self.stationary_time(beta)?;
        let mut terms = vec![s * self.driving_force];
        for (omega, factor) in self.omega.iter().zip(&self.huang_rhys) {
            let both = expm1_certified(-omega * s) * expm1_certified(-omega * (beta - s));
            terms.push(factor * both / expm1_certified(-beta * omega));
        }
        let exponent = exact_sum_f64(&terms);
        // The sum is exact and every term has at most eight rounded operations.
        let rounding = gamma(8) * terms.iter().map(|term| term.abs()).sum::<f64>();

        let correlation = self.correlation(beta, s);
        let mut width = 2.0 / correlation.curvature().sqrt();
        let slowest = self.omega.iter().fold(f64::INFINITY, |a, b| a.min(*b));
        let last = PI / slowest;
        let rule = gauss_legendre_rule(PANEL_NODES)?;
        let no_decay = || {
            SiError::runtime(
                "the bath does not decay within half a period of its slowest mode, so it has no exact rate",
            )
        };
        let mut integral = correlation
            .integral(&rule, width, last)
            .ok_or_else(no_decay)?;
        for _ in 0..MAX_HALVINGS {
            width *= 0.5;
            let finer = correlation
                .integral(&rule, width, last)
                .ok_or_else(no_decay)?;
            let change = ((finer - integral) / finer).abs();
            integral = finer;
            if !positive(integral) {
                break;
            }
            if change <= CONVERGED {
                return Ok(ExactGoldenRate {
                    log_rate: 2.0 * ln_certified(coupling.abs())
                        + exponent
                        + ln_certified(2.0 * integral),
                    error: change + DECAYED * width / integral + rounding,
                });
            }
        }
        Err(SiError::coarse(
            "the time integral of the exact rate did not converge",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Modes, driving force over `lambda`, `beta w_c`, `beta lambda` and `ln(k / k_cl)`,
    /// from the independent integral of `tests/fixtures/spin_boson_oracle.py` in 30 digits.
    /// The first row is the bath of the paper at 300 K, where the ratio is 36.63.
    const ORACLE: [(usize, f64, f64, f64, f64); 7] = [
        (
            12,
            0.25,
            2.397_961_462_506_557,
            67.095_937_799_830_87,
            3.600_754_919_242_821,
        ),
        (
            12,
            0.0,
            2.397_961_462_506_557,
            67.095_937_799_830_87,
            4.218_257_351_415_977,
        ),
        (
            12,
            1.0,
            2.397_961_462_506_557,
            67.095_937_799_830_87,
            -0.563_973_881_236_589_8,
        ),
        (
            12,
            1.25,
            2.397_961_462_506_557,
            67.095_937_799_830_87,
            -0.211_705_610_974_278_2,
        ),
        (
            24,
            0.25,
            2.397_961_462_506_557,
            67.095_937_799_830_87,
            3.610_369_821_942_876,
        ),
        (
            12,
            0.25,
            7.193_884_387_519_671,
            201.287_813_399_492_6,
            18.949_924_454_749_38,
        ),
        (12, 0.25, 0.01, 20.0, 0.000_256_560_890_958_387_7),
    ];

    #[test]
    fn the_exact_rate_matches_the_oracle() {
        for (modes, bias, cold, lambda, expected) in ORACLE {
            let model = SpinBoson::debye(modes, lambda, cold, bias * lambda).unwrap();
            let exact = model.exact_rate(1.0, 0.3).unwrap();
            let ratio = exact.log_rate - model.log_marcus_rate(1.0, 0.3);
            // The driving force and the frequencies of the table are rounded.
            let tolerance = exact.error + 1e-15 * 200.0;
            assert!(
                (ratio - expected).abs() <= tolerance,
                "{modes} modes, bias {bias}: {ratio} against {expected}, {tolerance:e}"
            );
            assert!(exact.error < 1e-9, "{:e}", exact.error);
        }
    }

    #[test]
    fn a_bath_that_does_not_decay_has_no_exact_rate() {
        let model = SpinBoson::debye(1, 0.1, 1.0, 0.0).unwrap();
        assert!(model.exact_rate(1.0, 0.3).is_err());
    }

    #[test]
    fn the_frequencies_carry_the_reorganization_energy() {
        let model = SpinBoson::debye(12, 40.0, 0.5, 10.0).unwrap();
        assert!((model.reorganization_energy() - 40.0).abs() < 1e-13);
        assert!(SpinBoson::debye(0, 40.0, 0.5, 10.0).is_err());
        assert!(SpinBoson::debye(12, -40.0, 0.5, 10.0).is_err());
        assert!(SpinBoson::debye(12, 40.0, f64::NAN, 10.0).is_err());
    }
}
