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

use rgsafemath_core::{
    blue_norm2, exact_dot_f64, exact_sum_f64, exp_certified, expm1_certified, gamma, ln_certified,
};

use crate::error::SiError;
use crate::golden::DiabaticPair;
use crate::linalg;
use crate::lower_adiabatic::Local;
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
/// Periods of the slowest mode over which [`SpinBoson::correlation_return`] looks for the
/// correlation function. A bath of two or three modes comes back to its start within them.
const PERIODS: usize = 12;
/// Largest number of panels in half a period of the slowest mode.
const MOST_PANELS: f64 = 1e6;
/// Sum over the modes above which the modulus of the integrand counts as zero.
const DECAYED_EXPONENT: f64 = 40.0;
/// [`SpinBoson::correlation_return`] of a bath without a rate. The time integral grows by
/// nearly the same amount again and again and has no limit.
pub const NO_RATE_RETURN: f64 = 0.9;
/// [`SpinBoson::correlation_return`] above which the rate is approximate, because it
/// depends on where the time integral ends. This is the error of a good instanton.
pub const APPROXIMATE_RETURN: f64 = 0.01;

/// Grid of the density of [`SpinBoson::brownian_oscillator`] and its half-width in the
/// logarithm of the frequency.
const DENSITY_POINTS: usize = 20_001;
const DENSITY_RANGE: f64 = 13.0;
/// The poles of the rule go beyond the rates of the oscillator by this factor.
const POLES_BEYOND: f64 = 3.0;
/// Smallest friction over the frequency. The peak of a weaker one is as narrow as the grid.
const LEAST_DAMPING: f64 = 0.02;
/// The rule converges to all digits with fewer modes.
const MOST_OSCILLATOR_MODES: usize = 60;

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

impl HarmonicWell {
    pub(crate) fn local(&self, x: &[f64]) -> Local {
        let d = x.len();
        let shifts: Vec<f64> = x.iter().zip(&self.centre).map(|(x, c)| x - c).collect();
        let gradient: Vec<f64> = self
            .stiffness
            .iter()
            .zip(&shifts)
            .map(|(k, shift)| k * shift)
            .collect();
        let mut hessian = vec![0.0; d * d];
        for (k, stiffness) in self.stiffness.iter().enumerate() {
            hessian[k * (d + 1)] = *stiffness;
        }
        Local {
            energy: self.minimum + 0.5 * exact_dot_f64(&gradient, &shifts),
            gradient,
            hessian,
        }
    }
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
            decay += 2.0 * sum * rgsafemath_core::sin_certified(0.5 * omega * t).powi(2);
            phase += difference * rgsafemath_core::sin_certified(omega * t);
        }
        let modulus = exp_certified(-decay);
        (modulus * rgsafemath_core::cos_certified(phase), modulus)
    }

    /// Integral of the modulus from `start` over `length`, in `panels` equal panels.
    fn weight(&self, rule: &QuadratureRule, start: f64, length: f64, panels: usize) -> f64 {
        let width = length / panels as f64;
        let modulus = |t: f64| {
            let mut decay = 0.0;
            for (omega, sum) in self.omega.iter().zip(&self.sum) {
                decay += 2.0 * sum * rgsafemath_core::sin_certified(0.5 * omega * t).powi(2);
                if decay > DECAYED_EXPONENT {
                    return 0.0;
                }
            }
            exp_certified(-decay)
        };
        let parts: Vec<f64> = (0..panels)
            .flat_map(|panel| {
                let nodes = rule.nodes.iter().zip(&rule.weights);
                nodes.map(move |(node, weight)| (panel as f64 + 0.5 * (1.0 + node), weight))
            })
            .map(|(place, weight)| 0.5 * width * weight * modulus(start + width * place))
            .collect();
        exact_sum_f64(&parts)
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

/// Logarithm of the partition function of harmonic vibrations, with energies from the lowest
/// level.
pub(crate) fn log_vibrational_partition(omega: &[f64], beta: f64) -> f64 {
    let terms: Vec<f64> = omega
        .iter()
        .map(|omega| -ln_certified(-expm1_certified(-beta * omega)))
        .collect();
    exact_sum_f64(&terms)
}

/// Squares of the frequencies in units of that of the oscillator, and their shares of the
/// reorganization energy, for the density of [`SpinBoson::brownian_oscillator`].
///
/// This is a Gauss rule for the rational functions with poles at `w^2 = -v_j^2`. A bath enters
/// the action of a path through `1 / (w^2 + v^2)` at the frequencies `v` of the path, so the
/// poles go from below the slowest rate of the oscillator, `W^2 / g`, to above the friction.
/// The nodes are the eigenvalues of `w^2` in the space that one division for each pole spans.
fn oscillator_rule(modes: usize, damping: f64) -> Result<(Vec<f64>, Vec<f64>), SiError> {
    let square: Vec<f64> = (0..DENSITY_POINTS)
        .map(|k| {
            let place = 2.0 * k as f64 / (DENSITY_POINTS - 1) as f64 - 1.0;
            rgsafemath_core::exp_certified(2.0 * DENSITY_RANGE * place)
        })
        .collect();
    // The share of `lambda` in a step of the logarithm of the frequency.
    let share =
        |square: &f64| square.sqrt() / ((square - 1.0).powi(2) + damping * damping * square);
    let mut basis = vec![square.iter().map(|w| share(w).sqrt()).collect::<Vec<f64>>()];
    let scale = |v: &mut Vec<f64>| {
        let size = blue_norm2(v);
        v.iter_mut().for_each(|value| *value /= size);
    };
    scale(&mut basis[0]);
    let slowest = (1.0 / damping).min(1.0) / POLES_BEYOND;
    let fastest = damping.max(1.0) * POLES_BEYOND;
    for pole in 1..modes {
        // Neighbours in this order are far apart, which keeps the vectors independent.
        let place = van_der_corput(pole);
        let pole = slowest * rgsafemath_core::pow_certified(fastest / slowest, place);
        let last = &basis[basis.len() - 1];
        let mut next: Vec<f64> = last
            .iter()
            .zip(&square)
            .map(|(v, w)| v / (w + pole * pole))
            .collect();
        scale(&mut next);
        for _ in 0..3 {
            for vector in &basis {
                let part = exact_dot_f64(&next, vector);
                next.iter_mut()
                    .zip(vector)
                    .for_each(|(value, other)| *value -= part * other);
            }
            scale(&mut next);
        }
        basis.push(next);
    }
    let mut matrix = vec![0.0; modes * modes];
    for (i, row) in basis.iter().enumerate() {
        let image: Vec<f64> = row.iter().zip(&square).map(|(v, w)| v * w).collect();
        for (j, column) in basis.iter().enumerate().take(i + 1) {
            let entry = exact_dot_f64(&image, column);
            matrix[i * modes + j] = entry;
            matrix[j * modes + i] = entry;
        }
    }
    let (nodes, vectors) = linalg::eigh(&matrix, modes)?;
    if !nodes.iter().all(|node| *node > 0.0 && node.is_finite()) {
        return Err(SiError::runtime(
            "the modes of the bath are too many to be told apart",
        ));
    }
    let shares = vectors[..modes].iter().map(|v| v * v).collect();
    Ok((nodes, shares))
}

/// Points that fill `(0, 1)` evenly from the first on.
fn van_der_corput(mut index: usize) -> f64 {
    let (mut value, mut digit) = (0.0, 0.5);
    while index > 0 {
        value += digit * (index % 2) as f64;
        digit *= 0.5;
        index /= 2;
    }
    value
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
            .map(|j| cutoff * rgsafemath_core::tan_certified((j as f64 + 0.5) * PI / (2.0 * f)))
            .collect();
        let share = reorganization_energy / f;
        Ok(Self {
            huang_rhys: omega.iter().map(|omega| share / omega).collect(),
            omega,
            driving_force,
        })
    }

    /// Bath with the spectral density of a damped oscillator with the frequency `W` and the
    /// friction `g`, `J(w) = (lambda / 2) g W^2 w / ((w^2 - W^2)^2 + g^2 w^2)`.
    ///
    /// The modes are the nodes of a rational Gauss rule, so that few of them stand for the
    /// continuous bath: with 14 the golden-rule rate has five digits and the imaginary
    /// frequency of the adiabatic barrier four, for a friction from `W` to `32 W`.
    ///
    /// This is the model of Lawrence, Fletcher, Lindoy and Manolopoulos, J. Chem. Phys. 151,
    /// 114119 (2019), doi:10.1063/1.5116800.
    pub fn brownian_oscillator(
        modes: usize,
        reorganization_energy: f64,
        frequency: f64,
        friction: f64,
        driving_force: f64,
    ) -> Result<Self, SiError> {
        if modes == 0 || modes > MOST_OSCILLATOR_MODES {
            return Err(SiError::value(format!(
                "a bath of this density needs 1 to {MOST_OSCILLATOR_MODES} modes"
            )));
        }
        if !positive(reorganization_energy) || !positive(frequency) || !positive(friction) {
            return Err(SiError::value(
                "the reorganization energy, the frequency of the oscillator and its friction have to be positive",
            ));
        }
        if !driving_force.is_finite() {
            return Err(SiError::value("the driving force is not finite"));
        }
        let damping = friction / frequency;
        if !(LEAST_DAMPING..=1.0 / LEAST_DAMPING).contains(&damping) {
            return Err(SiError::value(format!(
                "the friction has to be {LEAST_DAMPING} to {} times the frequency of the oscillator",
                1.0 / LEAST_DAMPING
            )));
        }
        let (nodes, shares) = oscillator_rule(modes, damping)?;
        let omega: Vec<f64> = nodes
            .iter()
            .map(|square| frequency * square.sqrt())
            .collect();
        let huang_rhys = omega
            .iter()
            .zip(&shares)
            .map(|(omega, share)| reorganization_energy * share / omega)
            .collect();
        Ok(Self {
            omega,
            huang_rhys,
            driving_force,
        })
    }

    pub fn modes(&self) -> usize {
        self.omega.len()
    }

    /// Angular frequencies of the modes.
    pub(crate) fn frequencies(&self) -> &[f64] {
        &self.omega
    }

    pub fn reorganization_energy(&self) -> f64 {
        let terms = self.omega.iter().zip(&self.huang_rhys);
        terms.map(|(omega, factor)| omega * factor).sum()
    }

    /// Lowest level of the product above that of the reactant. Both have the same vibrations.
    pub(crate) fn product_level(&self) -> f64 {
        -self.driving_force
    }

    pub fn zero_point_energy(&self) -> f64 {
        0.5 * exact_sum_f64(&self.omega)
    }

    /// Logarithm of the partition function of the reactant, with energies from its lowest
    /// level.
    pub fn log_reactant_partition(&self, beta: f64) -> f64 {
        log_vibrational_partition(&self.omega, beta)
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

    fn slowest(&self) -> f64 {
        self.omega.iter().fold(f64::INFINITY, |a, b| a.min(*b))
    }

    /// How much of the flux correlation function comes back.
    ///
    /// The rate is the time integral of this function, so it needs a function that decays
    /// and stays away. A finite bath is not damped and always comes back. This is the
    /// integral of the modulus over one period of the slowest mode around a multiple of
    /// this period, over the one around zero, for the multiple up to twelve where it is
    /// largest. It is one for a single mode, which comes back in full after every period.
    pub fn correlation_return(&self, beta: f64) -> Result<f64, SiError> {
        if !positive(beta) {
            return Err(SiError::value("beta has to be positive"));
        }
        let correlation = self.correlation(beta, self.stationary_time(beta)?);
        let rule = gauss_legendre_rule(PANEL_NODES)?;
        let half = PI / self.slowest();
        let panels = (0.5 * half * correlation.curvature().sqrt()).ceil();
        if panels.is_nan() || panels > MOST_PANELS {
            return Err(SiError::value(format!(
                "the slowest mode of the bath is too slow: the correlation function decays about {panels:.1e} \
                 times faster than half a period of this mode, and at most {MOST_PANELS:.0e} is accepted"
            )));
        }
        let panels = panels.max(1.0) as usize;
        let weights: Vec<f64> = (0..=2 * PERIODS)
            .map(|part| correlation.weight(&rule, part as f64 * half, half, panels))
            .collect();
        let largest = weights[1..]
            .chunks_exact(2)
            .map(|around| 0.5 * (around[0] + around[1]))
            .fold(0.0, f64::max);
        Ok(largest / weights[0])
    }

    /// [`Self::correlation_return`] of a bath that has a rate, and an error for one that
    /// has none.
    pub fn require_rate(&self, beta: f64) -> Result<f64, SiError> {
        let returned = self.correlation_return(beta)?;
        if returned < NO_RATE_RETURN {
            return Ok(returned);
        }
        Err(SiError::runtime(format!(
            "this bath has no rate: its correlation function does not decay for good, {:.0} % of it comes back within {PERIODS} periods of the slowest mode",
            100.0 * returned.min(1.0)
        )))
    }

    /// Exact golden-rule rate of the bath, `delta^2` times the integral of
    /// `exp(f(s - i t))` over all real times `t`.
    ///
    /// A finite bath returns to its start after a long time. The integral ends at the
    /// first decay, as for the continuous bath that the modes stand for. A bath without a
    /// rate is refused, see [`Self::require_rate`], and so is one whose integrand does not
    /// fall below `1e-12` within half a period of its slowest mode.
    pub fn exact_rate(&self, beta: f64, coupling: f64) -> Result<ExactGoldenRate, SiError> {
        if !positive(beta) || !positive(coupling.abs()) {
            return Err(SiError::value(
                "beta has to be positive, and the coupling finite and not zero",
            ));
        }
        self.require_rate(beta)?;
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
        let last = PI / self.slowest();
        let rule = gauss_legendre_rule(PANEL_NODES)?;
        let no_decay = || {
            SiError::runtime(
                "the correlation function of the bath stays above 1e-12 for half a period of the slowest mode, so the time integral of the exact rate has no end",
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

    /// The 12-mode bath of the paper at the temperature with `beta w_c` = `cold`, with
    /// another number of modes and another energy.
    fn at(modes: usize, energy: f64, cold: f64, bias: f64) -> SpinBoson {
        let lambda = energy * 27.98 * cold;
        SpinBoson::debye(modes, lambda, cold, bias * lambda).unwrap()
    }

    #[test]
    fn a_single_mode_comes_back_in_full_and_has_no_rate() {
        // At the higher energies the mode decays to nothing before it comes back.
        for energy in [0.01, 1.0, 10.0] {
            for cold in [0.5, 6.0, 12.0, 24.0] {
                for bias in [-1.5, 0.0, 0.25, 1.0, 1.5] {
                    let model = at(1, energy, cold, bias);
                    let returned = model.correlation_return(1.0).unwrap();
                    assert!((returned - 1.0).abs() < 1e-9, "{returned}");
                    let error = model.exact_rate(1.0, 0.3).unwrap_err().to_string();
                    assert!(error.contains("this bath has no rate"), "{error}");
                }
            }
        }
    }

    /// Values of a trapezoidal sum with 12 points within the width of the first decay.
    #[test]
    fn the_return_is_a_property_of_the_whole_model() {
        for (modes, energy, cold, bias, expected) in [
            (4, 1.0, 2.398, 0.25, 0.31),
            (6, 1.0, 5.995, 0.25, 0.11),
            (12, 1.0, 14.388, 0.25, 0.013),
            (12, 0.25, 5.995, 0.25, 0.17),
            (3, 1.0, 2.398, 1.5, 0.63),
        ] {
            let returned = at(modes, energy, cold, bias).require_rate(1.0).unwrap();
            assert!((returned / expected - 1.0).abs() < 0.04, "{returned}");
        }
        // The bath of the paper at 300 K, and a bath of as many modes that is too weak to
        // decay.
        assert!(at(12, 1.0, 2.398, 0.25).require_rate(1.0).unwrap() < 1e-8);
        assert!(at(12, 0.025, 14.388, 0.25).require_rate(1.0).is_err());
    }

    /// `log10(k beta hbar)` of the continuous bath, from a quadrature over the density in
    /// SciPy. The published tables have -8.00, -9.05 and -9.12.
    #[test]
    fn a_few_modes_stand_for_the_damped_oscillator() {
        for (frequency, friction, expected) in [
            (4.0, 4.0, -7.998_934),
            (4.0, 128.0, -9.046_227),
            (0.5, 0.5, -9.122),
        ] {
            let bath = |modes| {
                SpinBoson::brownian_oscillator(modes, 60.0, frequency, friction, 0.0).unwrap()
            };
            let model = bath(14);
            assert!((model.reorganization_energy() - 60.0).abs() < 1e-12);
            let rate = model.exact_rate(1.0, 0.1).unwrap().log_rate / 10f64.ln();
            assert!(
                (rate - expected).abs() < 1e-3,
                "{frequency} {friction}: {rate}"
            );
            let more = bath(24).exact_rate(1.0, 0.1).unwrap().log_rate / 10f64.ln();
            assert!((rate - more).abs() < 5e-5, "{rate} {more}");
        }
        assert!(SpinBoson::brownian_oscillator(14, 60.0, 4.0, 0.01, 0.0).is_err());
        assert!(SpinBoson::brownian_oscillator(0, 60.0, 4.0, 4.0, 0.0).is_err());
        assert!(SpinBoson::brownian_oscillator(14, 60.0, 4.0, f64::NAN, 0.0).is_err());
    }

    #[test]
    fn the_frequencies_carry_the_reorganization_energy() {
        let model = SpinBoson::debye(12, 40.0, 0.5, 10.0).unwrap();
        assert!((model.reorganization_energy() - 40.0).abs() < 1e-13);
        assert!(SpinBoson::debye(0, 40.0, 0.5, 10.0).is_err());
        assert!(SpinBoson::debye(12, -40.0, 0.5, 10.0).is_err());
        assert!(SpinBoson::debye(12, 40.0, f64::NAN, 10.0).is_err());
    }

    #[test]
    fn a_bath_that_is_too_slow_for_its_time_integral_is_an_error() {
        for (energy, cutoff, driving_force) in [(1.0, 1e-9, 0.0), (1.0, 1.0, 1e300)] {
            let model = SpinBoson::debye(12, energy, cutoff, driving_force).unwrap();
            let error = model.correlation_return(1.0).unwrap_err().to_string();
            assert!(error.contains("too slow"), "{error}");
            assert!(model.exact_rate(1.0, 0.3).is_err());
        }
    }
}
