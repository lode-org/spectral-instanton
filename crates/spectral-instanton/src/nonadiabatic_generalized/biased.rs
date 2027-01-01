//! Two harmonic wells with a bias, and their golden rule in closed form.

use rgsafemath_core::log_sinh_positive;

use super::{GeneralizedNaModel, PI};

/// Two harmonic wells of one frequency without an end, the product lower by `bias`:
///
/// - `V_0(x) = 0.5 * m * omega^2 * (x + x0)^2`
/// - `V_1(x) = 0.5 * m * omega^2 * (x - x0)^2 - bias`
#[derive(Debug, Clone, Copy)]
pub struct BiasedDoubleHarmonic {
    pub hbar: f64,
    pub mass: f64,
    pub omega: f64,
    pub x0: f64,
    /// Energy that the reaction sets free. It is negative for an endothermic reaction.
    pub bias: f64,
}

impl BiasedDoubleHarmonic {
    fn jet(&self, d: f64) -> (f64, f64, f64) {
        let k = self.mass * self.omega * self.omega;
        (0.5 * k * d * d, k * d, k)
    }

    /// Reorganization energy `lambda = 2 m omega^2 x0^2`.
    pub fn reorganization_energy(&self) -> f64 {
        2.0 * self.mass * self.omega * self.omega * self.x0 * self.x0
    }
}

impl GeneralizedNaModel for BiasedDoubleHarmonic {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        self.jet(x + self.x0)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let (v, dv, ddv) = self.jet(x - self.x0);
        (v - self.bias, dv, ddv)
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn hbar(&self) -> f64 {
        self.hbar
    }

    fn x_reactant_guess(&self) -> f64 {
        -self.x0
    }

    fn x_product_guess(&self) -> f64 {
        self.x0
    }

    fn is_symmetric(&self) -> bool {
        self.bias == 0.0
    }
}

/// Golden-rule instanton rate `k_GR Z_R` on harmonic wells with a bias.
///
/// With `u = omega beta hbar / 2`, the bias `e` and the reorganization energy `l` in units
/// of `hbar omega`, and the imaginary time `t / omega` on the product,
/// ```text
/// phi(t) = l (cosh(u) - cosh(u - t)) / sinh(u) - e t,    sinh(u - t) = (e / l) sinh(u),
/// k_GR Z_R = (Delta / hbar)^2 sqrt(2 pi / -phi'') exp(-phi) / (2 omega sinh(u)),
/// -phi'' = l cosh(u - t) / sinh(u).
/// ```
/// The hyperbolic functions exceed the range of `f64` at low temperature, so the products
/// are sums of logarithms.
pub fn biased_golden_rule_rate_zr(model: &BiasedDoubleHarmonic, beta: f64, delta: f64) -> f64 {
    let BiasedDoubleHarmonic {
        hbar, omega, bias, ..
    } = *model;
    let quantum = hbar * omega;
    let (energy, lambda) = (bias / quantum, model.reorganization_energy() / quantum);
    let u = 0.5 * beta * quantum;
    let ln_sinh = log_sinh_positive(u);
    let ln_ratio = rgsafemath_core::ln_certified((energy / lambda).abs()) + ln_sinh;
    let distance = if ln_ratio > 40.0 {
        ln_ratio + std::f64::consts::LN_2
    } else {
        rgsafemath_core::asinh_certified(rgsafemath_core::exp_certified(ln_ratio))
    };
    let rest = distance.copysign(energy);
    let time = u - rest;
    let ln_cosh = distance
        + rgsafemath_core::ln1p_certified(rgsafemath_core::exp_certified(-2.0 * distance))
        - std::f64::consts::LN_2;
    // cosh(u) - cosh(u - t) = 2 sinh(t / 2) sinh(u - t / 2)
    let halves = [0.5 * time, u - 0.5 * time];
    let lift = if halves.contains(&0.0) {
        0.0
    } else {
        let ln_product = halves
            .map(|x| log_sinh_positive(x.abs()))
            .iter()
            .sum::<f64>()
            - ln_sinh;
        2.0 * rgsafemath_core::exp_certified(ln_product) * (halves[0] * halves[1]).signum()
    };
    let action = lambda * lift - energy * time;
    let ln_width = rgsafemath_core::ln_certified(2.0 * PI / lambda) + ln_sinh - ln_cosh;
    rgsafemath_core::exp_certified(
        2.0 * rgsafemath_core::ln_certified(delta / hbar) + 0.5 * ln_width
            - action
            - rgsafemath_core::ln_certified(2.0 * omega)
            - ln_sinh,
    )
}
