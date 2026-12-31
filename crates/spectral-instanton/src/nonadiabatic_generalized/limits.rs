//! Limiting rates in closed form: Marcus, Eyring and the golden rule.

use rgsafemath_core::log_sinh_positive;

use super::{ZarotiadisDoubleHarmonic, PI};

/// Classical Marcus theory `k_Marcus Z_R` for the symmetric double-harmonic model, with the
/// activation energy `lambda / 4` (Marcus, J. Chem. Phys. 24, 966 (1956),
/// doi:10.1063/1.1742723).
///
/// With `Z_R^cl = 1 / (beta hbar omega)` and `k_Marcus = (Delta^2 / hbar) sqrt(pi beta / lambda) exp(-beta lambda / 4)`:
/// `k_Marcus Z_R = (Delta^2 / (beta hbar^2 omega)) sqrt(pi beta / lambda) exp(-beta lambda / 4)`.
pub fn marcus_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let lam = model.reorganization_energy();
    let k_m = (delta * delta / model.hbar)
        * (PI * model.beta / lam).sqrt()
        * rgsafemath_core::exp_certified(-0.25 * model.beta * lam);
    let z_r_cl = 1.0 / (model.beta * model.hbar * model.omega);
    k_m * z_r_cl
}

/// Classical Eyring transition-state theory `k_Eyring Z_R = (1 / (2 pi beta hbar)) exp(-beta V_ad^ddagger)`
/// on the lower adiabatic surface `E_-(x) = V_bar(x) - sqrt(dV(x)^2 + Delta^2)`
/// (Eyring, J. Chem. Phys. 3, 107 (1935), doi:10.1063/1.1749604).
/// Returns `None` when the adiabatic barrier vanishes (`Delta >= m omega^2 x0^2` or `V_ad^ddagger <= 0`).
pub fn eyring_tst_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> Option<f64> {
    let k = model.mass * model.omega * model.omega;
    if delta >= k * model.x0 * model.x0 {
        return None;
    }
    let v_bar_0 = 0.5 * k * model.x0 * model.x0;
    let v_ddagger = v_bar_0 - delta;
    if v_ddagger <= 0.0 {
        return None;
    }
    Some(
        rgsafemath_core::exp_certified(-model.beta * v_ddagger)
            / (2.0 * PI * model.beta * model.hbar),
    )
}

/// Golden-rule instanton rate `k_GR Z_R` on harmonic wells without truncation.
///
/// With `u = omega beta hbar / 2`, the action `S = 2 m omega x0^2 tanh(u / 2)` and
/// `-d^2 S / dtau^2 = 2 m omega^3 x0^2 / sinh(u)`,
/// ```text
/// k_GR Z_R = (Delta / hbar)^2 sqrt(2 pi hbar / -S'') exp(-S / hbar) / (2 sinh(u))
///          = (Delta / hbar)^2 sqrt(pi hbar / (m omega^3 x0^2 sinh(u))) exp(-S / hbar) / 2.
/// ```
/// `sinh(u)` exceeds the range of `f64` at `u > 710`, so the product is a sum of
/// logarithms.
pub fn golden_rule_analytic_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let ZarotiadisDoubleHarmonic {
        hbar,
        mass,
        omega,
        x0,
        beta,
    } = *model;
    let u = 0.5 * omega * beta * hbar;
    let action = 2.0 * mass * omega * x0 * x0 * rgsafemath_core::tanh_certified(0.5 * u);
    let ln_width = rgsafemath_core::ln_certified(PI * hbar / (mass * omega.powi(3) * x0 * x0))
        - log_sinh_positive(u);
    rgsafemath_core::exp_certified(
        2.0 * rgsafemath_core::ln_certified(delta / hbar) + 0.5 * ln_width
            - rgsafemath_core::ln_certified(2.0_f64)
            - action / hbar,
    )
}
