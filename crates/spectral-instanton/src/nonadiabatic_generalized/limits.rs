//! Limiting rates in closed form: Marcus, Eyring and the golden rule.

use super::{ZarotiadisDoubleHarmonic, PI};

/// Classical Marcus theory `k_Marcus Z_R` for the symmetric double-harmonic model.
///
/// With `Z_R^cl = 1 / (beta hbar omega)` and `k_Marcus = (Delta^2 / hbar) sqrt(pi beta / lambda) exp(-beta lambda / 4)`:
/// `k_Marcus Z_R = (Delta^2 / (beta hbar^2 omega)) sqrt(pi beta / lambda) exp(-beta lambda / 4)`.
pub fn marcus_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let lam = model.reorganization_energy();
    let k_m = (delta * delta / model.hbar)
        * (PI * model.beta / lam).sqrt()
        * (-0.25 * model.beta * lam).exp();
    let z_r_cl = 1.0 / (model.beta * model.hbar * model.omega);
    k_m * z_r_cl
}

/// Classical Eyring transition-state theory `k_Eyring Z_R = (1 / (2 pi beta hbar)) exp(-beta V_ad^ddagger)`
/// on the lower adiabatic surface `E_-(x) = V_bar(x) - sqrt(dV(x)^2 + Delta^2)`.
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
    Some((-model.beta * v_ddagger).exp() / (2.0 * PI * model.beta * model.hbar))
}

/// Exact analytic golden-rule instanton rate `k_GR Z_R` on untruncated harmonic wells:
/// `S = 2 m omega x0^2 tanh(omega beta hbar / 4)`,
/// `-d^2 S / dtau^2 = 2 m omega^3 x0^2 / sinh(omega beta hbar / 2)`,
/// `k_GR Z_R = (Delta^2 / hbar^2) * sqrt(2 pi hbar / (-S'')) / (2 sinh(omega beta hbar / 2)) * exp(-S / hbar)`.
pub fn golden_rule_analytic_rate_zr(model: &ZarotiadisDoubleHarmonic, delta: f64) -> f64 {
    let b = model.beta * model.hbar;
    let w = model.omega;
    let s = 2.0 * model.mass * w * model.x0 * model.x0 * (0.25 * w * b).tanh();
    let neg_s2 = 2.0 * model.mass * w * w * w * model.x0 * model.x0 / (0.5 * w * b).sinh();
    let c0 = (delta * delta / (model.hbar * model.hbar)) / (2.0 * (0.5 * w * b).sinh())
        * (-s / model.hbar).exp();
    (2.0 * PI * model.hbar / neg_s2).sqrt() * c0
}
