//! Limiting rates against closed forms.

use super::super::*;

/// `sinh(beta hbar omega / 2)` exceeds the range of `f64` here, the rate does not.
#[test]
fn golden_rule_rate_is_finite_at_low_temperature() {
    let model = ZarotiadisDoubleHarmonic {
        beta: 1500.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let rate = golden_rule_analytic_rate_zr(&model, 1e-4);
    // tanh(375) = 1 and sinh(750) = exp(750)/2 to the last digit.
    let ln_rate = 2.0 * 1e-4_f64.ln() + 0.5 * (PI / 16.0).ln()
        - 2.0_f64.ln()
        - 0.5 * (750.0 - 2.0_f64.ln())
        - 32.0;
    let expected = ln_rate.exp();
    assert!(
        (rate / expected - 1.0).abs() < 1e-12,
        "{rate:e} against {expected:e}"
    );
}

#[test]
fn golden_rule_rate_is_the_product_of_its_factors() {
    let model = ZarotiadisDoubleHarmonic {
        hbar: 0.7,
        mass: 2.5,
        omega: 1.3,
        x0: 1.9,
        beta: 4.0,
    };
    let delta: f64 = 0.02;
    let u = 0.5 * 1.3 * 4.0 * 0.7_f64;
    let action = 2.0 * 2.5 * 1.3 * 1.9 * 1.9 * (0.5 * u).tanh();
    let curvature = 2.0 * 2.5 * 1.3_f64.powi(3) * 1.9 * 1.9 / u.sinh();
    let expected =
        (delta / 0.7).powi(2) * (2.0 * PI * 0.7 / curvature).sqrt() * (-action / 0.7).exp()
            / (2.0 * u.sinh());
    let rate = golden_rule_analytic_rate_zr(&model, delta);
    assert!(
        (rate / expected - 1.0).abs() < 1e-13,
        "{rate:e} against {expected:e}"
    );
}
