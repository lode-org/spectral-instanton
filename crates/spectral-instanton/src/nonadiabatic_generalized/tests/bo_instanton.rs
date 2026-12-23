//! Born--Oppenheimer instanton against the periodic orbit in closed quadratures.

use super::super::*;
use super::other_units;
use crate::quad::gauss_legendre_rule;

/// `k Z_R = (2 pi hbar (-dT/dE))^(-1/2) exp(-S / hbar)` of the periodic orbit with the
/// period `beta hbar`, for `hbar = m = omega = 1`.
///
/// Between the wells the surface is `(x^2 + x_0^2)/2 - r(x)` with
/// `r(x)^2 = x_0^2 x^2 + Delta^2`. For the turning point `a` this gives
/// `V(x) - V(a) = (a^2 - x^2) g` with `g = x_0^2 / (r(x) + r(a)) - 1/2`, so the
/// integrals over `x = a sin(theta)` have no singular end.
fn periodic_orbit_rate(x0: f64, beta: f64, delta: f64) -> f64 {
    let rule = gauss_legendre_rule(24).unwrap();
    let r = |x: f64| (x0 * x).hypot(delta);
    // Period, `dT/da` and the abbreviated action.
    let orbit = |a: f64| -> [f64; 3] {
        let mut out = [0.0; 3];
        let (mut low, mut width) = (0.0, delta / (x0 * a));
        while low < 0.5 * PI {
            let high = (low + width).min(0.5 * PI);
            for (y, w) in rule.nodes.iter().zip(&rule.weights) {
                let theta = 0.5 * (low + high) + 0.5 * (high - low) * y;
                let weight = 2.0 * w * (high - low);
                let x = a * theta.sin();
                let sum = r(x) + r(a);
                let speed = (2.0 * (x0 * x0 / sum - 0.5)).sqrt();
                let dsum = x0 * x0 * (x * theta.sin() / r(x) + a / r(a));
                out[0] += weight / speed;
                out[1] += weight * x0 * x0 * dsum / (sum * sum * speed.powi(3));
                out[2] += weight * (a * theta.cos()).powi(2) * speed;
            }
            (low, width) = (high, 2.0 * width);
        }
        out
    };
    // The period grows with the amplitude.
    let (mut low, mut high) = (1e-3, x0 * (1.0 - 1e-9));
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if orbit(middle)[0] < beta {
            low = middle;
        } else {
            high = middle;
        }
    }
    let a = 0.5 * (low + high);
    let [_, slope, action] = orbit(a);
    let energy = 0.5 * (a * a + x0 * x0) - r(a);
    let force = a - x0 * x0 * a / r(a);
    (-action - beta * energy).exp() / (2.0 * PI * slope / -force).sqrt()
}

#[test]
fn rate_is_that_of_the_periodic_orbit() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    // At 0.01 the surface bends within 1/400 of the distance of the crossing to a well.
    for delta in [1e-2, 0.1, 0.199, 0.2, 0.25, 0.5, 1.5, 3.0, 6.0] {
        let expected = periodic_orbit_rate(model.x0, model.beta, delta);
        let rate = bo_instanton_1d(&model, delta).unwrap();
        assert!(
            (rate / expected - 1.0).abs() < 1e-5,
            "Delta = {delta}: {rate:e} against {expected:e}"
        );
    }
}

/// Rates of the reference for 300 beads. At `Delta = 0.25` its 1.06e-13 is above the
/// limit of many beads, because the surface bends within a tenth of a unit.
#[test]
fn rate_matches_the_published_table() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, published) in [(0.5, 1.05e-13), (1.5, 3.99e-13), (3.0, 1.72e-11)] {
        let rate = bo_instanton_1d_rate_zr(&model, delta).unwrap();
        assert!(
            (rate / published - 1.0).abs() < 5e-3,
            "Delta = {delta}: {rate:e} against {published:e}"
        );
    }
}

#[test]
fn no_instanton_above_the_crossover_temperature() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    // The barrier frequency is sqrt(16/Delta - 1), and the crossover is at
    // 6 sqrt(16/Delta - 1) = 2 pi.
    let crossover = 16.0 / (1.0 + (PI / 3.0).powi(2));
    assert!(bo_instanton_1d(&model, 0.999 * crossover).is_ok());
    let error = bo_instanton_1d(&model, 1.001 * crossover).unwrap_err();
    assert!(error.to_string().contains("no instanton"), "{error}");
    assert_eq!(bo_instanton_1d_rate_zr(&model, 1.001 * crossover), None);
}

#[test]
fn rate_does_not_depend_on_the_units() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [0.25, 3.0] {
        let expected = bo_instanton_1d(&model, delta).unwrap();
        for (time, energy) in [(1e4, 1e-8), (1e-6, 1e12)] {
            let scaled = other_units(&model, time, energy);
            let rate = time * bo_instanton_1d(&scaled, delta * energy).unwrap();
            assert!(
                (rate / expected - 1.0).abs() < 1e-8,
                "Delta = {delta}, time unit {time:e}: {rate:e} against {expected:e}"
            );
        }
    }
}

#[test]
fn refuses_a_coupling_that_is_not_positive() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(bo_instanton_1d(&model, delta).is_err());
    }
}
