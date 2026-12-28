mod anharmonic;
mod bo_instanton;
mod boundary;
mod correlation;
mod decay;
mod distant;
mod error;
mod flux_side;
mod levels;
mod limits;
mod low_barrier;
mod paths;
mod predissociation;
mod propagator;
mod rates;
mod scattering;

use super::*;

/// Compare with the error `tolerance` for values below 1, and relative to larger ones.
fn assert_close(found: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (found - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {found:.15e} against {expected:.15e}"
    );
}

/// The same for all components of two vectors, relative to the largest one.
fn assert_all_close(found: &[f64], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(found.len(), expected.len(), "{what}");
    let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (a, b)) in found.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tolerance * scale,
            "{what}, component {i}: {a:.15e} against {b:.15e}"
        );
    }
}

/// Derivative at 0 from four values at distances of at most `2 h`, with an error of
/// order `h^4`.
fn derivative(h: f64, f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let [far_below, below, above, far_above] = [-2.0, -1.0, 1.0, 2.0].map(|k| f(k * h));
    (0..below.len())
        .map(|i| (8.0 * (above[i] - below[i]) - (far_above[i] - far_below[i])) / (12.0 * h))
        .collect()
}

/// Two harmonic wells at -4 and 4 without an end, the product lower by `bias`, for
/// `hbar = m = omega = 1`.
struct BiasedHarmonic {
    bias: f64,
}

impl GeneralizedNaModel for BiasedHarmonic {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        (0.5 * (x + 4.0).powi(2), x + 4.0, 1.0)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        (0.5 * (x - 4.0).powi(2) - self.bias, x - 4.0, 1.0)
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        -2.3
    }

    fn x_product_guess(&self) -> f64 {
        2.3
    }
}

/// The model in other units of time and energy. The unit of length is the same.
fn other_units(
    model: &ZarotiadisDoubleHarmonic,
    time: f64,
    energy: f64,
) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        hbar: model.hbar * energy * time,
        mass: model.mass * energy * time * time,
        omega: model.omega / time,
        x0: model.x0,
        beta: model.beta / energy,
    }
}
