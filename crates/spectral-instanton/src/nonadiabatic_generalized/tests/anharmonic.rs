//! Estimated change of the rate by potentials that are not harmonic.

use super::super::*;
use super::BiasedHarmonic;

/// Wells at `-x0` and `x0` with a frequency of 1, for `hbar = m = 1`.
struct Wells {
    x0: f64,
    shape: Shape,
}

enum Shape {
    /// The energy of dissociation.
    Morse(f64),
    /// The coefficient of the fourth power.
    Quartic(f64),
}

impl GeneralizedNaModel for Wells {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        let y = x + self.x0;
        match self.shape {
            Shape::Morse(d) => {
                let a = (0.5 / d).sqrt();
                let e = (-a * y).exp();
                (
                    d * (1.0 - e).powi(2),
                    2.0 * d * a * e * (1.0 - e),
                    2.0 * d * a * a * e * (2.0 * e - 1.0),
                )
            }
            Shape::Quartic(c) => (
                0.5 * y * y + c * y.powi(4),
                y + 4.0 * c * y.powi(3),
                1.0 + 12.0 * c * y * y,
            ),
        }
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let (v, dv, ddv) = self.v0_jet(-x);
        (v, -dv, ddv)
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        -self.x0
    }

    fn x_product_guess(&self) -> f64 {
        self.x0
    }

    fn is_symmetric(&self) -> bool {
        true
    }
}

fn flat(beta: f64) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    }
}

fn change(model: &dyn GeneralizedNaModel, beta: f64) -> f64 {
    let opts = GeneralizedLobattoOptions::default();
    match lobatto_generalized_na_rate(model, beta, 1e-4, &opts) {
        Ok(found) => {
            assert!(found.anharmonic_change.abs() <= LARGEST_ANHARMONIC_CHANGE);
            found.anharmonic_change
        }
        Err(GeneralizedNaRefusal::Anharmonic { change, .. }) => {
            assert!(change.abs() > LARGEST_ANHARMONIC_CHANGE);
            change
        }
        Err(error) => panic!("beta = {beta}: {error}"),
    }
}

/// The expected values are the exact correlation function of two electronic flux operators
/// at half of the imaginary time over that of its expansion, from both states on a grid.
/// In the Morse wells, the average of the potential alone has the wrong sign.
#[test]
fn the_estimate_is_near_the_exact_change() {
    let morse = |x0: f64, d: f64| Wells {
        x0,
        shape: Shape::Morse(d),
    };
    let quartic = Wells {
        x0: 2.0,
        shape: Shape::Quartic(0.1),
    };
    let cases: [(&str, &dyn GeneralizedNaModel, f64, f64); 5] = [
        ("flat behind the wells", &flat(8.0), 8.0, 0.02),
        ("flat behind the wells", &flat(12.0), 12.0, 0.32),
        ("deep Morse wells", &morse(2.5, 20.0), 24.0, 0.05),
        ("Morse wells", &morse(2.0, 8.0), 24.0, 0.11),
        ("quartic wells", &quartic, 12.0, -0.33),
    ];
    for (what, model, beta, exact) in cases {
        let found = change(model, beta);
        assert!(
            (found - exact).abs() < 0.1,
            "{what}, beta = {beta}: {found}"
        );
        assert_eq!(found > 0.0, exact > 0.0, "{what}, beta = {beta}: {found}");
    }
}

#[test]
fn harmonic_wells_have_no_change() {
    for beta in [6.0, 24.0] {
        let found = change(&BiasedHarmonic { bias: 0.0 }, beta);
        assert!(found.abs() < 1e-8, "beta = {beta}: {found:e}");
    }
}

/// With the rest of the well flat, the rate was 0.25 times the exact one here.
#[test]
fn a_cold_flat_well_is_refused_by_name() {
    let opts = GeneralizedLobattoOptions::default();
    let error = lobatto_generalized_na_rate(&flat(24.0), 24.0, 1e-4, &opts).unwrap_err();
    let GeneralizedNaRefusal::Anharmonic { change, place, x } = error else {
        panic!("{error}");
    };
    assert!(change > 1.0, "{change}");
    let side = match place {
        Place::ReactantWell => -1.0,
        Place::ProductWell => 1.0,
        Place::Barrier => panic!("the barrier is harmonic"),
    };
    assert!((3.5..4.5).contains(&(side * x)), "{place}: {x}");
}
