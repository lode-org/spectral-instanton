//! Estimated change of the rate by what the expansion around the paths leaves out.

use super::super::*;
use super::predissociation::{hydride, KELVIN, WAVENUMBER};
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

/// With a dividing surface that leaves only the electronic flux.
fn distant(
    model: &dyn GeneralizedNaModel,
    beta: f64,
    coupling: f64,
    x_alpha: f64,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let opts = GeneralizedLobattoOptions {
        xa_grid: vec![x_alpha],
        refine_xa: false,
        ..Default::default()
    };
    lobatto_generalized_na_rate(model, beta, coupling, &opts)
}

/// The expected values are from the exact correlation function in imaginary time, from both
/// states on a grid. They compare the rate that its minimum and its second derivative there
/// give with the one of the instanton.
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
    let cases: [(&str, &dyn GeneralizedNaModel, f64, f64); 6] = [
        ("flat behind the wells", &flat(8.0), 8.0, -0.014),
        ("flat behind the wells", &flat(12.0), 12.0, -0.023),
        ("deep Morse wells", &morse(2.5, 20.0), 12.0, 0.024),
        ("Morse wells", &morse(2.0, 8.0), 8.0, 0.092),
        ("quartic wells", &quartic, 4.0, -0.113),
        ("quartic wells", &quartic, 12.0, -0.140),
    ];
    for (what, model, beta, exact) in cases {
        let found = distant(model, beta, 1e-4, 10.0).unwrap().expansion_change;
        let found = found.expect(what);
        assert!(
            (found - exact).abs() < 0.06,
            "{what}, beta = {beta}: {found}"
        );
    }
}

#[test]
fn harmonic_wells_have_hardly_a_change() {
    for beta in [6.0, 24.0] {
        let opts = GeneralizedLobattoOptions::default();
        let model = BiasedHarmonic { bias: 0.0 };
        let rate = lobatto_generalized_na_rate(&model, beta, 1e-4, &opts).unwrap();
        let found = rate.expansion_change.unwrap();
        assert!(found.abs() < 0.02, "beta = {beta}: {found:e}");
    }
}

/// Without the end of the wells, the rate was 0.25 times the exact one here.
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

/// The rate was 0.015 of the exact one. The width cancels the change of `c(0)` in the
/// estimate of the change of the rate, which was -19 % at the weaker coupling.
#[test]
fn a_change_of_the_width_does_not_hide_a_cold_flat_well() {
    let opts = GeneralizedLobattoOptions::default();
    let model = ZarotiadisDoubleHarmonic {
        x0: 1.6,
        ..flat(36.0)
    };
    for coupling in [1e-4, 0.05] {
        let error = lobatto_generalized_na_rate(&model, 36.0, coupling, &opts).unwrap_err();
        let GeneralizedNaRefusal::Anharmonic { change, .. } = error else {
            panic!("{error}");
        };
        assert!(change > 10.0, "{change}");
    }
}

/// The rate was 3 times the exact one. The minimum of the exact correlation function is at
/// 0.6 of the imaginary time, and the rate from there is 0.37 times that of the path.
#[test]
fn a_path_at_the_wrong_imaginary_time_is_refused() {
    let coupling = 5.0 * WAVENUMBER;
    let hydrogen = hydride(1.00782503);
    let opts = GeneralizedLobattoOptions::default();
    let beta = 1.0 / (150.0 * KELVIN);
    for found in [
        distant(&hydrogen, beta, coupling, 2.5),
        lobatto_generalized_na_rate(&hydrogen, beta, coupling, &opts),
    ] {
        let error = found.unwrap_err();
        let GeneralizedNaRefusal::ImaginaryTime {
            change,
            path,
            minimum,
        } = error
        else {
            panic!("{error}");
        };
        assert!((change + 0.63).abs() < 0.03, "{change}");
        assert!((path - 0.32).abs() < 0.02, "{path}");
        assert!((minimum - 0.60).abs() < 0.03, "{minimum}");
    }

    let deuterium = hydride(2.01410178);
    for (model, kelvin) in [(&hydrogen, 200.0), (&deuterium, 150.0)] {
        let beta = 1.0 / (kelvin * KELVIN);
        let rate = lobatto_generalized_na_rate(model, beta, coupling, &opts).unwrap();
        let change = rate.expansion_change.unwrap();
        assert!(change.abs() < 0.2, "{kelvin} K: {change}");
    }
}
