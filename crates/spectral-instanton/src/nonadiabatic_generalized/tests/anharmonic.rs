//! Estimated change of the rate by what the expansion around the paths leaves out.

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

const BOHR: f64 = 0.529177210903;
const WAVENUMBER: f64 = 1.0 / 219474.6313632;
const KELVIN: f64 = 1.0 / 315775.02480407;

/// The S-H stretch at the bound state and at the repulsive state that breaks the bond, in
/// atomic units, with `x = 0` at the crossing.
struct Hydride {
    mass: f64,
    crossing: f64,
}

impl Hydride {
    fn new(isotope: f64) -> Self {
        let mut own = Self {
            mass: 31.9720707 * isotope / (31.9720707 + isotope) * 1822.888486,
            crossing: 0.0,
        };
        let (mut low, mut high) = (3.1, 3.6);
        for _ in 0..60 {
            let middle = 0.5 * (low + high);
            if own.v0_jet(middle).0 < own.v1_jet(middle).0 {
                low = middle;
            } else {
                high = middle;
            }
        }
        own.crossing = 0.5 * (low + high);
        own
    }
}

impl GeneralizedNaModel for Hydride {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        let (depth, a, b) = (8675.0 * WAVENUMBER, 2.90, -2.33);
        let y = (x + self.crossing) * BOHR - 1.423;
        let p = 1.0 + a * y + b * y * y;
        let dp = a + 2.0 * b * y;
        let e = depth * (-a * y).exp();
        (
            depth - p * e,
            -(dp - a * p) * e * BOHR,
            -(2.0 * b - 2.0 * a * dp + a * a * p) * e * BOHR * BOHR,
        )
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        let y = (x + self.crossing) * BOHR - 1.68;
        let e = 4626.17 * WAVENUMBER * (-3.26 * y + 0.13 * y * y).exp();
        let g = -3.26 + 0.26 * y;
        (
            e - 564.0 * WAVENUMBER,
            e * g * BOHR,
            e * (g * g + 0.26) * BOHR * BOHR,
        )
    }

    fn mass(&self) -> f64 {
        self.mass
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        1.423 / BOHR - self.crossing
    }

    fn x_product_guess(&self) -> f64 {
        0.7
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

/// The rate was 3 times the exact one. The minimum of the exact correlation function is at
/// 0.6 of the imaginary time, and the rate from there is 0.37 times that of the path.
#[test]
fn a_path_at_the_wrong_imaginary_time_is_refused() {
    let coupling = 5.0 * WAVENUMBER;
    let hydrogen = Hydride::new(1.00782503);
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

    let deuterium = Hydride::new(2.01410178);
    for (model, kelvin) in [(&hydrogen, 200.0), (&deuterium, 150.0)] {
        let beta = 1.0 / (kelvin * KELVIN);
        let rate = lobatto_generalized_na_rate(model, beta, coupling, &opts).unwrap();
        let change = rate.expansion_change.unwrap();
        assert!(change.abs() < 0.2, "{kelvin} K: {change}");
    }
}
