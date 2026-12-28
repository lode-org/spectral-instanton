//! Rates of cold reactants from their levels, against the exact ones.

use super::super::growth::graded;
use super::super::levels::{level_sum, LevelSum};
use super::super::model::Reduced;
use super::super::*;
use super::predissociation::{hydride, DEUTERIUM, KELVIN, WAVENUMBER};

fn double_well(beta: f64) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        x0: 3.104502378738271,
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    }
}

fn rate(model: &dyn GeneralizedNaModel, beta: f64, coupling: f64) -> GeneralizedNaRate {
    any_coupling_na_rate(model, beta, coupling, &GeneralizedLobattoOptions::default()).unwrap()
}

/// The integral over the energy of the path was 0.73 times the exact rate.
#[test]
fn a_cold_double_well_has_its_exact_rate() {
    let (beta, coupling) = (10.49242126371359, 0.0958687922938638);
    let model = double_well(beta);
    let found = rate(&model, beta, coupling);
    let options = ExactScatteringOptions::default();
    let exact = exact_two_channel_scattering_rate(&model, coupling, &options).unwrap();
    let ratio = found.rate_zr / exact;
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
    assert_eq!(found.way(), RateWay::Levels);
    assert!(found.path_energy().unwrap() < LEAST_ENERGY_RATIO);
}

/// The coupling pulls levels of the open reactant below its edge, and they carry the rate. Without
/// them it was 0.012 times the exact one at the larger coupling.
#[test]
fn the_levels_below_the_edge_of_an_open_reactant_count() {
    let beta = 12.0;
    let model = ZarotiadisDoubleHarmonic {
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    for coupling in [3.0, 6.0] {
        let found = rate(&model, beta, coupling);
        let options = ExactFluxSideOptions::default();
        let exact = projected_two_channel_flux_side_rate(&model, coupling, &options).unwrap();
        let ratio = found.rate_zr / exact.rate_zr;
        let error = found.theory_error + exact.error();
        assert!((ratio - 1.0).abs() < 0.2, "{coupling}: {ratio}");
        assert!(
            (1.0 / ratio - 1.0).abs() < error,
            "{coupling}: {ratio} {error}"
        );
    }
}

/// At 150 K the path has 0.76 times the exact rate, which is one of level widths too, but on the
/// coupled surfaces and without a barrier.
#[test]
fn a_cold_bond_has_its_exact_rate() {
    let model = hydride(DEUTERIUM);
    let beta = 1.0 / (150.0 * KELVIN);
    for coupling in [100.0, 300.0, 600.0].map(|value| value * WAVENUMBER) {
        let found = rate(&model, beta, coupling);
        let exact = predissociation_width_rate(&model, beta, coupling).unwrap();
        let ratio = found.rate_zr / exact.rate_zr;
        assert!((ratio - 1.0).abs() < 0.05, "{coupling}: {ratio}");
        assert!(
            (1.0 / ratio - 1.0).abs() < found.theory_error,
            "{coupling}: {ratio}"
        );
        assert_eq!(found.way(), RateWay::Levels);
        assert!(found.levels.unwrap() < 1.2, "{found:?}");
    }
}

/// The strong coupling leaves a barrier that is lower than the zero-point energy of the well, so
/// that a large part of the reaction goes over it.
#[test]
fn a_well_with_a_low_barrier_has_its_exact_rate() {
    let (beta, coupling, projected) = (2.1397994437546313, 5.815636590785761, 7.7163e-6);
    let model = ZarotiadisDoubleHarmonic {
        x0: 4.535299400510056,
        ..double_well(beta)
    };
    let found = rate(&model, beta, coupling);
    let ratio = found.rate_zr / projected;
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    assert!(
        (1.0 / ratio - 1.0).abs() < found.theory_error,
        "{ratio}: {found:?}"
    );
    assert_eq!(found.way(), RateWay::Levels);
}

/// A given position of the surface asks for the rate of this surface.
#[test]
fn a_given_surface_keeps_its_own_rate() {
    let (beta, coupling) = (10.49242126371359, 1e-3);
    let model = double_well(beta);
    let options = GeneralizedLobattoOptions {
        xa_grid: vec![0.0],
        ..GeneralizedLobattoOptions::default()
    };
    let found = any_coupling_na_rate(&model, beta, coupling, &options).unwrap();
    let alone = lobatto_generalized_na_rate(&model, beta, coupling, &options).unwrap();
    assert_eq!(found.rate_zr, alone.rate_zr);
    assert_eq!(found.way(), RateWay::Surface);
}

/// A harmonic well and a higher one that levels off above the crossing, but below the highest
/// level that counts, so that it is open.
struct LevelsOff {
    higher_reacts: bool,
}

type Jet = (f64, f64, f64);

impl LevelsOff {
    fn low(x: f64) -> Jet {
        let d = x + 3.0;
        (0.5 * d * d, d, 1.0)
    }

    fn high(x: f64) -> Jet {
        let (depth, steepness) = (9.0, 0.3);
        let e = (-steepness * (x - 2.5)).exp();
        let slope = 2.0 * depth * steepness * e;
        (
            1.0 + depth * (1.0 - e).powi(2),
            slope * (1.0 - e),
            slope * steepness * (2.0 * e - 1.0),
        )
    }

    fn mirrored(jet: fn(f64) -> Jet, x: f64) -> Jet {
        let (value, slope, curvature) = jet(-x);
        (value, -slope, curvature)
    }
}

impl GeneralizedNaModel for LevelsOff {
    fn v0_jet(&self, x: f64) -> Jet {
        if self.higher_reacts {
            Self::mirrored(Self::high, x)
        } else {
            Self::low(x)
        }
    }

    fn v1_jet(&self, x: f64) -> Jet {
        if self.higher_reacts {
            Self::mirrored(Self::low, x)
        } else {
            Self::high(x)
        }
    }

    fn mass(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn x_reactant_guess(&self) -> f64 {
        if self.higher_reacts {
            -2.5
        } else {
            -3.0
        }
    }

    fn x_product_guess(&self) -> f64 {
        -Self {
            higher_reacts: !self.higher_reacts,
        }
        .x_reactant_guess()
    }
}

/// Both directions have the same rate, and the one from the lower well is computed backwards.
#[test]
fn an_open_well_has_its_own_gap_in_both_directions() {
    let (beta, rule) = (5.0, graded().unwrap());
    for coupling in [0.5, 2.0] {
        let [forward, backward] = [true, false].map(|higher_reacts| {
            let model = LevelsOff { higher_reacts };
            level_sum(&Reduced::new(&model, beta, coupling).unwrap(), &rule).unwrap()
        });
        assert!(forward.lowering_error > 0.0, "{forward:?}");
        for value in [
            |sum: &LevelSum| sum.ln_rate.exp(),
            |sum: &LevelSum| sum.growth,
            |sum: &LevelSum| sum.lowering_error,
        ] {
            let ratio = value(&backward) / value(&forward);
            assert!(
                (ratio - 1.0).abs() < 1e-6,
                "{ratio}: {forward:?} {backward:?}"
            );
        }
    }
}
