//! Rates of cold reactants from their levels, against the exact ones.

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
