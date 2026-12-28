//! A bound state that crosses a repulsive one: the curves, the exact rate and the instanton.

use super::super::*;
use super::assert_close;

pub(super) const BOHR: f64 = 0.529177210903;
pub(super) const WAVENUMBER: f64 = 1.0 / 219474.6313632;
pub(super) const KELVIN: f64 = 1.0 / 315775.02480407;
pub(super) const HYDROGEN: f64 = 1.00782503;
pub(super) const DEUTERIUM: f64 = 2.01410178;

fn curves() -> (BoundCurve, RepulsiveCurve) {
    (
        BoundCurve {
            depth: 8675.0 * WAVENUMBER,
            position: 1.423 / BOHR,
            steepness: 2.90 * BOHR,
            quadratic: -2.33 * BOHR * BOHR,
        },
        RepulsiveCurve {
            asymptote: -564.0 * WAVENUMBER,
            height: 4626.17 * WAVENUMBER,
            position: 1.68 / BOHR,
            steepness: 3.26 * BOHR,
            quadratic: 0.13 * BOHR * BOHR,
        },
    )
}

/// The A state of SH and the repulsive state that breaks its bond, in atomic units, for a
/// hydrogen isotope. The curves are those of Wheeler, Orr-Ewing and Ashfold, J. Chem. Phys.
/// 107, 7591 (1997), doi:10.1063/1.475108.
pub(super) fn hydride(isotope: f64) -> Predissociation {
    let mass = 31.9720707 * isotope / (31.9720707 + isotope) * 1822.888486;
    let (bound, repulsive) = curves();
    Predissociation::new(mass, 1.0, bound, repulsive).unwrap()
}

pub(super) fn instanton(
    model: &Predissociation,
    kelvin: f64,
    coupling: f64,
) -> Result<GeneralizedNaRate, GeneralizedNaRefusal> {
    let opts = GeneralizedLobattoOptions::default();
    let beta = 1.0 / (kelvin * KELVIN);
    lobatto_generalized_na_rate(model, beta, coupling * WAVENUMBER, &opts)
}

#[test]
fn the_curves_have_their_derivatives_and_cross_at_zero() {
    let model = hydride(HYDROGEN);
    assert!((model.v0_jet(0.0).0 - model.v1_jet(0.0).0).abs() < 1e-14);
    assert!((model.crossing() - 3.31944).abs() < 1e-5);
    assert!(model.v0_jet(model.x_reactant_guess()).1.abs() < 1e-14);
    let h = 1e-4;
    for x in [-1.0, -0.3, 0.2, 1.5] {
        for jet in [&|x| model.v0_jet(x) as (f64, f64, f64), &|x| {
            model.v1_jet(x) as (f64, f64, f64)
        }] as [&dyn Fn(f64) -> (f64, f64, f64); 2]
        {
            let (low, high) = (jet(x - h), jet(x + h));
            assert_close((high.0 - low.0) / (2.0 * h), jet(x).1, 1e-6, "slope");
            assert_close((high.1 - low.1) / (2.0 * h), jet(x).2, 1e-6, "curvature");
        }
    }
}

#[test]
fn curves_that_do_not_cross_are_an_error() {
    let (bound, repulsive) = curves();
    let shifted = |asymptote: f64| RepulsiveCurve {
        asymptote,
        ..repulsive
    };
    for (bound, repulsive, reason) in [
        (bound, shifted(-1.0), "at its minimum"),
        (bound, shifted(1.0), "does not cross"),
        (
            BoundCurve {
                depth: 0.0,
                ..bound
            },
            repulsive,
            "positive",
        ),
        (
            BoundCurve {
                quadratic: 2.0,
                ..bound
            },
            repulsive,
            "minimum",
        ),
    ] {
        let error = Predissociation::new(1800.0, 1.0, bound, repulsive).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
    }
}

/// The expected values are thermal averages of the widths of the levels, from another
/// calculation with complex scaling of the bond length.
#[test]
fn the_exact_rate_is_that_of_the_widths_of_the_levels() {
    for (isotope, kelvin, coupling, expected) in [
        (HYDROGEN, 150.0, 100.0, 2.113e-12),
        (HYDROGEN, 325.0, 1.0, 3.664e-14),
        (HYDROGEN, 325.0, 200.0, 1.5301e-09),
        (DEUTERIUM, 200.0, 200.0, 8.2544e-12),
        (DEUTERIUM, 275.0, 5.0, 7.4217e-14),
        (DEUTERIUM, 275.0, 100.0, 3.0164e-11),
    ] {
        let opts = ExactFluxSideOptions::for_a_bound_state();
        let beta = 1.0 / (kelvin * KELVIN);
        let model = hydride(isotope);
        let found = exact_predissociation_rate(&model, beta, coupling * WAVENUMBER, &opts).unwrap();
        let error = (found.rate_zr / expected - 1.0).abs();
        assert!(
            error < 0.025 && found.plateau_error < 0.05,
            "{kelvin} K, {coupling} cm-1: {found:?} against {expected:e}"
        );
    }
}

/// The rates were 1.45 and 1.27 times the exact ones, from pairs of nuclear flux operators
/// with a flat maximum in `tau`.
#[test]
fn a_distant_surface_repairs_the_rate_close_to_the_crossover() {
    let opts = ExactFluxSideOptions::for_a_bound_state();
    for (isotope, kelvin, coupling) in [
        (DEUTERIUM, 275.0, 5.0),
        (DEUTERIUM, 275.0, 100.0),
        (DEUTERIUM, 275.0, 200.0),
        (HYDROGEN, 325.0, 100.0),
        (HYDROGEN, 325.0, 200.0),
    ] {
        let model = hydride(isotope);
        let rate = instanton(&model, kelvin, coupling).unwrap();
        let beta = 1.0 / (kelvin * KELVIN);
        let exact = exact_predissociation_rate(&model, beta, coupling * WAVENUMBER, &opts).unwrap();
        let ratio = rate.rate_zr / exact.rate_zr;
        assert!(
            (ratio - 1.0).abs() < 0.2,
            "{kelvin} K, {coupling} cm-1: {ratio}"
        );
        assert!(rate.frac_ee > 0.999 && rate.action_margin == f64::INFINITY);
    }
}

/// One of the four branches of a pair of nuclear flux operators has no decay in time at
/// 320 K. With a Gaussian of its own the rate was 1.67 times the exact one there and 1.25
/// times at 318 K.
#[test]
fn a_branch_that_is_flat_in_time_gives_no_peak() {
    let model = hydride(HYDROGEN);
    let opts = ExactFluxSideOptions::for_a_bound_state();
    let ratios = [316.0, 318.0, 320.0].map(|kelvin| {
        let rate = instanton(&model, kelvin, 100.0).unwrap();
        assert!(rate.x_alpha_star < 0.2, "{}", rate.x_alpha_star);
        let beta = 1.0 / (kelvin * KELVIN);
        let exact = exact_predissociation_rate(&model, beta, 100.0 * WAVENUMBER, &opts);
        rate.rate_zr / exact.unwrap().rate_zr
    });
    for pair in ratios.windows(2) {
        let step = pair[1] / pair[0];
        assert!((step - 1.0).abs() < 0.05, "{ratios:?}");
    }
    assert!((1.0..1.15).contains(&ratios[2]), "{ratios:?}");
}

/// Far below the crossover the surface stays where `c(0)` is smallest.
#[test]
fn a_cold_rate_keeps_its_surface() {
    let rate = instanton(&hydride(DEUTERIUM), 200.0, 100.0).unwrap();
    assert!(rate.action_margin > NEAR_CROSSOVER);
    assert!(rate.x_alpha_star < 0.2, "{}", rate.x_alpha_star);
    let ratio = rate.energy_ratio.unwrap();
    assert!((1.3..1.5).contains(&ratio), "{ratio}");
}
