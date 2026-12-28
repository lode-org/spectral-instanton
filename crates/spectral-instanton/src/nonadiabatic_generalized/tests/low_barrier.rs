//! Rates over barriers below `2 k_B T`, against exact ones and the classical limit.

use super::super::low_barrier::{low_barrier_rate, LowBarrier, LowBarrierRate};
use super::super::scattering::{Channels, OpenEnds};
use super::super::*;
use super::{other_units, BiasedHarmonic};

fn well(beta: f64, x0: f64) -> ZarotiadisDoubleHarmonic {
    ZarotiadisDoubleHarmonic {
        x0,
        beta,
        ..ZarotiadisDoubleHarmonic::paper_default()
    }
}

fn rate(model: &dyn GeneralizedNaModel, beta: f64, delta: f64) -> LowBarrierRate {
    match low_barrier_rate(model, beta, delta).unwrap() {
        LowBarrier::Rate(found) => found,
        other => panic!("{other:?}"),
    }
}

/// The barriers are 1.27 and 1.88 `k_B T`.
#[test]
fn the_error_holds_the_exact_rate() {
    for (beta, x0, delta) in [
        (1.1977215164015609, 2.38044866063568, 2.2067691757606203),
        (1.2235592638193977, 3.6335813178603917, 6.82532847965313),
    ] {
        let model = well(beta, x0);
        let found = rate(&model, beta, delta);
        let options = ExactFluxSideOptions::default();
        let exact = projected_two_channel_flux_side_rate(&model, delta, &options).unwrap();
        let ratio = found.rate_zr / exact.rate_zr;
        assert!(
            (ratio - 1.0).abs() < found.error() + exact.error(),
            "{ratio}"
        );
        assert!(
            (ratio - 1.0).abs() < 0.02 && found.error() < 0.15,
            "{found:?}"
        );
    }
}

/// The classical rate of a hot particle with the first order of the tunnelling through the top.
/// The coupling is so strong that the particle stays on the lower surface.
fn classical(model: &dyn GeneralizedNaModel, well: f64, beta: f64, delta: f64) -> f64 {
    let lower = |x: f64| {
        let (a, b) = (model.v0_jet(x).0, model.v1_jet(x).0);
        0.5 * (a + b) - (0.5 * (a - b)).hypot(delta)
    };
    let step = 1e-3;
    let place = |i: i32| f64::from(i) * step;
    let steps = (well.abs() / step) as i32;
    let top = (-steps..steps)
        .map(place)
        .filter(|x| x.abs() < 0.5 * well.abs())
        .max_by(|a, b| lower(*a).total_cmp(&lower(*b)));
    let top = top.unwrap();
    let curvature = (lower(top + 0.01) - 2.0 * lower(top) + lower(top - 0.01)) / 1e-4;
    let tunnelling = 1.0 - beta * beta * curvature / 24.0;
    (-beta * lower(top)).exp() / (2.0 * PI * beta) * tunnelling
}

/// With another product each particle above the top leaves in its first vibration, and `1/e` of
/// them are left after `1 - 1/e` of it. Nearly all are above this barrier, and they are 1.6 times
/// faster. The result is between this and the classical rate.
#[test]
fn a_hot_well_has_the_classical_rate() {
    let (beta, delta) = (0.1, 8.0);
    let equal = well(beta, 6.0);
    let ratio = rate(&equal, beta, delta).rate_zr / classical(&equal, 6.0, beta, delta);
    // The turn of the states at the top is a barrier of its own of 0.07 / m.
    assert!((ratio - 1.0).abs() < 7e-3, "{ratio}");

    let biased = BiasedHarmonic { bias: 6.0 };
    let found = rate(&biased, beta, delta);
    let ratio = found.rate_zr / classical(&biased, 4.0, beta, delta);
    let between = (1.6 / (1.0 - (-1.0_f64).exp())).sqrt();
    assert!((ratio / between - 1.0).abs() < 0.03, "{ratio} {between}");
    assert!(ratio.ln() < found.error(), "{ratio} {found:?}");
}

#[test]
fn a_higher_barrier_and_none_are_told_apart() {
    let found = |delta| low_barrier_rate(&well(2.0, 3.0), 2.0, delta).unwrap();
    assert!(matches!(found(0.5), LowBarrier::High(height) if height > 2.0));
    assert!(matches!(found(7.0), LowBarrier::Rate(_)));
    assert!(matches!(found(10.0), LowBarrier::Absent));
}

#[test]
fn the_rate_does_not_depend_on_the_units() {
    let (beta, delta) = (1.5, 2.6);
    let model = well(beta, 2.4);
    let expected = rate(&model, beta, delta);
    for (time, energy) in [(1e4, 1e-8), (1e-6, 1e12)] {
        let found = rate(
            &other_units(&model, time, energy),
            beta / energy,
            delta * energy,
        );
        for (a, b) in [
            (time * found.rate_zr, expected.rate_zr),
            (found.error(), expected.error()),
        ] {
            assert!((a / b - 1.0).abs() < 1e-7, "{time:e}: {a:e} against {b:e}");
        }
    }
}

/// Two constant states with a constant coupling reflect nothing, and nothing passes below them.
#[test]
fn constant_states_let_every_particle_pass() {
    struct Flat;
    impl GeneralizedNaModel for Flat {
        fn v0_jet(&self, _: f64) -> (f64, f64, f64) {
            (1.0, 0.0, 0.0)
        }
        fn v1_jet(&self, _: f64) -> (f64, f64, f64) {
            (2.0, 0.0, 0.0)
        }
        fn mass(&self) -> f64 {
            1.0
        }
        fn hbar(&self) -> f64 {
            1.0
        }
        fn x_reactant_guess(&self) -> f64 {
            -1.0
        }
        fn x_product_guess(&self) -> f64 {
            1.0
        }
    }
    let channels = Channels::in_units_of(&Flat, 1.0, 2.0);
    let open = OpenEnds::new(&channels, [-1.0, 1.5], 0.05);
    let lowest = 1.5 - 0.5_f64.hypot(2.0);
    assert!((open.lowest() - lowest).abs() < 1e-14);
    assert_eq!(open.probability(lowest - 0.1).unwrap(), 0.0);
    for above in [1e-3, 0.4, 2.0] {
        let found = open.probability(lowest + above).unwrap();
        assert!((found - 1.0).abs() < 1e-10, "{above}: {found}");
    }
}
