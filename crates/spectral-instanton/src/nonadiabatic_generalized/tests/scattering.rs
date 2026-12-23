//! Exact scattering rate: published values, convergence and units.

use super::super::*;
use super::other_units;

fn rate(model: &ZarotiadisDoubleHarmonic, delta: f64, opts: &ExactScatteringOptions) -> f64 {
    exact_two_channel_scattering_rate(model, delta, opts).unwrap()
}

/// The exact column of Table I of the reference.
#[test]
fn exact_two_channel_scattering_matches_zarotiadis_table1() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, published) in [
        (1e-4, 1.95e-22),
        (1e-3, 1.95e-20),
        (1e-2, 1.95e-18),
        (0.1, 1.96e-16),
        (0.25, 1.25e-15),
        (0.5, 5.48e-15),
        (1.5, 1.27e-13),
        (3.0, 1.12e-11),
    ] {
        let found = rate(&model, delta, &ExactScatteringOptions::default());
        assert!(
            (found / published - 1.0).abs() < 0.015,
            "Delta = {delta}: {found:e} against {published:e}"
        );
    }
}

#[test]
fn rate_is_converged_with_sectors_and_box() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let base = ExactScatteringOptions::default();
    let sectors = ExactScatteringOptions {
        sectors_outer: 240,
        sectors_inner: 480,
        ..base
    };
    let energies = ExactScatteringOptions {
        u_panels: 28,
        ..base
    };
    let wide = ExactScatteringOptions {
        x_max: 24.0,
        sectors_outer: 300,
        ..base
    };
    // Far from the crossing the constant coupling still mixes the two states by
    // Delta over their gap, and the box cuts this off.
    for (delta, box_error) in [(1e-4, 1e-8), (0.25, 1e-5), (3.0, 1e-3)] {
        let found = rate(&model, delta, &base);
        for (name, opts, error) in [
            ("sectors", &sectors, 5e-6),
            ("energies", &energies, 1e-9),
            ("box", &wide, box_error),
        ] {
            let finer = rate(&model, delta, opts);
            assert!(
                (finer / found - 1.0).abs() < error,
                "Delta = {delta}, {name}: {finer:e} against {found:e}"
            );
        }
    }
}

#[test]
fn rate_does_not_depend_on_the_units() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let opts = ExactScatteringOptions::default();
    for delta in [0.25, 3.0] {
        let expected = rate(&model, delta, &opts);
        for (time, energy) in [(1e4, 1e-8), (1e-6, 1e12)] {
            let scaled = other_units(&model, time, energy);
            let found = time * rate(&scaled, delta * energy, &opts);
            assert!(
                (found / expected - 1.0).abs() < 1e-9,
                "Delta = {delta}, time unit {time:e}: {found:e} against {expected:e}"
            );
        }
    }
}

/// At a high temperature the default cutoff of the energy leaves out a visible part.
#[test]
fn a_cutoff_below_the_thermal_energies_is_an_error() {
    let model = ZarotiadisDoubleHarmonic {
        beta: 0.1,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let opts = ExactScatteringOptions::default();
    let error = exact_two_channel_scattering_rate(&model, 0.25, &opts).unwrap_err();
    assert!(error.to_string().contains("u_max"), "{error}");
    let more = ExactScatteringOptions {
        u_max: 28.0,
        u_panels: 28,
        ..opts
    };
    assert!(rate(&model, 0.25, &more) > 0.0);
}

#[test]
fn no_reaction_without_an_open_channel() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let opts = ExactScatteringOptions::default();
    for energy in [-1.0, 0.0] {
        let probability = two_channel_cumulative_reaction_prob(&model, 0.5, energy, &opts);
        assert_eq!(probability.unwrap(), 0.0);
    }
    // One open channel on each side below the second asymptote.
    let probability = two_channel_cumulative_reaction_prob(&model, 3.0, 10.0, &opts).unwrap();
    assert!((0.0..=1.0 + 1e-12).contains(&probability), "{probability}");
}
