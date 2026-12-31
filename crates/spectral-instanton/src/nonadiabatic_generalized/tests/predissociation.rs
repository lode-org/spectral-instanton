//! A bound state that crosses a repulsive one: the curves, the exact rate and the instanton.

use super::super::*;
use super::assert_close;

pub(super) const BOHR: f64 = 0.529177210903;
pub(super) const WAVENUMBER: f64 = 1.0 / 219474.6313632;
pub(super) const KELVIN: f64 = 1.0 / 315775.02480407;
pub(super) const HYDROGEN: f64 = 1.00782503;
pub(super) const DEUTERIUM: f64 = 2.01410178;
pub(super) const TRITIUM: f64 = 3.0160492;

pub(super) fn curves() -> (BoundCurve, RepulsiveCurve) {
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
            quadratic: -0.13 * BOHR * BOHR,
        },
    )
}

/// The A state of SH and the repulsive state that breaks its bond, in atomic units, for a
/// hydrogen isotope. The curves are those of Wheeler, Orr-Ewing and Ashfold, J. Chem. Phys.
/// 107, 7591 (1997), doi:10.1063/1.475108. Their repulsive curve has `exp(-(b1 y + b2 y^2))`,
/// so `b2` changes its sign here.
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
    assert!((model.crossing() - 3.31900).abs() < 1e-5);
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

/// Lifetime of the lowest level in nanoseconds, from the golden rule with Numerov wave functions
/// and the coupling of Wheeler and co-workers, which depends on the distance.
fn lifetime_of_the_lowest_level(isotope: f64) -> f64 {
    const FIRST: f64 = 1.7;
    const STEP: f64 = 0.004;
    const NANOSECONDS: f64 = 2.4188843265857e-8;
    let model = hydride(isotope);
    let mass = model.mass();
    let distance = |i: usize| FIRST + STEP * i as f64;
    let bound = |i: usize| model.v0_jet(distance(i) - model.crossing()).0;
    let repulsive = |i: usize| model.v1_jet(distance(i) - model.crossing()).0;
    let numerov = |energy: f64, curve: &dyn Fn(usize) -> f64, points: &[usize]| {
        let f = |i: usize| 1.0 + STEP * STEP / 6.0 * mass * (energy - curve(points[i]));
        let mut wave = vec![0.0, 1e-30];
        for i in 1..points.len() - 1 {
            wave.push(((12.0 - 10.0 * f(i)) * wave[i] - f(i - 1) * wave[i - 1]) / f(i + 1));
        }
        wave
    };

    let points: Vec<usize> = (0..1100).collect();
    let (mut low, mut high) = (0.0, 2000.0 * WAVENUMBER);
    for _ in 0..60 {
        let energy = 0.5 * (low + high);
        if numerov(energy, &bound, &points).iter().any(|&y| y < 0.0) {
            high = energy;
        } else {
            low = energy;
        }
    }
    let energy = 0.5 * (low + high);
    let turn = points.iter().rposition(|&i| bound(i) < energy).unwrap();
    let mut level = numerov(energy, &bound, &points[..=turn]);
    let inward: Vec<usize> = points[turn..].iter().rev().copied().collect();
    let mut outer = numerov(energy, &bound, &inward);
    let scale = level[turn] / outer.pop().unwrap();
    level.extend(outer.iter().rev().map(|y| y * scale));
    let norm = STEP * level.iter().map(|y| y * y).sum::<f64>();

    let points: Vec<usize> = (0..4600).collect();
    let free = numerov(energy, &repulsive, &points);
    let last = points.len() - 2;
    let wavenumber = (2.0 * mass * (energy - repulsive(last))).sqrt();
    let slope = (free[last + 1] - free[last - 1]) / (2.0 * STEP * wavenumber);
    let amplitude = free[last].powi(2) + slope.powi(2);
    let density = 2.0 * mass / (std::f64::consts::PI * wavenumber * amplitude);

    let coupling = |i: usize| {
        let y = distance(i) * BOHR - 1.68;
        (44.0 + 140.0 * y + 60.0 * y * y) * WAVENUMBER
    };
    let overlap: f64 = (0..level.len())
        .map(|i| STEP * level[i] * coupling(i) * free[i])
        .sum();
    let width = std::f64::consts::TAU * overlap * overlap * density / norm;
    NANOSECONDS / width
}

/// Wheeler's own lifetimes, read from figures 3.11 and 3.13 of his thesis (Bristol, 1997). They
/// are 1.7 % above the ones here. His printed distance of the crossing has two decimals, which
/// alone can change them by 14 and 20 %. With the other sign of `b2` they come out 9 and 21 %
/// too long, while levels near the crossing hardly change.
#[test]
fn the_lowest_levels_live_as_long_as_in_the_source_of_the_curves() {
    for (isotope, nanoseconds) in [(HYDROGEN, 2.98), (DEUTERIUM, 265.0)] {
        let found = lifetime_of_the_lowest_level(isotope);
        assert_close(found / nanoseconds, 1.0, 0.04, "lifetime");
    }
}

#[test]
fn the_example_has_the_same_curves() {
    let text = include_str!("../../../examples/config/any-coupling-predissociation.toml");
    let example: toml::Table = text.parse().unwrap();
    let (bound, repulsive) = curves();
    for (table, key, expected) in [
        ("bound", "depth", bound.depth),
        ("bound", "position", bound.position),
        ("bound", "steepness", bound.steepness),
        ("bound", "quadratic", bound.quadratic),
        ("repulsive", "asymptote", repulsive.asymptote),
        ("repulsive", "height", repulsive.height),
        ("repulsive", "position", repulsive.position),
        ("repulsive", "steepness", repulsive.steepness),
        ("repulsive", "quadratic", repulsive.quadratic),
    ] {
        let found = example["model"][table][key].as_float().unwrap();
        assert_close(found / expected, 1.0, 1e-6, key);
    }
}

/// The expected values are thermal averages of the widths of the levels, from another
/// calculation with complex scaling of the bond length.
#[test]
fn the_exact_rate_is_that_of_the_widths_of_the_levels() {
    for (isotope, kelvin, coupling, expected) in [
        (HYDROGEN, 160.0, 100.0, 4.1908e-12),
        (HYDROGEN, 325.0, 1.0, 4.0088e-14),
        (HYDROGEN, 325.0, 200.0, 1.6728e-09),
        (DEUTERIUM, 200.0, 200.0, 9.8095e-12),
        (DEUTERIUM, 275.0, 5.0, 7.9491e-14),
        (DEUTERIUM, 275.0, 100.0, 3.2302e-11),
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

/// The same rates from complex scaling, with the coupling constant everywhere. The flux-side
/// rate of the last two is 0.84 and 0.67 times these, and its plateau hides that.
#[test]
fn the_width_rate_agrees_with_complex_scaling() {
    for (isotope, kelvin, coupling, expected) in [
        (HYDROGEN, 325.0, 1.0, 4.00818e-14),
        (HYDROGEN, 160.0, 100.0, 4.19139e-12),
        (DEUTERIUM, 275.0, 100.0, 3.23030e-11),
        (DEUTERIUM, 270.0, 500.0, 9.98183e-10),
        (DEUTERIUM, 450.0, 300.0, 2.47977e-08),
        (HYDROGEN, 400.0, 1000.0, 3.43045e-07),
    ] {
        let beta = 1.0 / (kelvin * KELVIN);
        let model = hydride(isotope);
        let found = predissociation_width_rate(&model, beta, coupling * WAVENUMBER).unwrap();
        let what = format!("{kelvin} K, {coupling} cm-1: {found:?}");
        assert_close(found.rate_zr / expected, 1.0, 1e-3, &what);
        assert!(found.mesh_error < 1e-6 && found.end_error < 1e-4, "{what}");
    }
}

/// The levels that carry the rate decay about as fast as they vibrate. The onset is where the
/// same bond still has a rate just below it and none just above.
#[test]
fn levels_that_decay_as_fast_as_they_vibrate_have_no_rate() {
    let model = hydride(HYDROGEN);
    let beta = 1.0 / (481.0 * KELVIN);
    let rate = |coupling: f64| predissociation_width_rate(&model, beta, coupling);
    let error = rate(1337.0 * WAVENUMBER).unwrap_err().to_string();
    assert!(error.contains("about as fast as they vibrate"), "{error}");
    let onset: f64 = error.rsplit(' ').next().unwrap().parse().unwrap();
    assert!(
        rate(0.98 * onset).is_ok() && rate(1.02 * onset).is_err(),
        "{error}"
    );
}

/// Near the crossing the pairs of nuclear flux operators have a flat maximum in `tau` at these
/// temperatures, or none, and give no good rate.
#[test]
fn a_distant_surface_repairs_the_rate_close_to_the_crossover() {
    let opts = ExactFluxSideOptions::for_a_bound_state();
    for (isotope, kelvin, coupling) in [
        (DEUTERIUM, 275.0, 5.0),
        (DEUTERIUM, 275.0, 100.0),
        (DEUTERIUM, 275.0, 200.0),
        (HYDROGEN, 340.0, 100.0),
        (HYDROGEN, 340.0, 200.0),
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
/// 325 K, and another one at 328 K. A Gaussian for each of them would give the rate a narrow
/// peak there.
#[test]
fn a_branch_that_is_flat_in_time_gives_no_peak() {
    let model = hydride(HYDROGEN);
    let opts = ExactFluxSideOptions::for_a_bound_state();
    let ratios = [325.0, 328.0, 330.0].map(|kelvin| {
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
