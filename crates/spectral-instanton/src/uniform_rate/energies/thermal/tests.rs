use super::{part_above, Tilt};
use crate::uniform_rate::{Source, Threshold};

/// `K` of a normal distribution with this mean at `β = 0`.
fn normal(mean: f64, spread: f64, at: f64) -> Tilt {
    let variance = spread * spread;
    Tilt {
        ln: -mean * at + 0.5 * variance * at * at,
        slopes: [-mean + variance * at, variance, 0.0, 0.0],
    }
}

/// `K` of `(E + a)^(k - 1)` from `E = -a` up.
fn gamma(shape: f64, a: f64, at: f64) -> Tilt {
    Tilt {
        ln: at * a - shape * at.ln(),
        slopes: [
            a - shape / at,
            shape / at.powi(2),
            -2.0 * shape / at.powi(3),
            6.0 * shape / at.powi(4),
        ],
    }
}

#[test]
fn a_normal_distribution_has_the_part_of_the_error_function() {
    let (mean, spread) = (3.0, 2.0);
    let level_at = mean / (spread * spread);
    let level = normal(mean, spread, level_at);
    for (at, exact) in [
        (level_at, 0.5),
        (level_at - 0.5, 0.841_344_746_068_542_9),
        (level_at + 0.5, 0.158_655_253_931_457_05),
        (level_at - 1.0, 0.977_249_868_051_820_8),
    ] {
        let part = part_above(at, &normal(mean, spread, at), level_at, &level).expect("part");
        assert!((part - exact).abs() < 1.0e-12, "{at}: {part}");
    }
}

#[test]
fn a_long_tail_has_its_own_part_and_no_step_at_the_level() {
    for shape in [9_u32, 16, 40] {
        let k = f64::from(shape);
        let level_at = 1.0;
        let level = gamma(k, k, level_at);
        let mut last = None;
        for i in -40..=40 {
            let at = 1.0 + 0.02 * f64::from(i) * 3.0 / k.sqrt();
            // The share of a gamma distribution beyond `βa`.
            let (mut term, mut exact) = ((-at * k).exp(), 0.0);
            for j in 0..shape {
                exact += term;
                term *= at * k / f64::from(j + 1);
            }
            let Ok(part) = part_above(at, &gamma(k, k, at), level_at, &level) else {
                assert!(exact < 2.0e-3, "{shape} {at}: {exact}");
                continue;
            };
            assert!(
                (part - exact).abs() < 3.0e-4,
                "{shape} {at}: {part} {exact}"
            );
            let miss = part - exact;
            if let Some(last) = last.replace(miss) {
                let step: f64 = miss - last;
                assert!(step.abs() < 1.0e-4, "{shape} {at}: {step}");
            }
        }
    }
}

/// `1/(1 + e^W)` with `W = 2A (1 - √(1 - d/A))` at the depth `d` below the top, the
/// barrier `A sech²`. Its orbits have the constant `A`. The level lies `barrier` below
/// the top, in units of `1/β_c`.
fn exact_part_above(a: f64, barrier: f64, ratio: f64) -> f64 {
    let (mut above, mut all) = (0.0, 0.0);
    let width = 1.0e-3;
    let mut depth = a - 0.5 * width;
    while depth > -40.0 {
        let action = 2.0 * a * (1.0 - (1.0 - depth / a).sqrt());
        let weight = (ratio * depth - action - (-action).exp().ln_1p()).exp();
        all += weight;
        if depth < barrier {
            above += weight;
        }
        depth -= width;
    }
    above / all
}

#[test]
fn a_barrier_on_a_level_loses_what_lies_below_on_both_sides_of_the_crossover() {
    for (a, barrier) in [(30.0, 6.0), (45.0, 6.0), (60.0, 9.0)] {
        let threshold = Threshold {
            beta_c: 1.0,
            barrier,
            frequencies: Vec::new(),
            half_rotations: 0.0,
        };
        let source = Source::of_one_coordinate(vec![f64::ln(a)]);
        let mut last = f64::NEG_INFINITY;
        for ratio in [1.1, 1.02, 1.0, 0.98, 0.9, 0.8, 0.7] {
            let energies = threshold
                .energies_of_source(&source, ratio, None)
                .expect("energies");
            assert_eq!(energies.refusal, None, "{a} {ratio}");
            let exact = exact_part_above(a, barrier, ratio).ln();
            let miss = (energies.shift - exact).abs();
            let bar = energies.rest.orbits + 1.0e-3;
            assert!(miss < bar, "{a} {ratio}: {} {exact} {bar}", energies.shift);
            assert!(miss < 0.034, "{a} {ratio}: {} {exact}", energies.shift);
            assert!(energies.shift > last && energies.shift < 0.0, "{a} {ratio}");
            last = energies.shift;
        }
    }
}

#[test]
fn colder_temperatures_alone_give_the_mean_energy_and_the_spread() {
    let threshold = Threshold {
        beta_c: 1.0,
        barrier: 9.0,
        frequencies: vec![0.7],
        half_rotations: 1.5,
    };
    let source = Source::of_one_coordinate(vec![f64::ln(60.0)]);
    for ratio in [1.03, 1.1, 1.2] {
        let both = threshold.of_source(&source, ratio).expect("both sides");
        let colder = threshold
            .of_colder(ratio, |at| {
                assert!(at > ratio - 1.0e-12, "{at} is warmer than {ratio}");
                source.ln_kappa(0, at)
            })
            .expect("one side");
        for (one, other) in colder.iter().zip(&both) {
            assert!(
                (one / other - 1.0).abs() < 1.0e-3,
                "{ratio}: {colder:?} {both:?}"
            );
        }
    }
}

/// The orbits end at twice `β_c`, and there the mean energy is still above the level.
#[test]
fn a_level_past_the_coldest_orbit_is_reached_as_a_normal_distribution_falls() {
    let (a, barrier) = (16.0, 14.0);
    let threshold = Threshold {
        beta_c: 1.0,
        barrier,
        frequencies: Vec::new(),
        half_rotations: 0.0,
    };
    let source = Source::of_one_coordinate(vec![f64::ln(a)]);
    let at = |ratio| {
        threshold
            .energies_of_source(&source, ratio, None)
            .expect("energies")
    };
    assert!(at(1.0).shift.abs() < 1.0e-3);
    let cold = at(1.6);
    assert_eq!(cold.refusal, None);
    let exact = exact_part_above(a, barrier, 1.6).ln();
    assert!(cold.shift < 0.0 && exact < 0.0, "{} {exact}", cold.shift);
    assert!(
        (cold.shift - exact).abs() < cold.rest.orbits,
        "{cold:?} {exact}"
    );
    assert!(cold.rest.orbits >= -cold.shift, "{cold:?}");
}

#[test]
fn a_rate_whose_mean_energy_rises_on_cooling_stays_and_says_why() {
    let threshold = Threshold {
        beta_c: 1.0,
        barrier: 6.0,
        frequencies: Vec::new(),
        half_rotations: 0.0,
    };
    let source = Source::of_one_coordinate(vec![f64::ln(30.0), -4.0]);
    let cold = threshold.energies_of_source(&source, 1.4, None);
    let reason = cold.expect_err("no energies").to_string();
    assert!(reason.contains("does not fall on cooling"), "{reason}");
}
