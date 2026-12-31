use super::*;
use crate::{ColdOptions, ColdSystem, Pes, PesDeriv};

fn rule() -> QuadratureRule {
    gauss_legendre_rule(NODES).expect("rule")
}

fn close(value: f64, expected: f64, within: f64, place: &str) {
    let apart = (value - expected).abs();
    assert!(apart <= within, "{place}: {value} and {expected}");
}

/// The orbits of an Eckart barrier of this opacity, whose action is
/// `2γ (1 - √(1 - ε/γ))`, with a factor `e^{growth ε}` of the modes across the path.
fn eckart(opacity: f64, growth: f64) -> Vec<OwnOrbit> {
    FAMILY
        .map(|delta| of_eckart(opacity, growth, 1.0 + delta))
        .to_vec()
}

/// The one at `β/β_c = ratio`.
fn of_eckart(opacity: f64, growth: f64, ratio: f64) -> OwnOrbit {
    let depth = opacity * (1.0 - ratio.powi(-2));
    let action_gap = ratio * depth - 2.0 * opacity * (1.0 - 1.0 / ratio);
    let bend = ratio.powi(3) / (2.0 * opacity);
    OwnOrbit {
        ratio,
        ln_kappa: action_gap + ratio.ln() + 0.5 * (2.0 * PI / bend).ln() + growth * depth,
        bar: 0.0,
        tolerance: 0.0,
        action_gap,
        ln_a: 0.0,
        slope: depth / action_gap - (1.0 + ratio) / (ratio * (ratio - 1.0)),
        h: 0.0,
        next_order: 0.0,
        next_order_here: 0.0,
        force_noise: None,
    }
}

#[test]
fn a_straight_action_gives_the_exact_rate_of_a_parabola() {
    let line = |depth: f64| Knot {
        depth,
        action: depth,
        ratio: 1.0,
        across: 0.0,
    };
    let actions = Actions {
        knots: vec![line(0.0), line(3.0), line(8.0)],
        tip: None,
        softens: false,
    };
    for ratio in [0.1, 0.5, 0.9, 0.98] {
        let exact = (PI * ratio / (PI * ratio).sin()).ln();
        let found = actions.ln_kappa(ratio, &rule()).expect("rate");
        close(found, exact, 1e-9, &format!("β/βc {ratio}"));
    }
    let endless = actions.ln_kappa(1.0, &rule()).expect_err("no end");
    assert!(endless.to_string().contains("no end"), "{endless}");
}

#[test]
fn four_orbits_give_the_action_of_an_eckart_barrier() {
    let opacity = 20.0;
    let (actions, curvatures) = Actions::through(&eckart(opacity, -0.1)).expect("actions");
    for (knot, curvature) in actions.knots[1..].iter().zip(curvatures) {
        let place = format!("β/βc {}", knot.ratio);
        let exact = knot.ratio.powi(3) / (2.0 * opacity);
        close(curvature / exact, 1.0, 0.06, &place);
        close(knot.across, -0.1 * knot.depth, 0.03, &place);
    }
    for part in 1..=100 {
        let depth = 0.0074 * opacity * f64::from(part);
        let next = (actions.knots.iter()).position(|knot| knot.depth >= depth);
        let next = next.expect("an orbit below");
        let action = 2.0 * opacity * (1.0 - (1.0 - depth / opacity).sqrt());
        let across = actions.at(depth, next) - action;
        close(across, 0.1 * depth, 0.05, &format!("depth {depth}"));
    }
}

/// Far above the crossover nothing is left of the modes, and `κ` goes to one.
#[test]
fn the_modes_across_the_path_fade_with_the_tunnelling() {
    for growth in [-0.3, 0.1] {
        let (actions, _) = Actions::through(&eckart(20.0, growth)).expect("actions");
        let [warm, hot] = [0.2, 0.02].map(|ratio| actions.ln_kappa(ratio, &rule()).expect("rate"));
        assert!(warm.abs() < 0.1 && hot.abs() < 2e-3, "{warm} {hot}");
    }
    // A slope from an orbit that was moved by its error alone.
    let mut steep = Actions::through(&eckart(20.0, -0.1)).expect("actions").0;
    steep.knots[1].across = 1.1 * steep.knots[1].depth;
    let refusal = steep.ln_kappa(0.9, &rule()).expect_err("no rate");
    assert!(refusal.to_string().contains("faster"), "{refusal}");
}

/// A `t` that grows evenly makes the parabola wider and leaves it one.
#[test]
fn an_even_softening_gives_the_exact_rate_of_a_wider_parabola() {
    for growth in [0.05, 0.4, 3.0] {
        let line = |depth: f64| Knot {
            depth,
            action: depth,
            ratio: 1.0,
            across: growth * depth,
        };
        let actions = Actions {
            knots: vec![line(0.0), line(3.0), line(8.0)],
            tip: None,
            softens: true,
        };
        let opens = (1.0 + 2.0 * growth).sqrt().recip();
        for part in [0.1, 0.5, 0.8] {
            let ratio = part * opens;
            let exact = (PI * part / (PI * part).sin()).ln();
            let found = actions.ln_kappa(ratio, &rule()).expect("rate");
            close(found, exact, 3e-4, &format!("{growth}, β/βc {ratio}"));
        }
    }
}

#[test]
fn the_width_of_the_barrier_gives_its_action_back() {
    let (cubic, _) = Actions::through(&eckart(20.0, -0.1)).expect("actions");
    for actions in [cubic.with_a_kink(), cubic] {
        let mut lowered = Lowered::new(&actions);
        lowered.reach(40.0).expect("a width");
        for part in 1..=80 {
            let depth = 0.5 * f64::from(part);
            let next = actions.knots.partition_point(|knot| knot.depth < depth);
            // No orbit has a positive `t` here.
            let action = actions.at(depth, next) + actions.stiffened(depth, next);
            let place = format!("depth {depth}, tip {:?}", actions.tip);
            close(lowered.action(depth), action, 1e-4 * (1.0 + action), &place);
        }
    }
}

#[test]
fn a_barrier_without_width_has_no_rate() {
    let (mut actions, _) = Actions::through(&eckart(20.0, 0.1)).expect("actions");
    actions.tip = Some([-3.0, 0.0]);
    let refusal = actions.ln_kappa(0.9, &rule()).expect_err("no rate");
    assert!(refusal.to_string().contains("no width"), "{refusal}");
}

#[test]
fn orbits_whose_period_does_not_grow_have_no_rate() {
    let mut orbits = eckart(20.0, 0.0);
    orbits[1].slope = orbits[0].slope - 4.0;
    let refusal = Actions::through(&orbits).expect_err("not steady");
    assert!(refusal.to_string().contains("does not grow"), "{refusal}");
}

/// `e^{-x² - |x|³/2}`, narrower than its parabola from the top on.
struct Ridge;

impl Ridge {
    fn at(x: f64) -> [f64; 3] {
        let slope = 2.0 * x + 1.5 * x * x.abs();
        let g = (-x * x - 0.5 * x.abs().powi(3)).exp();
        [g, -slope * g, (slope * slope - 2.0 - 3.0 * x.abs()) * g]
    }
}

impl Pes for Ridge {
    fn evaluate(&mut self, points: &[f64], _: usize, _: usize, order: u8) -> PesDeriv {
        let part = |i: usize| points.iter().map(|x| Self::at(*x)[i]).collect();
        PesDeriv {
            energy: part(0),
            gradient: (order >= 1).then(|| part(1)),
            hessian: (order >= 2).then(|| part(2)),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        Ok(vec![Self::at(x[0])[2] * v[0]])
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

/// `T/Tc`.
const WARMTHS: [f64; 5] = [1.2, 1.05, 1.01, 0.97, 0.85];

/// Opacities of `Ridge` and its exact `ln κ`, from the transmission of the Schrödinger
/// equation.
const EXACT: [(f64, [f64; 5]); 2] = [
    (12.0, [1.6535, 2.2728, 2.4962, 2.7527, 3.7855]),
    (60.0, [1.8871, 3.2405, 3.9139, 4.8170, 9.4154]),
];

/// Next to the crossover the fit through the orbits is refused at the smaller opacity,
/// and at the larger one it misses the exact rate by more than its bar.
#[test]
fn a_barrier_that_narrows_with_a_jump_keeps_its_rate() {
    for (opacity, rates) in EXACT {
        let masses = [2.0 * (opacity / (2.0 * PI)).powi(2)];
        let system = ColdSystem {
            masses: &masses,
            x_ts: &[0.0],
            e_ts: 1.0,
            molecule: false,
            periodic: false,
        };
        let family = CrossoverFamily::new(&mut Ridge, &system, opacity, ColdOptions::default)
            .expect("orbits");
        for (warmth, exact) in WARMTHS.into_iter().zip(rates) {
            let beta = opacity / warmth;
            let place = format!("opacity {opacity}, T/Tc {warmth}");
            let held = |rate: &CrossoverRate| (rate.ln_kappa - exact).abs() <= rate.bar.total();
            let energies = family.over_energies(beta).expect("rate");
            assert!(held(&energies), "{place}: {energies:?}, exact {exact}");
            let fit = family.uniform(beta);
            if warmth == 1.01 {
                let is_missed = fit.as_ref().map_or(opacity == 12.0, |fit| !held(fit));
                assert!(is_missed, "{place}: {fit:?}");
            }
            let Ok(fit) = fit else { continue };
            let (both, _) = fit.beside(energies, false);
            assert!(held(&both), "{place}: {both:?}, exact {exact}");
        }
    }
}

/// `V₀ sech²(x/a)` in hartree and electron masses, with two harmonic modes across the
/// path. Each has its wavenumber at the saddle, that far away, and the length over which
/// its force constant changes as `sech²`, over `a`.
pub(crate) struct Across {
    length: f64,
    modes: [[f64; 3]; 2],
}

pub(crate) const HEIGHT: f64 = 0.02;
/// `β` at the crossover, 250 K.
pub(crate) const COLD: f64 = 1.0 / (3.166_811_563e-6 * 250.0);

/// `sech²(x/a)` with its first two derivatives.
fn bell(x: f64, a: f64) -> [f64; 3] {
    let (s, t) = ((x / a).cosh().powi(-2), (x / a).tanh());
    [s, -2.0 * s * t / a, (4.0 - 6.0 * s) * s / (a * a)]
}

impl Across {
    pub(crate) fn new(modes: [[f64; 3]; 2]) -> Self {
        let length = (2.0 * HEIGHT).sqrt() * COLD / (2.0 * PI);
        Self { length, modes }
    }

    fn at(&self, x: &[f64]) -> (f64, [f64; 3], [f64; 9]) {
        let [mut energy, mut slope, mut bend] = bell(x[0], self.length).map(|v| HEIGHT * v);
        let (mut gradient, mut hessian) = ([0.0; 3], [0.0; 9]);
        for (i, [saddle, far, length]) in self.modes.into_iter().enumerate() {
            let [saddle, far] = [saddle, far].map(|w: f64| (w / 219_474.63).powi(2));
            let [stiff, first, second] =
                bell(x[0], length * self.length).map(|v| (saddle - far) * v);
            let (j, y) = (i + 1, x[i + 1]);
            energy += 0.5 * (far + stiff) * y * y;
            slope += 0.5 * first * y * y;
            bend += 0.5 * second * y * y;
            gradient[j] = (far + stiff) * y;
            hessian[4 * j] = far + stiff;
            hessian[j] = first * y;
            hessian[3 * j] = first * y;
        }
        (gradient[0], hessian[0]) = (slope, bend);
        (energy, gradient, hessian)
    }
}

impl Pes for Across {
    fn evaluate(&mut self, points: &[f64], _: usize, _: usize, order: u8) -> PesDeriv {
        let all: Vec<_> = points.chunks_exact(3).map(|x| self.at(x)).collect();
        PesDeriv {
            energy: all.iter().map(|at| at.0).collect(),
            gradient: (order >= 1).then(|| all.iter().flat_map(|at| at.1).collect()),
            hessian: (order >= 2).then(|| all.iter().flat_map(|at| at.2).collect()),
        }
    }

    fn product(&mut self, x: &[f64], v: &[f64]) -> Result<Vec<f64>, SiError> {
        let rows = self.at(x).2;
        let row = |row: &[f64]| row.iter().zip(v).map(|(h, v)| h * v).sum();
        Ok(rows.chunks_exact(3).map(row).collect())
    }

    fn has_directional_second_derivative(&self) -> bool {
        false
    }
}

/// Modes of [`Across`] and the exact `ln κ` at 1.25, 1 and 0.87 times the crossover
/// temperature, from three-dimensional scattering. The first has two modes that soften,
/// the second one that softens and one that stiffens.
const SOFTENING: [([[f64; 3]; 2], [f64; 3]); 2] = [
    (
        [[2900.0, 1100.0, 0.8], [3000.0, 1300.0, 0.7]],
        [2.0897, 4.0029, 6.2233],
    ),
    (
        [[3000.0, 800.0, 0.8], [1500.0, 2200.0, 1.2]],
        [1.5224, 2.7433, 4.1485],
    ),
];

#[test]
fn modes_that_soften_away_from_the_saddle_keep_the_rate_inside_its_bar() {
    for (modes, rates) in SOFTENING {
        let system = ColdSystem {
            masses: &[1.0; 3],
            x_ts: &[0.0; 3],
            e_ts: HEIGHT,
            molecule: false,
            periodic: false,
        };
        let family =
            CrossoverFamily::new(&mut Across::new(modes), &system, COLD, ColdOptions::default)
                .expect("orbits");
        for (warmth, exact) in [1.25, 1.0, 0.87].into_iter().zip(rates) {
            let rate = family.over_energies(COLD / warmth).expect("rate");
            let miss = (rate.ln_kappa - exact).abs();
            let place = format!("{modes:?}, T/Tc {warmth}: {rate:?}, exact {exact}");
            assert!(miss <= rate.bar.total() && miss < 0.12, "{place}");
        }
    }
}

#[test]
fn the_smaller_bar_holds_with_the_larger_push() {
    let rate = |ln_kappa, continuation, zero_point_push| CrossoverRate {
        ln_kappa,
        bar: CrossoverBar {
            continuation,
            zero_point_push,
            ..CrossoverBar::default()
        },
        zero_point_push: 0.0,
        neighbours_plain: Some(ln_kappa),
    };
    let (fit, taken) = rate(1.0, 0.1, 0.1).beside(rate(1.2, 0.7, 0.0), false);
    assert!(!taken && fit.ln_kappa == 1.0);
    close(
        fit.bar.total(),
        0.6,
        1e-12,
        "the fit and twice the distance",
    );
    let (energies, taken) = rate(1.0, 0.1, 0.1).beside(rate(1.2, 0.3, 0.02), false);
    assert!(taken && energies.ln_kappa == 1.2);
    assert_eq!(energies.neighbours_plain, Some(1.0));
    close(energies.bar.total(), 0.4, 1e-12, "the larger push");
    let (fit, taken) = rate(1.0, 4.0, 0.1).beside(rate(4.0, 3.1, 0.0), false);
    assert!(!taken && fit == rate(1.0, 4.0, 0.1));
}

/// The integral over a lowered barrier has the push already, and only the distance
/// between its two estimates is left. It holds with a wide bar beside a wider one.
#[test]
fn a_lowered_barrier_has_the_push_in_its_rate() {
    let rate = |ln_kappa, continuation, zero_point_push| CrossoverRate {
        ln_kappa,
        bar: CrossoverBar {
            continuation,
            zero_point_push,
            ..CrossoverBar::default()
        },
        zero_point_push: 0.0,
        neighbours_plain: Some(ln_kappa),
    };
    for (own, other, total) in [
        (rate(5.9, 0.5, 3.5), rate(9.5, 1.0, 3.6), 1.1),
        (rate(5.9, 0.5, 3.6), rate(9.5, 1.0, 3.5), 1.1),
        (rate(5.9, 0.5, 3.5), rate(9.5, 4.0, 3.5), 4.0),
    ] {
        let (held, taken) = own.beside(other, true);
        assert!(taken && held.ln_kappa == 9.5, "{held:?}");
        assert_eq!(held.neighbours_plain, Some(5.9));
        close(held.bar.total(), total, 1e-12, "the integral");
    }
    let fit = rate(5.9, 0.5, 0.1);
    let (held, taken) = fit.beside(rate(6.0, 4.0, 0.1), true);
    assert!(!taken && held == fit, "{held:?}");
    let (held, taken) = fit.beside(rate(6.0, 2.0, 0.1), true);
    assert!(!taken);
    close(
        held.bar.total(),
        0.8,
        1e-12,
        "the fit and twice the distance",
    );
}

#[test]
fn only_a_large_fall_that_grows_is_fast() {
    // `c` of the Eckart barrier is steady.
    for (size, growth, is_fast) in [
        (40.0, 1.0, false),
        (40.0, 1.2, true),
        (20.0, 1.2, false),
        (31.0, 1.09, false),
    ] {
        let mut orbits = eckart(12.0, 0.4);
        for orbit in &mut orbits {
            let grown = if orbit.ratio > 1.3 { growth } else { 1.0 };
            orbit.action_gap = size * grown * (orbit.ratio - 1.0).powi(2) / orbit.ratio;
        }
        assert_eq!(family_of(orbits).falls_fast(), is_fast, "{size} {growth}");
    }
    let mut lost = eckart(40.0, 0.4);
    lost.remove(1);
    assert!(!family_of(lost).falls_fast());
}

fn family_of(orbits: Vec<OwnOrbit>) -> CrossoverFamily {
    let system = ColdSystem {
        masses: &[1.0; 3],
        x_ts: &[0.0; 3],
        e_ts: HEIGHT,
        molecule: false,
        periodic: false,
    };
    let mut surface = Across::new(SOFTENING[0].0);
    let found = CrossoverFamily::new(&mut surface, &system, COLD, ColdOptions::default);
    CrossoverFamily {
        orbits,
        ..found.expect("orbits")
    }
}

#[test]
fn colder_orbits_are_added_until_little_of_the_rate_lies_below_them() {
    let family = family_of(eckart(12.0, 0.4));
    let mut asked = vec![];
    let rate = family.over_colder_energies(1.8, -0.2, |ratio| {
        asked.push(ratio);
        Ok(of_eckart(12.0, 0.4, ratio))
    });
    let rate = rate.expect("rate");
    assert!(!asked.is_empty() && asked.len() <= 8, "{asked:?}");
    close(asked[0], 2.5, 1e-9, "the first colder orbit");
    assert_eq!(rate.orbits_at.len(), 4 + asked.len());
    assert!(rate.orbits_at.is_sorted(), "{:?}", rate.orbits_at);
    assert!(rate.below <= 0.05, "{}", rate.below);
    close(rate.bar.across, 0.2, 1e-12, "part across");
    assert_eq!(rate.bar.join, 0.0);

    // This one has other panels, and so other slices of the lowered barrier.
    let whole = |orbits: &[OwnOrbit]| {
        let (actions, _) = Actions::through(orbits).expect("steady");
        actions.ln_kappa(1.8, &rule()).expect("rate")
    };
    let all: Vec<_> = (rate.orbits_at.iter())
        .map(|ratio| of_eckart(12.0, 0.4, *ratio))
        .collect();
    close(
        rate.ln_kappa,
        whole(&all) - 0.2,
        1e-3,
        "integral over all orbits",
    );
}

#[test]
fn a_missing_orbit_ends_the_rate_and_is_named() {
    let refused = || Err(SiError::runtime("no path there"));
    let family = family_of(eckart(12.0, 0.4));
    let missing = family.over_colder_energies(1.8, 0.0, |_| refused());
    let missing = missing.expect_err("no rate over a gap");
    assert!(missing.missing);
    let reason = &missing.reason;
    assert!(
        reason.contains("2.500 was not found: no path there"),
        "{reason}"
    );

    // The second one of a row that needs more than one.
    let mut calls = 0;
    let second = family.over_colder_energies(2.5, 0.0, |ratio| {
        calls += 1;
        if calls == 2 {
            return refused();
        }
        Ok(of_eckart(12.0, 0.4, ratio))
    });
    assert!(calls == 2 && second.expect_err("no rate over a gap").missing);

    let mut orbits = eckart(12.0, 0.4);
    orbits.remove(2);
    let mut gap = family_of(orbits);
    gap.refused = vec![(1.6, "no path there".to_string())];
    let usual = gap.over_colder_energies(1.3, 0.0, |ratio| Ok(of_eckart(12.0, 0.4, ratio)));
    let usual = usual.expect_err("no rate over a gap");
    assert!(usual.missing && usual.reason.contains("1.600"), "{usual:?}");
}

#[test]
fn a_rate_from_below_the_last_colder_orbit_is_refused() {
    let family = family_of(eckart(4.0, 3.0));
    let mut calls = 0;
    let refusal = family.over_colder_energies(3.0, 0.0, |ratio| {
        calls += 1;
        Ok(of_eckart(4.0, 3.0, ratio))
    });
    let refusal = refusal.expect_err("too deep");
    assert_eq!(calls, 8);
    assert!(!refusal.missing && refusal.reason.contains("the last of the 8 colder ones"));
}

/// Next to the crossover the rate starts from the one of the four usual orbits.
#[test]
fn the_colder_rate_joins_the_one_of_the_usual_orbits() {
    let family = family_of(eckart(12.0, 0.4));
    let across = 0.3;
    let at = |ratio: f64| {
        let rate =
            family.over_colder_energies(ratio, across, |ratio| Ok(of_eckart(12.0, 0.4, ratio)));
        rate.expect("rate")
    };
    let (actions, _) = Actions::through(&family.orbits).expect("steady");
    let usual = |ratio: f64| actions.ln_kappa(ratio, &rule()).expect("rate");
    close(at(1.22).ln_kappa, usual(1.22), 1e-12, "where it starts");
    assert_eq!(at(1.22).bar.across, 0.0);
    let (middle, end) = (at(1.29), at(1.36));
    close(middle.bar.across, 0.15, 1e-9, "half of the part across");
    close(
        (middle.ln_kappa - usual(1.29)).abs(),
        middle.bar.join,
        1e-9,
        "half way",
    );
    close(end.bar.join, 0.0, 1e-12, "where it ends");
}
