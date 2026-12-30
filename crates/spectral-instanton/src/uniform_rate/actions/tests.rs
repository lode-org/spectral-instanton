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
    let orbit = |delta: f64| {
        let ratio = 1.0 + delta;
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
            slope: depth / action_gap - (1.0 + ratio) / (ratio * delta),
            h: 0.0,
            next_order: 0.0,
            next_order_here: 0.0,
            force_noise: None,
        }
    };
    FAMILY.map(orbit).to_vec()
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
    let mut steep = Actions::through(&eckart(20.0, 0.0)).expect("actions").0;
    steep.knots[1].across = 1.1 * steep.knots[1].depth;
    let refusal = steep.ln_kappa(0.9, &rule()).expect_err("no rate");
    assert!(refusal.to_string().contains("faster"), "{refusal}");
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
            let (both, _) = fit.beside(energies);
            assert!(held(&both), "{place}: {both:?}, exact {exact}");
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
    let (fit, taken) = rate(1.0, 0.1, 0.1).beside(rate(1.2, 0.7, 0.0));
    assert!(!taken && fit.ln_kappa == 1.0);
    close(
        fit.bar.total(),
        0.6,
        1e-12,
        "the fit and twice the distance",
    );
    let (energies, taken) = rate(1.0, 0.1, 0.1).beside(rate(1.2, 0.3, 0.02));
    assert!(taken && energies.ln_kappa == 1.2);
    assert_eq!(energies.neighbours_plain, Some(1.0));
    close(energies.bar.total(), 0.4, 1e-12, "the larger push");
}
