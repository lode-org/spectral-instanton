//! Predissociation golden-rule rate against an independent Whittaker referee.

use std::process::Command;

use spectral_instanton::{
    golden_rule_rate, DiabaticPair, GoldenOptions, GoldenRuleRate, GoldenSeed, Pes, PesDeriv,
    SegmentBasis,
};

struct Curve {
    epsilon: f64,
    product: bool,
}

impl Pes for Curve {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, _deriv: u8) -> PesDeriv {
        let mut energy = vec![0.0; n_geom];
        let mut gradient = vec![0.0; n_geom * n_dof];
        let mut hessian = vec![0.0; n_geom * n_dof * n_dof];
        for geom in 0..n_geom {
            let x = xs[geom * n_dof];
            if !self.product {
                energy[geom] = 0.5 * x * x;
                gradient[geom * n_dof] = x;
                hessian[geom * n_dof * n_dof] = 1.0;
            } else {
                let wall = (-0.4_f64 * (x - 5.0)).exp();
                energy[geom] = 2.0 * wall - self.epsilon;
                gradient[geom * n_dof] = -0.8 * wall;
                hessian[geom * n_dof * n_dof] = 0.32 * wall;
            }
        }
        PesDeriv {
            energy,
            gradient: Some(gradient),
            hessian: Some(hessian),
        }
    }
}

fn crossing(epsilon: f64) -> f64 {
    let mut x = if epsilon < 10.0 { 3.0 } else { -1.2 };
    for _ in 0..40 {
        let wall = (-0.4_f64 * (x - 5.0)).exp();
        let value = 0.5 * x * x - (2.0 * wall - epsilon);
        let slope = x + 0.8 * wall;
        let next = x - value / slope;
        if (next - x).abs() <= 1e-12 * (1.0 + x.abs()) {
            return next;
        }
        x = next;
    }
    panic!("crossing did not converge at epsilon {epsilon}");
}

fn project(modes: usize, path: impl Fn(f64) -> f64) -> Vec<f64> {
    let n = 2000usize;
    let mut coeff = vec![0.0; modes];
    for i in 0..n {
        let s = (i as f64 + 0.5) / n as f64;
        let y = path(s);
        for (mode, slot) in coeff.iter_mut().enumerate() {
            *slot += y * ((mode as f64 + 0.5) * std::f64::consts::PI * s).sin();
        }
    }
    for value in &mut coeff {
        *value *= 2.0 / n as f64;
    }
    coeff
}

fn predissociation_rate(epsilon: f64, basis: SegmentBasis) -> GoldenRuleRate {
    let beta = 3.0;
    let hop = crossing(epsilon);
    let slope0 = hop;
    let slope1 = -0.8 * (-0.4_f64 * (hop - 5.0)).exp();
    let tau0 = beta * slope1 / (slope1 - slope0);
    let modes = 10usize;
    let alpha0 = 0.5 * tau0;
    let reactant = project(modes, |s| {
        hop * (alpha0 * (1.0 - s)).cosh() / alpha0.cosh() - hop
    });
    let alpha1 = 0.5 * (beta - tau0).abs() * (0.32 * (-0.4_f64 * (hop - 5.0)).exp()).sqrt();
    let product = project(modes, |s| {
        -0.4 * (1.0 - (alpha1 * (1.0 - s)).cosh() / alpha1.cosh())
    });
    let seed = GoldenSeed {
        hop: vec![hop],
        tau: tau0,
        coefficients: [reactant, product],
        reactant: vec![0.0],
    };
    let mut pair = DiabaticPair::new(
        Curve {
            epsilon,
            product: false,
        },
        Curve {
            epsilon,
            product: true,
        },
        0.01,
        1.0,
        vec![1.0],
        beta,
    )
    .expect("pair");
    let options = GoldenOptions::new(modes, basis).expect("options");
    golden_rule_rate(&mut pair, &seed, &options).expect("anharmonic rate")
}

#[test]
fn predissociation_matches_the_whittaker_referee() {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden_rule_referee.py");
    let output = Command::new("python3")
        .arg(script)
        .output()
        .expect("python referee");
    assert!(
        output.status.success(),
        "referee failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let text = String::from_utf8(output.stdout).expect("referee utf8");
    let mut rows = Vec::new();
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() == Some("#") && parts.next() == Some("anharmonic") {
            let epsilon: f64 = parts.next().expect("epsilon").parse().expect("epsilon");
            let exact: f64 = parts.next().expect("rate").parse().expect("rate");
            let exact_bar: f64 = parts.next().expect("bar").parse().expect("bar");
            rows.push((epsilon, exact, exact_bar));
        }
    }
    assert_eq!(rows.len(), 2, "{text}");
    let lobatto = SegmentBasis::Lobatto {
        elements: 2,
        degree: 8,
    };
    let cases = rows
        .into_iter()
        .flat_map(|row| [SegmentBasis::Cosine, lobatto].map(|basis| (row, basis)));
    for ((epsilon, exact, exact_bar), basis) in cases {
        let got = predissociation_rate(epsilon, basis);
        let span = got.bar + exact_bar;
        let gap = (got.rate - exact).abs();
        let relative = gap / exact.abs();
        assert!(
            got.bar < 1.0e-3 * got.rate.abs(),
            "{basis:?}, epsilon {epsilon}: numerical bar {} beside rate {}",
            got.bar,
            got.rate
        );
        if epsilon == 0.0 {
            assert!(
                gap <= span,
                "{basis:?}: epsilon 0 sits outside the summed bars: instanton {} ± {} exact {} ± {}",
                got.rate,
                got.bar,
                exact,
                exact_bar
            );
        }
        // Separate from `span`. This is a regression gate, not the 0.1%
        // quoted for Fig. 7 of doi:10.1063/1.5137823.
        assert!(
            relative <= 1.0e-3,
            "{basis:?}, epsilon {epsilon}: semiclassical relative error {relative} instanton {} ± {} exact {} ± {} tau {} hop {:?}",
            got.rate, got.bar, exact, exact_bar, got.tau, got.hop
        );
    }
}
