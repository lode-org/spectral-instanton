//! The estimated error of a rate against its true error.

use super::*;
use crate::error::DtnRefusal;
use crate::golden::golden_rule_rate_single_rung;
use crate::golden::tests::HarnessRng;

/// Rounding error of `ln k` in these tests.
const ROUNDING: f64 = 1e-11;

/// The true error of `ln k`, which its estimate has to cover, and the estimate.
fn covered(what: &str, got: &LobattoGoldenRate, exact: f64) -> [f64; 2] {
    let (gap, error) = ((got.log_rate - exact).abs(), got.error.total().unwrap());
    assert!(
        gap <= error + ROUNDING,
        "{what}: off by {gap:.3e}, with the estimate {:?}",
        got.error
    );
    [gap, error]
}

/// `bare` with one more mode of the frequency `omega` on both surfaces, turned by `angle`
/// into the first one, the seed of its path, and its exact `ln k`. The fluctuation factor
/// of that mode cancels its partition function, so the rate is the one of `bare`.
fn with_spectator(bare: &Wells, omega: f64, angle: f64) -> (Wells, LobattoGoldenSeed, f64) {
    let mut exact = bare.exact();
    exact.hop.push(0.0);
    let mut wells = bare.clone().with_mode([omega; 2], [0.0; 2]);
    wells.angle = angle;
    let seed = wells.seed(&exact, 0.0);
    (wells, seed, exact.log_rate)
}

/// One to three modes with random frequencies and centres and a random bias, and a start
/// beside the path. The draws of the inverted regime are left out.
fn random_wells(rng: &mut HarnessRng) -> Option<(Wells, LobattoGoldenSeed)> {
    let modes = 1 + (3.0 * rng.uni()) as usize;
    let mut draw = |a: f64, b: f64| (0..modes).map(|_| rng.range(a, b)).collect::<Vec<f64>>();
    let omega = draw(0.5, 3.0);
    let ratio = draw(0.8, 1.25);
    let centre = [draw(-2.0, -0.3), draw(0.3, 2.0)];
    let product = omega.iter().zip(ratio).map(|(w, r)| w * r).collect();
    let beta = 10.0_f64.powf(rng.range(0.0, 1.9));
    let wells = Wells {
        masses: vec![1.0; modes],
        omega: [omega, product],
        centre,
        epsilon: rng.range(-1.0, 1.0),
        ..Wells::new(1.0, 0.0, beta)
    };
    if !(wells.action(0.0)[1] > 0.0 && wells.action(beta)[1] < 0.0) {
        return None;
    }
    let mut seed = wells.seed(&wells.exact(), 0.0);
    for x in &mut seed.hop {
        *x += rng.range(-0.05, 0.05);
    }
    seed.tau *= rng.range(0.97, 1.0);
    Some((wells, seed))
}

#[test]
fn the_error_covers_a_sample_of_random_wells() {
    // Four draws are inverted. The solve of the path refuses the ones whose start lies
    // too far away. The error of the third mesh is that of its determinant.
    for (degree, extra_quad_nodes, dtn_degree, least) in
        [(8, 3, None, 440), (4, 0, None, 390), (8, 3, Some(3), 440)]
    {
        let options = LobattoGoldenOptions {
            degree,
            extra_quad_nodes,
            dtn_degree,
            ..Default::default()
        };
        let mut rng = HarnessRng(23);
        let (mut rates, mut ratios) = (0, Vec::new());
        for draw in 0..500 {
            let Some((wells, seed)) = random_wells(&mut rng) else {
                continue;
            };
            let got = match lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options) {
                Ok(got) => got,
                Err(SiError::Golden(_)) => continue,
                Err(error) => panic!("draw {draw}: {error}"),
            };
            rates += 1;
            let what = format!("degrees {degree} and {dtn_degree:?}, draw {draw}");
            let [gap, error] = covered(&what, &got, wells.exact().log_rate);
            if gap > 1e-9 {
                ratios.push(error / gap);
            }
        }
        assert!(rates >= least, "degree {degree}: {rates} rates");
        ratios.sort_by(f64::total_cmp);
        let median = ratios[ratios.len() / 2];
        assert!(median < 1.1, "degree {degree}: {ratios:?}");
    }
}

/// Rate of [`Wells::new`] on `elements` elements of degree 8 per panel, from the exact
/// path, and the closed form.
fn well_rate(
    [xi, epsilon, beta]: [f64; 3],
    elements: usize,
) -> (Result<LobattoGoldenRate, SiError>, Exact) {
    let wells = Wells::new(xi, epsilon, beta);
    let exact = wells.exact();
    let seed = wells.seed(&exact, 0.0);
    let options = LobattoGoldenOptions {
        elements_reactant: elements,
        elements_product: elements,
        // A coarse path lies far away from the exact one.
        max_iterations: 200,
        ..Default::default()
    };
    let got = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options);
    (got, exact)
}

#[test]
fn a_coarse_path_has_a_large_error_or_is_refused() {
    // The error comes from the curvature `S''` in the first case, and from the action in
    // the others.
    for (case, expected, action, ratio) in [
        ([10.0, 0.0, 40.0], 0.0795, 0.0, 1.1),
        ([3.0, 0.5, 100.0], 0.0353, 0.0332, 1.1),
        ([1.0, 0.5, 400.0], 0.2012, 0.2367, 1.6),
    ] {
        let (got, exact) = well_rate(case, 2);
        let got = got.unwrap();
        let [gap, error] = covered(&format!("{case:?}"), &got, exact.log_rate);
        assert_close("error of ln k", gap, expected, 1e-3);
        assert_close("action", got.orbit.action() - exact.action, action, 1e-3);
        assert!(error < ratio * gap, "{case:?}: {error} and {gap}");
    }
    // The first rate would be too large by a factor of 1.7, from `S''` alone. The action
    // of the second one is off by more than one. No finer path of the third one is found.
    for (case, expected) in [
        ([1.0, 0.0, 42.0], [false, true, false]),
        ([4.0, 1.0, 200.0], [true, false, false]),
        ([3.0, 0.0, 800.0], [true, true, true]),
    ] {
        let (refused, _) = well_rate(case, 2);
        let Err(SiError::Golden(GoldenRefusal::CoarsePath {
            error,
            curvature_change,
        })) = refused
        else {
            panic!("{case:?}: {refused:?}");
        };
        let reasons = [error >= 1.0, curvature_change > 0.25, error.is_infinite()];
        assert_eq!(reasons, expected, "{error} and {curvature_change}");
    }
    let (finer, exact) = well_rate([1.0, 0.0, 42.0], 4);
    let finer = finer.unwrap();
    let error = finer.error.total().unwrap();
    // The curvature `S''` is so small here that rounding moves the rate and its error by up to 1e-9.
    assert_close(
        "four elements",
        finer.log_rate,
        exact.log_rate,
        error + 1e-8,
    );
    assert!(error < 1e-4, "{error}");
}

#[test]
fn the_error_covers_the_rounding_of_a_mode_that_cancels_at_the_hop() {
    // Between a soft mode and one that is stiff in the inverted regime.
    let normal = Wells::new(1.0, 0.5, 4.0);
    let inverted = Wells::new(1.0, 20.0, 4.0);
    let rate = |bare: &Wells, omega: f64, angle: f64| {
        let (wells, seed, exact) = with_spectator(bare, omega, angle);
        let got = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &Default::default());
        (got, exact)
    };
    for angle in [0.0, 0.6] {
        let soft = [1e-1, 1e-2, 1e-3, 1e-4, 3e-5, 1e-5].map(|phase| (&normal, phase / normal.beta));
        let stiff = [2.0, 6.0, 8.0, 10.0].map(|omega| (&inverted, omega));
        for (bare, omega) in soft.into_iter().chain(stiff) {
            let (got, exact) = rate(bare, omega, angle);
            let what = format!("omega {omega:.1e} at {angle}");
            covered(&what, &got.unwrap(), exact);
        }
        for (bare, omega) in [(&normal, 1e-9), (&inverted, 60.0)] {
            let (refused, _) = rate(bare, omega, angle);
            assert!(
                matches!(
                    refused,
                    Err(SiError::Dtn(DtnRefusal::InertiaUnresolved { .. }))
                ),
                "omega {omega} at {angle}: {refused:?}"
            );
        }
    }
}

#[test]
fn the_bar_of_two_degrees_covers_the_rounding_at_the_hop() {
    // The rates of the two degrees can agree better than their rounding errors allow.
    let normal = Wells::new(1.0, 0.5, 4.0);
    let inverted = Wells::new(1.0, 20.0, 4.0);
    let soft = [1e-4, 2.5e-5, 1.25e-5, 5e-6].map(|omega| (&normal, omega));
    let stiff = [7.0, 8.0, 9.0, 10.0].map(|omega| (&inverted, omega));
    for angle in [0.0, 0.6] {
        for (bare, omega) in soft.into_iter().chain(stiff) {
            let (wells, seed, exact) = with_spectator(bare, omega, angle);
            let seed = GoldenSeed {
                hop: seed.hop,
                tau: seed.tau,
                coefficients: [Vec::new(), Vec::new()],
                reactant: seed.reactant,
            };
            let got = golden_rule_rate(&mut wells.pair(), &seed, &two_elements()).unwrap();
            let gap = (exact - got.log_rate).exp_m1().abs() * got.rate;
            assert!(
                gap <= got.bar,
                "omega {omega:.1e} at {angle}: off by {gap:.3e}, with the bar {:.3e}",
                got.bar
            );
        }
    }
}

#[test]
fn the_error_covers_anharmonic_surfaces() {
    let mesh = |elements: usize, degree: usize, extra_quad_nodes: usize| LobattoGoldenOptions {
        elements_reactant: elements,
        elements_product: elements,
        degree,
        extra_quad_nodes,
        ..Default::default()
    };
    type Solve<'a> = &'a dyn Fn(LobattoGoldenOptions) -> Result<LobattoGoldenRate, SiError>;
    let compare = |what: &str, solve: Solve<'_>| {
        let fine = solve(mesh(4, 12, 3)).unwrap().log_rate;
        for elements in [1, 2] {
            for degree in [3, 4, 6] {
                for extra in [0, 3] {
                    let what = format!("{what}, {elements} elements, {degree} and {extra}");
                    let got = solve(mesh(elements, degree, extra)).unwrap();
                    let [gap, error] = covered(&what, &got, fine);
                    assert!(
                        error < 10.0 * gap + 1e-9,
                        "{what}: {error:.2e} and {gap:.2e}"
                    );
                }
            }
        }
    };
    for (epsilon, seed) in [
        (0.0, predissociation_seed(2.3, 1.2)),
        (20.0, predissociation_seed(-1.5, 4.2)),
    ] {
        compare(&format!("wall at {epsilon}"), &|options| {
            let [well, wall] = predissociation(epsilon).map(surface_from);
            let mut pair = DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0)?;
            lobatto_golden_rule_rate(&mut pair, &seed, &options)
        });
    }
    compare("free molecule", &|options| {
        let options = LobattoGoldenOptions {
            free_cartesian: true,
            ..options
        };
        lobatto_golden_rule_rate(&mut triangle_pair(), &triangle_seed(), &options)
    });
}

#[test]
fn the_bar_of_a_single_rung_covers_a_chirped_basis_on_a_wall() {
    // The nodes of a chirped basis stand at other times than those of the cosine one. The
    // expansion of a harmonic surface is exact about any point and does not show the times.
    let [well, wall] = predissociation(0.0).map(surface_from);
    let mut pair = DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0).unwrap();
    let options = LobattoGoldenOptions {
        elements_reactant: 4,
        elements_product: 4,
        degree: 12,
        ..Default::default()
    };
    let seed = predissociation_seed(2.3, 1.2);
    let fine = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    let hop = fine.orbit.hop()[0];
    let ends = [
        fine.orbit.turning_reactant()[0],
        fine.orbit.turning_product()[0],
    ];
    for sigma in [1.0, 0.5] {
        for modes in [4, 8] {
            let seed = GoldenSeed {
                hop: vec![hop],
                tau: fine.orbit.tau(),
                coefficients: ends.map(|end| {
                    let mut series = vec![0.0; modes];
                    series[0] = end - hop;
                    series
                }),
                reactant: vec![0.0],
            };
            let options = GoldenOptions::new(modes, SegmentBasis::Chirped { sigma }).unwrap();
            let got = golden_rule_rate_single_rung(&mut pair, &seed, &options).unwrap();
            let gap = (fine.log_rate - got.log_rate).exp_m1().abs() * got.rate;
            assert!(
                gap <= got.bar && got.bar < 1.1 * gap,
                "sigma {sigma}, {modes} modes: off by {gap:.3e}, with the bar {:.3e}",
                got.bar
            );
        }
    }
}

#[test]
fn the_error_covers_a_stiffness_that_changes_along_the_path() {
    let ridge = |fraction: f64| 1.0 + 5.0 * (-((fraction - 0.5) / 0.2).powi(2)).exp();
    let solve = |elements: usize, dtn_degree: Option<usize>| {
        let options = LobattoGoldenOptions {
            elements_reactant: elements,
            elements_product: elements,
            dtn_degree,
            ..Default::default()
        };
        lobatto_golden_rule_rate(&mut channel(ridge), &channel_seed(), &options).unwrap()
    };
    let fine = solve(16, None).log_rate;
    for elements in [1, 2, 4] {
        for dtn_degree in [2, 3, 4] {
            let got = solve(elements, Some(dtn_degree));
            let (gap, error) = ((got.log_rate - fine).abs(), got.error.total().unwrap());
            // The Hessians between the nodes of the path are interpolated, so the estimate
            // is off by a little itself.
            assert!(
                gap < 1.01 * error && error < 1.05 * gap,
                "{elements} elements, degree {dtn_degree}: {error:.3e} and {gap:.3e}"
            );
        }
    }
}

#[test]
fn the_error_contains_the_coupling_at_the_hop() {
    // One element of degree 2 leaves the hop 8e-4 beside the one of the exact path. The
    // coupling is that of the closed form at the exact hop.
    let wells = Wells::new(1.0, 0.5, 4.0);
    let exact = wells.exact();
    let (at, seed) = (exact.hop[0], wells.seed(&exact, 0.0));
    let options = LobattoGoldenOptions {
        elements_reactant: 1,
        elements_product: 1,
        degree: 2,
        ..Default::default()
    };
    for (growth, expected) in [(0.0, 0.0013), (100.0, 0.1615), (-100.0, 0.1589)] {
        let field = move |hop: &[f64]| Ok(0.05 * (growth * (hop[0] - at)).exp());
        let mut pair = wells.pair().with_coupling_field(field);
        let got = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
        let [gap, error] = covered(&format!("growth {growth}"), &got, exact.log_rate);
        assert_close("error of ln k", gap, expected, 1e-3 * expected.max(0.1));
        assert!(error < 1.1 * gap, "growth {growth}: {error} and {gap}");
    }
}
