//! Paths from the crossing point and the time of classical theory.

use super::*;

/// `modes` equal shares of the energy `lambda` between the wells, with frequencies from
/// `0.07` to `15` in units of a middle one, as in a discretized Debye bath.
pub(super) fn bath(modes: usize, lambda: f64, bias: f64, beta: f64) -> Wells {
    let omega: Vec<f64> = (0..modes)
        .map(|j| ((j as f64 + 0.5) * PI / (2 * modes) as f64).tan())
        .collect();
    let shift: Vec<f64> = omega
        .iter()
        .map(|omega| (0.5 * lambda / modes as f64).sqrt() / omega)
        .collect();
    Wells {
        masses: vec![1.0; modes],
        omega: [omega.clone(), omega],
        centre: [shift.iter().map(|x| -x).collect(), shift],
        epsilon: bias * lambda,
        beta,
        ..Wells::new(1.0, 0.0, 1.0)
    }
}

/// The lowest crossing point, and its time with the free energies of classical theory.
pub(super) fn classical_seed(wells: &Wells, lambda: f64) -> LobattoGoldenSeed {
    let split = 0.5 - 0.5 * wells.epsilon / lambda;
    LobattoGoldenSeed {
        hop: wells.centre[1]
            .iter()
            .map(|x| (2.0 * split - 1.0) * x)
            .collect(),
        tau: wells.beta * (1.0 - split),
        reactant: wells.centre[0].clone(),
        reactant_energy_override: None,
        turning_reactant: None,
        turning_product: None,
    }
}

fn solve(wells: &Wells, seed: &LobattoGoldenSeed, elements: usize) -> LobattoGoldenRate {
    let options = LobattoGoldenOptions {
        elements_reactant: elements,
        ..LobattoGoldenOptions::default()
    };
    lobatto_golden_rule_rate(&mut wells.pair(), seed, &options).unwrap()
}

#[test]
fn a_cold_bath_is_solved_from_the_classical_crossing() {
    // `beta` is that of 120, 100 and 50 K for a cutoff of 500 per cm, and `lambda` is
    // 40 kcal/mol. The last bath is in the inverted regime at 300 K.
    let lambda = 27.98;
    for (bias, beta, elements) in [
        (0.25, 5.995, 2),
        (0.25, 7.194, 2),
        (0.25, 14.388, 4),
        (1.5, 2.398, 2),
        (-1.5, 2.398, 2),
    ] {
        let wells = bath(12, lambda, bias, beta);
        let exact = wells.exact();
        let mut seed = classical_seed(&wells, lambda);
        let rate = solve(&wells, &seed, elements);
        let what = format!("bias {bias} at beta {beta}");
        let error = rate.error.total().unwrap();
        assert!(error < 2e-3, "{what}: {error:e}");
        assert_close(&what, rate.log_rate, exact.log_rate, error + 1e-9);
        assert_close(&what, rate.orbit.tau() / beta, exact.tau / beta, 1e-4);

        // The time of the seed does not matter.
        for time in [0.0, 0.05, 0.5, 1.0, 1.4] {
            seed.tau = time * beta;
            let again = solve(&wells, &seed, elements);
            assert_close(&what, again.log_rate, rate.log_rate, 1e-7);
        }
    }
}

/// `beta` is that of 300 K for a cutoff of 20 per cm. The path that has no time on the
/// product cannot be resolved beside the softest mode.
#[test]
fn a_soft_bath_far_in_the_inverted_regime_is_solved_from_any_time() {
    let (beta, lambda) = (0.09592, 699.5);
    for bias in [2.0, 3.0] {
        let wells = bath(12, lambda, bias, beta);
        let exact = wells.exact();
        let mut seed = classical_seed(&wells, lambda);
        for time in [seed.tau / beta, 0.0, 0.5, 1.0, 1.4] {
            seed.tau = time * beta;
            let rate = solve(&wells, &seed, 2);
            let what = format!("bias {bias} from {time}");
            let error = rate.error.total().unwrap();
            assert!(error < 1e-6, "{what}: {error:e}");
            assert_close(&what, rate.log_rate, exact.log_rate, error + 1e-9);
            assert_close(&what, rate.orbit.tau() / beta, exact.tau / beta, 1e-8);
        }
    }
}

/// `beta` is that of 40 K for a cutoff of 500 per cm. The first step of the search is so
/// long that the stiffest mode has no path at its end.
#[test]
fn a_cold_bath_far_in_the_inverted_regime_is_solved() {
    let (beta, lambda) = (17.985, 27.98);
    let wells = bath(12, lambda, 3.0, beta);
    let exact = wells.exact();
    let rate = solve(&wells, &classical_seed(&wells, lambda), 8);
    let error = rate.error.total().unwrap();
    assert!(error < 0.03, "{error:e}");
    assert_close("ln k", rate.log_rate, exact.log_rate, error);
    assert_close("time", rate.orbit.tau() / beta, exact.tau / beta, 1e-4);
}

/// The bath of the test before. The stiff modes move only close to the hop.
#[test]
fn short_elements_at_the_hop_resolve_a_cold_bath() {
    let (beta, lambda) = (17.985, 27.98);
    let wells = bath(12, lambda, 3.0, beta);
    let seed = classical_seed(&wells, lambda);
    let solve = |shares: Option<[Vec<f64>; 2]>, keep_coarse: bool| {
        let options = LobattoGoldenOptions {
            element_shares: shares,
            keep_coarse,
            ..LobattoGoldenOptions::default()
        };
        lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options)
    };

    let coarse = solve(None, true).unwrap();
    assert_eq!(coarse.error.total(), Some(f64::INFINITY));
    assert!(matches!(
        solve(None, false),
        Err(SiError::Golden(GoldenRefusal::CoarsePath { .. }))
    ));

    let on_samples = |keep_coarse: bool| {
        let options = LobattoGoldenOptions {
            keep_coarse,
            ..LobattoGoldenOptions::default()
        };
        lobatto_golden_rule_path_rate(
            &mut wells.pair(),
            &coarse.orbit,
            &seed,
            &options,
            &PathCurvatureOptions::default(),
            &mut true_hessians,
        )
    };
    let sampled = on_samples(true).unwrap().rate;
    assert_eq!(sampled.error.total(), Some(f64::INFINITY));
    assert_close("ln k", sampled.log_rate, coarse.log_rate, 1e-6);
    assert!(matches!(
        on_samples(false),
        Err(SiError::Golden(GoldenRefusal::CoarsePath { .. }))
    ));

    let finer = ElementLengths::of(&LobattoGoldenOptions::default()).finer(Some(&coarse.orbit));
    assert!(finer.count() <= 8, "{finer:?}");
    let rate = solve(Some(finer.shares()), false).unwrap();
    let error = rate.error.total().unwrap();
    assert!(error < 1e-3, "{error:e}");
    assert_close("ln k", rate.log_rate, wells.exact().log_rate, error + 1e-9);

    for shares in [vec![0.5, 0.4], vec![1.5, -0.5], vec![]] {
        let refused = solve(Some([shares, vec![1.0]]), true);
        assert!(matches!(refused, Err(SiError::Value(_))), "{refused:?}");
    }
}

/// Elements of one length are the same whether they are given by number or by length.
#[test]
fn equal_lengths_are_the_elements_of_their_number() {
    let wells = bath(6, 27.98, 0.25, 2.398);
    let seed = classical_seed(&wells, 27.98);
    let mut options = LobattoGoldenOptions {
        elements_reactant: 4,
        ..LobattoGoldenOptions::default()
    };
    let by_number = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options).unwrap();
    options.element_shares = Some([vec![0.25; 4], vec![0.5; 2]]);
    let by_length = lobatto_golden_rule_rate(&mut wells.pair(), &seed, &options).unwrap();
    assert_eq!(by_number.log_rate, by_length.log_rate);
}

#[test]
fn a_transition_without_a_barrier_has_a_rate() {
    for beta in [0.5, 2.398, 7.194] {
        for lambda in [5.0, 27.98] {
            // The path rests at the reactant minimum, where the action is zero.
            let wells = bath(6, lambda, 1.0, beta);
            let width: f64 = (0..6)
                .map(|j| {
                    let omega = wells.omega[0][j];
                    2.0 * omega.powi(3) * wells.centre[1][j].powi(2) / (0.5 * omega * beta).tanh()
                })
                .sum();
            let expected = 2.0 * wells.delta.ln() + 0.5 * (2.0 * PI / width).ln();
            for (seed, time) in [
                (classical_seed(&wells, lambda), 1.0),
                (classical_seed(&wells, 0.9 * lambda), 0.5),
            ] {
                let seed = LobattoGoldenSeed {
                    tau: time * beta,
                    ..seed
                };
                let rate = solve(&wells, &seed, 2);
                let what = format!("beta {beta}, lambda {lambda}, start {time}");
                let error = rate.error.total().unwrap();
                assert_close(&what, rate.log_rate, expected, error);
                assert_close(&what, rate.log_rate, expected, 3e-3);
                assert_close(&what, rate.orbit.action(), 0.0, 1e-9);
            }

            // With the surfaces the other way round, all of the time is on the product.
            let wells = bath(6, lambda, -1.0, beta);
            let rate = solve(&wells, &classical_seed(&wells, lambda), 2);
            let backward = expected - beta * lambda;
            assert_close("backward", rate.log_rate, backward, 3e-3 + 1e-9);
        }
    }
}

#[test]
fn the_rate_is_continuous_where_the_barrier_vanishes() {
    let (lambda, beta) = (27.98, 2.398);
    let rate = |bias: f64| {
        let wells = bath(6, lambda, bias, beta);
        solve(&wells, &classical_seed(&wells, lambda), 2).log_rate
    };
    let top = rate(1.0);
    for away in [1e-10, 1e-8, 1e-6, 1e-4] {
        for bias in [1.0 - away, 1.0 + away] {
            assert_close("ln k", rate(bias), top, 3e-3 + 40.0 * away);
        }
    }
}

/// The bath is that of `a_soft_bath_far_in_the_inverted_regime_is_solved_from_any_time`. The
/// path rests at one of the minima, or it is too close to that to be resolved.
#[test]
fn a_soft_bath_without_a_barrier_has_a_rate_from_any_time() {
    let (beta, lambda) = (0.09592, 699.5);
    for side in [1.0, -1.0] {
        for away in [0.0, 1e-10, -1e-8, 1e-8, -1e-6, 1e-6, -1e-4, 1e-4] {
            let bias = side * (1.0 + away);
            let wells = bath(12, lambda, bias, beta);
            // The closed form has no value at the stop itself.
            let beside = if away == 0.0 { 1e-10 } else { away };
            let exact = bath(12, lambda, side * (1.0 + beside), beta).exact();
            let mut seed = classical_seed(&wells, lambda);
            for time in [seed.tau / beta, 0.0, 0.5, 1.0, 1.4] {
                seed.tau = time * beta;
                let rate = solve(&wells, &seed, 2);
                let what = format!("bias {side} (1 + {away:e}) from {time}");
                let error = rate.error.total().unwrap();
                assert!(error < 5e-3, "{what}: {error:e}");
                assert_close(&what, rate.log_rate, exact.log_rate, error);
                assert_close(&what, rate.orbit.action(), exact.action, 1e-8);
            }
        }
    }
}

/// `S = c^2 / 2 - (tau - peak)^2 / 2`, without a path where `fails`.
struct Broken {
    peak: f64,
    fails: fn(f64) -> bool,
    tried: Vec<f64>,
}

impl DiscreteAction for Broken {
    type Samples = ();

    fn period(&self) -> f64 {
        1.0
    }

    fn hbar(&self) -> f64 {
        1.0
    }

    fn sample(&mut self, z: &[f64]) -> Result<(), SiError> {
        self.tried.push(z[1]);
        Ok(())
    }

    fn gradient(&self, z: &[f64], (): &()) -> ActionGradient {
        ActionGradient {
            action: 0.5 * (z[0].powi(2) - (z[1] - self.peak).powi(2)),
            gradient: vec![z[0], self.peak - z[1]],
            tau_magnitude: 1.0,
        }
    }

    fn hessian(&mut self, z: &[f64], (): &()) -> Result<PathHessian, SiError> {
        let stiffness = if (self.fails)(z[1]) { 0.0 } else { 1.0 };
        Ok(Array2::from_diag(&arr1(&[stiffness, -1.0])).into())
    }

    fn rigid_basis(&self, _: &[f64]) -> Result<Option<Array2<f64>>, SiError> {
        Ok(None)
    }
}

/// Splits that the search tries from `start`, and whether it finds the maximum.
fn tried(start: f64, peak: f64, fails: fn(f64) -> bool) -> (Vec<f64>, bool) {
    let mut action = Broken {
        peak,
        fails,
        tried: Vec::new(),
    };
    let options = NewtonOptions {
        tolerance: 1e-11,
        max_iterations: 60,
        min_split: 1e-4,
        whole_steps: false,
        trace: None,
    };
    let found = search_split(&mut action, &mut [0.0, start], false, &options).is_ok();
    (action.tried, found)
}

#[test]
fn a_split_without_a_path_sends_the_search_back_and_never_onto_a_stop() {
    // The stop itself has no path, and neither has the end of the first long step.
    let (_, found) = tried(1.5, 1.2, |x| (x - 1.0).abs() < 1e-3 || x > 1.4);
    assert!(found);

    // Nothing beyond the stop has a path.
    let (splits, found) = tried(0.5, 1.5, |x| x > 1.0);
    assert!(!found);
    assert!(splits.iter().any(|x| *x > 1.0));
    assert!(
        splits.iter().all(|x| (x - 1.0).abs() > 0.99e-4),
        "{splits:?}"
    );

    // A path between the stop and the split without one is not left behind.
    let (splits, found) = tried(1.5, 1.0 + 1.2e-4, |x| x > 1.0 + 1.1e-4);
    assert!(!found);
    assert!(splits.iter().all(|x| *x < 1.0 + 1.3e-4), "{splits:?}");
}

#[test]
fn a_path_beside_a_stop_is_kept_when_the_closer_one_fails() {
    // The maximum is too close to the stop. The path that stands for it would be at 1e-4,
    // closer than the one that the search starts from.
    for side in [1.0, -1.0] {
        let at = |distance: f64| if side > 0.0 { distance } else { 1.0 - distance };
        let (splits, found) = tried(at(1.3e-4), at(0.5e-4), |x| x.min(1.0 - x) < 1.2e-4);
        assert!(found, "{splits:?}");
        assert!(splits.iter().any(|x| x.min(1.0 - x) < 1.1e-4), "{splits:?}");
    }
}

#[test]
fn a_start_too_close_to_a_stop_is_moved_out() {
    // The start is farther from the stop than the smallest split, and no path relaxes there.
    for side in [1.0, -1.0] {
        let at = |distance: f64| if side > 0.0 { distance } else { 1.0 - distance };
        for start in [1.2e-4, 5e-4, 3e-3] {
            let (splits, found) = tried(at(start), at(0.3), |x| x.min(1.0 - x) < 5e-3);
            assert!(found, "{start:e}: {splits:?}");
        }
    }
}
