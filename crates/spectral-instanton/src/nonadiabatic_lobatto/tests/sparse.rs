//! Rates from few Hessians of the surfaces.

use super::starts::{bath, classical_seed};
use super::*;
use crate::golden::tests::HarnessRng;

const REFINEMENT: PathCurvatureOptions = PathCurvatureOptions {
    max_order: 16,
    tolerance: 1e-3,
    gradient_tolerance: 0.1,
};

/// Hessians at the hop of the seed, `scale` times as large.
fn at_the_hop<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    scale: f64,
) -> NearbyHessians {
    [0, 1].map(|surface| {
        let point = PathPoint {
            surface,
            coordinates: seed.hop.clone(),
        };
        let mut hessian = true_hessians(pair, &[point]).unwrap().remove(0).hessian;
        hessian.iter_mut().for_each(|value| *value *= scale);
        vec![PlacedHessian {
            fraction: 0.0,
            hessian,
        }]
    })
}

fn sparse<R: Pes, P: Pes>(
    pair: &mut DiabaticPair<R, P>,
    seed: &LobattoGoldenSeed,
    options: &LobattoGoldenOptions,
    nearby: &mut NearbyHessians,
) -> LobattoGoldenRate {
    let mut refused = RefusedPaths::default();
    let found = lobatto_golden_rule_sparse_rate(
        pair,
        seed,
        options,
        &REFINEMENT,
        nearby,
        1e-12,
        &mut refused,
        true,
        None,
    );
    found.unwrap()
}

/// The rate is `exact` within its error, which is below `largest`.
fn assert_within(what: &str, got: &LobattoGoldenRate, exact: f64, largest: f64) {
    let error = got.error.total().unwrap();
    assert!(error < largest, "{what}: {:?}", got.error);
    assert_close(what, got.log_rate, exact, error + 1e-9);
}

/// `beta` is that of 300, 120 and 100 K for a cutoff of 500 per cm. The model of the
/// Hessians starts beside the true ones.
#[test]
fn a_bath_has_its_exact_rate_from_ten_hessians() {
    let lambda = 27.98;
    for (bias, beta) in [
        (0.25, 2.398),
        (0.25, 5.995),
        (0.25, 7.194),
        (0.9, 2.398),
        (1.5, 2.398),
        (-1.5, 2.398),
    ] {
        let wells = bath(12, lambda, bias, beta);
        let seed = classical_seed(&wells, lambda);
        let exact = wells.exact().log_rate;
        for scale in [1.0, 1.2] {
            let mut pair = wells.pair();
            let mut nearby = at_the_hop(&mut pair, &seed, scale);
            let rate = sparse(&mut pair, &seed, &Default::default(), &mut nearby);
            let what = format!("bias {bias}, beta {beta}, scale {scale}");
            assert_within(&what, &rate, exact, 2e-3);
            assert_eq!(rate.calls.hessians, 10, "{what}");
            assert_eq!(nearby.each_ref().map(Vec::len), [5; 2], "{what}");
        }
    }
}

/// The path is too close to a surface without time to be resolved, and one beside it stands
/// for it.
#[test]
fn a_bath_without_a_barrier_has_its_exact_rate() {
    let (beta, lambda) = (0.09592, 699.5);
    for bias in [1.0 - 1e-6, 1.0 + 1e-6, -1.0 - 1e-6] {
        let wells = bath(12, lambda, bias, beta);
        let exact = wells.exact();
        let mut seed = classical_seed(&wells, lambda);
        for time in [seed.tau / beta, 0.5] {
            seed.tau = time * beta;
            let mut pair = wells.pair();
            let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
            let rate = sparse(&mut pair, &seed, &Default::default(), &mut nearby);
            let what = format!("bias {bias} from {time}");
            assert_within(&what, &rate, exact.log_rate, 5e-3);
            assert_close(&what, rate.orbit.action(), exact.action, 1e-7);
        }
    }
}

/// A wall behind a well, with the crossing before the well or behind it. The path of the
/// second one has more time than the period on the well, as in the inverted regime.
#[test]
fn anharmonic_surfaces_have_the_rate_of_all_hessians() {
    for (epsilon, seed, inverted) in [
        (0.0, predissociation_seed(2.3, 1.2), false),
        (20.0, predissociation_seed(-1.5, 4.2), true),
    ] {
        let [well, wall] = predissociation(epsilon).map(surface_from);
        let mut pair = DiabaticPair::new(well, wall, 0.01, 1.0, vec![1.0], 3.0).unwrap();
        let options = LobattoGoldenOptions::default();
        let full = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
        assert_eq!(full.orbit.tau() > 3.0, inverted);
        let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
        let rate = sparse(&mut pair, &seed, &options, &mut nearby);
        let what = format!("epsilon {epsilon}");
        assert_within(&what, &rate, full.log_rate, 2e-3);
        assert_close(&what, rate.orbit.tau(), full.orbit.tau(), 1e-7);
        assert!(rate.calls.hessians <= 18, "{what}: {:?}", rate.calls);
    }
}

#[test]
fn a_free_molecule_has_the_rate_of_all_hessians() {
    let (seed, options) = (triangle_seed(), free_molecule());
    let mut pair = triangle_pair();
    let full = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
    let rate = sparse(&mut pair, &seed, &options, &mut nearby);
    assert_within("ln k", &rate, full.log_rate, 2e-3);
    assert!(rate.calls.hessians <= 18, "{:?}", rate.calls);

    // The next temperature starts from the Hessians along this path.
    let masses = pair.masses.clone();
    let (reactant, product) = (pair.reactant, pair.product);
    let mut colder = DiabaticPair::new(reactant, product, 0.02, 1.0, masses, 5.0).unwrap();
    let full = lobatto_golden_rule_rate(&mut colder, &seed, &options).unwrap();
    let rate = sparse(&mut colder, &seed, &options, &mut nearby);
    assert_within("ln k of the colder path", &rate, full.log_rate, 2e-3);
}

/// Wells at -1 and 1 that are mirror images, and a second mode that is stiffer on one side.
/// The gradients have an error of `error` that changes from one point to the next.
fn mirrored_wells(error: f64, beta: f64) -> DiabaticPair<impl Pes, impl Pes> {
    let [reactant, product] = [1.0, -1.0].map(|side| {
        surface_from(move |x: &[f64]| {
            let (q, y) = (side * x[0] + 1.0, x[1]);
            let k = 1.5 + 0.4 * x[0];
            let wrong = error * (1e8 * (x[0] + 0.7 * y)).sin();
            (
                q * q * (0.5 + 0.08 * q) + 0.5 * k * y * y,
                vec![
                    side * q * (1.0 + 0.24 * q) + 0.2 * y * y + wrong,
                    k * y - wrong,
                ],
                vec![1.0 + 0.48 * q, 0.4 * y, 0.4 * y, k],
            )
        })
    });
    DiabaticPair::new(reactant, product, 0.01, 1.0, vec![1.0; 2], beta).unwrap()
}

/// Between equal wells the action hardly depends on the split at low temperature. The force
/// that a search leaves then moves the path far along it, and the determinant has an error
/// of first order in this shift. The search ends as early as for an engine. A path that is
/// refused is one that the Hessians at every node do not save either.
#[test]
fn a_nearly_free_split_does_not_change_the_rate() {
    let mut curvatures = Vec::new();
    for beta in [4.0, 16.0, 20.0, 24.0, 28.0] {
        let exact = LobattoGoldenOptions {
            elements_reactant: 8,
            elements_product: 8,
            ..Default::default()
        };
        let early = LobattoGoldenOptions {
            newton_tolerance: 2e-4,
            ..exact.clone()
        };
        for start in [0.3, 0.45] {
            let seed = LobattoGoldenSeed {
                hop: vec![0.05, 0.1],
                tau: start * beta,
                reactant: vec![-1.0, 0.0],
                reactant_energy_override: None,
                turning_reactant: None,
                turning_product: None,
            };
            let mut pair = mirrored_wells(0.0, beta);
            let full = lobatto_golden_rule_rate(&mut pair, &seed, &exact).unwrap();
            let mut pair = mirrored_wells(3e-6, beta);
            let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
            let rate = lobatto_golden_rule_sparse_rate(
                &mut pair,
                &seed,
                &early,
                &REFINEMENT,
                &mut nearby,
                3e-6,
                &mut RefusedPaths::default(),
                true,
                None,
            );
            let what = format!("beta {beta} from {start}");
            curvatures.push(full.tau_curvature.abs());
            let rate = match rate {
                Err(SiError::Golden(GoldenRefusal::CoarsePath { .. })) if beta == 28.0 => {
                    let dense = lobatto_golden_rule_rate(&mut pair, &seed, &early);
                    assert!(dense.is_err(), "{what}: {dense:?}");
                    continue;
                }
                rate => rate.unwrap(),
            };
            let error = rate.error.total().unwrap();
            // The bar does not contain the errors of the gradients, which move the split by
            // more the smaller its curvature is.
            let gradients = 1e-3 + 4e-8 / full.tau_curvature.abs();
            assert_close(&what, rate.log_rate, full.log_rate, error + gradients);
            if beta < 28.0 {
                assert!(error < 2e-3, "{what}: {:?}", rate.error);
            }
        }
    }
    let [first, .., last] = curvatures[..] else {
        panic!("{curvatures:?}");
    };
    assert!(last < 1e-4 * first, "{curvatures:?}");
}

/// The search on a model of the Hessians goes on too, without another Hessian. Noise in the
/// gradients that is above the goal ends it and does not refuse the path.
#[test]
fn a_search_on_a_model_goes_on_to_the_goal() {
    let beta = 4.0;
    let seed = LobattoGoldenSeed {
        hop: vec![0.05, 0.1],
        tau: 0.45 * beta,
        reactant: vec![-1.0, 0.0],
        reactant_energy_override: None,
        turning_reactant: None,
        turning_product: None,
    };
    let rate = |noise: f64, newton_goal: Option<f64>| {
        let options = LobattoGoldenOptions {
            newton_tolerance: 1e-2,
            newton_goal,
            ..Default::default()
        };
        let mut pair = mirrored_wells(noise, beta);
        let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
        sparse(&mut pair, &seed, &options, &mut nearby)
    };
    let [accepted, tight] = [None, Some(1e-7)].map(|goal| rate(0.0, goal));
    assert!(accepted.orbit.residual() > 1e-7);
    assert!(
        tight.orbit.residual() <= 1e-7,
        "{:e}",
        tight.orbit.residual()
    );
    assert_eq!(tight.calls.hessians, accepted.calls.hessians);
    let [accepted, noisy] = [None, Some(1e-10)].map(|goal| rate(1e-6, goal));
    assert!(noisy.orbit.residual() > 1e-10);
    assert!(noisy.orbit.residual() <= accepted.orbit.residual());
    assert_close("ln k", noisy.log_rate, tight.log_rate, 1e-4);
}

/// A surface that fails once, in the first gradient after `hessians` Hessians.
struct FailsOnce<P> {
    surface: P,
    hessians: usize,
    failed: bool,
}

impl<P: Pes> Pes for FailsOnce<P> {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        self.surface.evaluate(xs, n_geom, n_dof, deriv)
    }

    fn try_evaluate(
        &mut self,
        xs: &[f64],
        n_geom: usize,
        n_dof: usize,
        deriv: u8,
    ) -> Result<PesDeriv, SiError> {
        if deriv >= 2 {
            self.hessians = self.hessians.saturating_sub(n_geom);
        } else if self.hessians == 0 && !self.failed {
            self.failed = true;
            return Err(SiError::runtime("no gradient"));
        }
        self.surface.try_evaluate(xs, n_geom, n_dof, deriv)
    }
}

/// The first path is too coarse for its estimate, and the search from it fails.
#[test]
fn a_path_that_cannot_be_finished_has_hessians_at_every_node() {
    let beta = 20.0;
    let options = LobattoGoldenOptions {
        elements_reactant: 8,
        elements_product: 8,
        newton_tolerance: 1e-3,
        ..Default::default()
    };
    let seed = LobattoGoldenSeed {
        hop: vec![0.05, 0.1],
        tau: 0.3 * beta,
        reactant: vec![-1.0, 0.0],
        reactant_energy_override: None,
        turning_reactant: None,
        turning_product: None,
    };
    let mut pair = mirrored_wells(0.0, beta);
    let full = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    // One Hessian at the hop, and five and three along the first path.
    let reactant = FailsOnce {
        surface: pair.reactant,
        hessians: 9,
        failed: false,
    };
    let masses = vec![1.0; 2];
    let mut pair = DiabaticPair::new(reactant, pair.product, 0.01, 1.0, masses, beta).unwrap();
    let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
    let rate = sparse(&mut pair, &seed, &options, &mut nearby);
    assert!(pair.reactant.failed);
    assert_eq!(rate.hessian_source, [HessianSource::Surface; 2]);
    assert_close("ln k", rate.log_rate, full.log_rate, 1e-9);
}

#[test]
fn hessians_that_do_not_converge_are_taken_at_every_node() {
    let ridge = |fraction: f64| 4.0 + 60.0 * (-((fraction - 0.5) / 0.03).powi(2)).exp();
    let options = LobattoGoldenOptions {
        elements_reactant: 12,
        elements_product: 12,
        ..Default::default()
    };
    let (mut pair, seed) = (channel(ridge), channel_seed());
    let full = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    let mut nearby = at_the_hop(&mut pair, &seed, 1.0);
    let rate = sparse(&mut pair, &seed, &options, &mut nearby);
    assert_eq!(rate.hessian_source, [HessianSource::Surface; 2]);
    assert_close("ln k", rate.log_rate, full.log_rate, 1e-9);
    assert!(rate.calls.hessians > 34, "{:?}", rate.calls);
}

/// The second mode is stiffer on one side of the hop and as much softer on the other. The
/// first three points on each side do not see it, and the next two cancel in `ln k`.
#[test]
fn changes_that_cancel_count_as_an_error() {
    let turning = 1.0 - 1.0 / 1.0_f64.cosh();
    let [reactant, product] = [-1.0, 1.0].map(|centre| {
        surface_from(move |x| {
            let away = x[0] - centre;
            let k = 4.0 + 0.5 * x[0].signum() * (2.0 * PI * x[0] / turning).sin().powi(2);
            let energy = 0.5 * (away * away + k * x[1] * x[1]);
            (energy, vec![away, k * x[1]], vec![1.0, 0.0, 0.0, k])
        })
    });
    let mut pair = DiabaticPair::new(reactant, product, 0.05, 1.0, vec![1.0; 2], 4.0).unwrap();
    let (seed, options) = (channel_seed(), LobattoGoldenOptions::default());
    let orbit = lobatto_golden_rule_orbit(&mut pair, &seed, &options).unwrap();
    let refinement = PathCurvatureOptions {
        tolerance: 1.0,
        ..PathCurvatureOptions::default()
    };
    let sampled = lobatto_golden_rule_path_rate(
        &mut pair,
        &orbit,
        &seed,
        &options,
        &refinement,
        &mut true_hessians,
    )
    .unwrap();
    let [.., coarse, fine] = &sampled.levels[..] else {
        panic!("a single order: {:?}", sampled.levels);
    };
    let change = (fine.log_rate.unwrap() - coarse.log_rate.unwrap()).abs();
    let error = sampled.rate.error.hessians.unwrap();
    assert!(error > 10.0 * change, "{error:.2e} and {change:.2e}");
}

/// Hessians of a free molecule show their noise in the rows of its rigid motions.
#[test]
fn the_noise_of_the_hessians_is_a_part_of_the_error() {
    let (seed, options) = (triangle_seed(), free_molecule());
    let mut pair = triangle_pair();
    let full = lobatto_golden_rule_rate(&mut pair, &seed, &options).unwrap();
    let mut rng = HarnessRng(7);
    let mut gaps = Vec::new();
    for _ in 0..20 {
        let mut noisy = |pair: &mut DiabaticPair<_, _>, points: &[PathPoint]| {
            let mut samples = true_hessians(pair, points)?;
            for sample in &mut samples {
                let d = sample.gradient.len();
                for a in 0..d {
                    for b in 0..=a {
                        let error = rng.range(-1e-3, 1e-3);
                        sample.hessian[a * d + b] += error;
                        if a != b {
                            sample.hessian[b * d + a] += error;
                        }
                    }
                }
            }
            Ok(samples)
        };
        let sampled = lobatto_golden_rule_path_rate(
            &mut pair,
            &full.orbit,
            &seed,
            &options,
            &REFINEMENT,
            &mut noisy,
        )
        .unwrap();
        let gap = (sampled.rate.log_rate - full.log_rate).abs();
        gaps.push(gap / sampled.rate.error.hessians.unwrap());
    }
    let covered = gaps.iter().filter(|&&gap| gap <= 1.0).count();
    assert!(covered >= 14, "{gaps:?}");
    assert!(gaps.iter().any(|&gap| gap > 0.1), "{gaps:?}");
}
