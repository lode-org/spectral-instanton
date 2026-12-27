//! Rates of the generalized dividing surface against exact rates and limits.

use super::super::*;
use super::{assert_close, other_units, BiasedHarmonic};

fn rate(
    model: &ZarotiadisDoubleHarmonic,
    delta: f64,
    opts: &GeneralizedLobattoOptions,
) -> GeneralizedNaRate {
    lobatto_generalized_na_rate(model, model.beta, delta, opts).unwrap()
}

/// Options for one position of the dividing surface.
fn at(x_alpha: f64) -> GeneralizedLobattoOptions {
    GeneralizedLobattoOptions {
        xa_grid: vec![x_alpha],
        refine_xa: false,
        ..Default::default()
    }
}

/// The couplings of Table I of the reference with its ring-polymer rates, which are 8 to
/// 10 % below the exact ones. The largest error of the paths with fluctuations inside the
/// bounds of the projections is 7.4 %, at a coupling of 1.5.
#[test]
fn rates_from_weak_to_strong_coupling() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, published) in [
        (1e-4, 1.77e-22),
        (1e-3, 1.77e-20),
        (1e-2, 1.77e-18),
        (0.1, 1.79e-16),
        (0.25, 1.16e-15),
        (0.5, 5.07e-15),
        (1.5, 1.16e-13),
        (3.0, 1.01e-11),
    ] {
        let found = rate(&model, delta, &GeneralizedLobattoOptions::default());
        let scattering = ExactScatteringOptions::default();
        let exact = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
        let what = format!("Delta = {delta}: {:e}", found.rate_zr);
        assert!(
            (found.rate_zr / exact - 1.0).abs() < 0.08,
            "{what}, exact {exact:e}"
        );
        assert!((found.rate_zr / published - 1.0).abs() < 0.05, "{what}");
        assert!(
            found.refused.is_empty() && found.neglected_fraction < LARGEST_GAP,
            "{what}"
        );
        assert!(found.residual < 2e-10, "{what}: {:e}", found.residual);
    }
}

/// Paths that never change the state have an amplitude without any factor of the coupling.
/// With it, the rate was 100 times the exact one in the first well at a coupling of 1e-4.
#[test]
fn weak_coupling_leaves_no_paths_on_one_state_in_the_rate() {
    for (x0, beta) in [(2.345, 6.0), (3.0, 5.0), (4.0, 3.0)] {
        let model = ZarotiadisDoubleHarmonic {
            x0,
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        for delta in [1e-10, 1e-6, 1e-4, 1e-3, 1e-2] {
            let found = rate(&model, delta, &GeneralizedLobattoOptions::default()).rate_zr;
            let scattering = ExactScatteringOptions::default();
            let exact = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
            assert!(
                (found / exact - 1.0).abs() < 0.2,
                "x0 = {x0}, beta = {beta}, Delta = {delta:e}: {found:e}, exact {exact:e}"
            );
        }
    }
}

/// The position of the surface depends on the coupling, and the error of the rate changes
/// slowly with both.
#[test]
fn rates_have_no_jump_between_neighbouring_couplings() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let panels = GeneralizedLobattoOptions::default();
    let beads = GeneralizedLobattoOptions {
        elems_per_panel: 40,
        degree: 1,
        ..panels.clone()
    };
    for opts in [panels, beads] {
        let ratios: Vec<f64> = (2..=9)
            .map(|i| {
                let delta = 0.5 * i as f64;
                let scattering = ExactScatteringOptions::default();
                let exact = exact_two_channel_scattering_rate(&model, delta, &scattering);
                rate(&model, delta, &opts).rate_zr / exact.unwrap()
            })
            .collect();
        let steps = ratios
            .windows(2)
            .map(|pair| (pair[1] / pair[0] - 1.0).abs());
        assert!(
            steps.fold(0.0, f64::max) < 0.04,
            "degree {}: {ratios:?}",
            opts.degree
        );
    }
}

/// Close to the coupling at which the barrier disappears. The exact rates have all energies,
/// because those below the asymptotes add a fifth to the scattering rate at a coupling of 6.
#[test]
fn rates_stay_smooth_up_to_a_low_barrier() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let opts = GeneralizedLobattoOptions::default();
    let [first, second] = [5.0, 5.01].map(|delta| rate(&model, delta, &opts).rate_zr);
    assert!((second / first - 1.0).abs() < 0.1, "{first:e} {second:e}");
    let mut margin = f64::INFINITY;
    for delta in [5.0, 5.5, 5.75, 6.0, 6.1] {
        let found = rate(&model, delta, &opts);
        let all_energies = ExactFluxSideOptions::default();
        let exact = exact_two_channel_flux_side_rate(&model, delta, &all_energies);
        let exact = exact.unwrap().rate_zr;
        let what = format!(
            "Delta = {delta}: {:e}, exact {exact:e}, margin {}",
            found.rate_zr, found.action_margin
        );
        assert!((found.rate_zr / exact - 1.0).abs() < 0.25, "{what}");
        assert!(
            (LEAST_DEPTH..margin).contains(&found.action_margin),
            "{what}"
        );
        margin = found.action_margin;
    }
}

/// The barrier is so low that the paths with nuclear flux are at its top. Their expansion
/// is more than 17 % too large, and no other position of the surface helps.
#[test]
fn a_barrier_that_is_too_low_is_refused() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [6.15, 6.25, 6.5, 7.0] {
        let opts = GeneralizedLobattoOptions::default();
        let error = lobatto_generalized_na_rate(&model, model.beta, delta, &opts).unwrap_err();
        let GeneralizedNaRefusal::NoMaximum { branches, .. } = &error else {
            panic!("Delta = {delta}: {error}");
        };
        for name in ["n0-0-n0-1", "n0-0-n0-0"] {
            let count = branches.iter().filter(|b| b.to_string() == name).count();
            assert_eq!(count, 1, "Delta = {delta}: {error}");
        }
    }
}

/// The rate and `c(0)` have no jump when the surface moves.
#[test]
fn values_are_continuous_in_the_position_of_the_surface() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [0.5, 3.0, 5.0] {
        let values: Vec<[f64; 2]> = (0..=20)
            .map(|i| {
                let found = rate(&model, delta, &at(0.05 * i as f64));
                [found.rate_zr, found.c0_total]
            })
            .collect();
        for (i, pair) in values.windows(2).enumerate() {
            for k in 0..2 {
                assert!(
                    (pair[1][k] / pair[0][k] - 1.0).abs() < 0.02,
                    "Delta = {delta}, x_alpha = {:.2}: {pair:?}",
                    0.05 * i as f64
                );
            }
        }
    }
}

/// The ratio of the two instanton rates goes to 1 with the coupling.
#[test]
fn rate_approaches_the_born_oppenheimer_instanton() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let [weak, middle, strong] = [1.5, 3.0, 5.0].map(|delta| {
        let found = rate(&model, delta, &GeneralizedLobattoOptions::default());
        found.rate_zr / bo_instanton_1d(&model, delta).unwrap()
    });
    assert!(weak < middle && middle < strong, "{weak} {middle} {strong}");
    assert!((strong - 1.0).abs() < 0.25, "{strong}");
}

/// A distant surface leaves only the electronic flux, which is the golden rule. The wells
/// do not end at their minima, which would change the rate at the low temperature. Without a
/// bias their correlation function does not decay there.
#[test]
fn a_distant_surface_gives_the_golden_rule() {
    for (beta, bias, error) in [(6.0, 0.0, 1e-5), (48.0, 8.0, 1e-4)] {
        let model = BiasedDoubleHarmonic {
            hbar: 1.0,
            mass: 1.0,
            omega: 1.0,
            x0: 4.0,
            bias,
        };
        let found = lobatto_generalized_na_rate(&model, beta, 1e-4, &at(10.0)).unwrap();
        let expected = biased_golden_rule_rate_zr(&model, beta, 1e-4);
        assert_close(
            found.rate_zr / expected,
            1.0,
            error,
            &format!("beta = {beta}"),
        );
        assert!(found.frac_ee > 0.999);
    }
}

/// The instanton of a biased reaction has most of its imaginary time on one side, and the
/// states cross at -2.8. The expected value is the golden rule of two harmonic wells.
#[test]
fn an_exothermic_reaction_has_its_golden_rule() {
    let model = BiasedHarmonic { bias: 22.4 };
    let found = lobatto_generalized_na_rate(&model, 6.0, 1e-4, &at(30.0)).unwrap();
    assert_close(found.rate_zr / 5.308_35e-11, 1.0, 0.02, "biased");
    let electronic = found
        .paths
        .iter()
        .filter(|p| p.branch.flux == [Flux::Electronic; 2]);
    for path in electronic {
        assert_close(path.tau / 6.0, 0.941_01, 1e-4, "imaginary time");
    }
}

#[test]
fn symmetry_leaves_the_rate_unchanged() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for (delta, x_alpha) in [(0.5, 0.25), (3.0, 0.35), (5.0, 0.6)] {
        let reduced = rate(&model, delta, &at(x_alpha));
        let opts = GeneralizedLobattoOptions {
            use_symmetry: false,
            ..at(x_alpha)
        };
        let all = rate(&model, delta, &opts);
        let what = format!("Delta = {delta}");
        assert_close(reduced.rate_zr / all.rate_zr, 1.0, 1e-9, &what);
        assert_close(reduced.c0_total / all.c0_total, 1.0, 1e-9, &what);
        for found in [&reduced, &all] {
            // The paths that a projection holds do not belong to the 36 branches.
            let branches = found
                .paths
                .iter()
                .filter(|p| !matches!(p.rate_zr, Err(NoRate::OneState | NoRate::Held)));
            assert_eq!(branches.map(|p| p.multiplicity).sum::<usize>(), 36);
            assert!(found.refused.is_empty());
        }
    }
    // One wrong branch would dominate the sum here.
    assert!((rate(&model, 5.0, &at(0.6)).rate_zr / 2.782_84e-8 - 1.0).abs() < 0.1);
}

#[test]
fn rate_does_not_depend_on_the_units() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [0.25, 3.0] {
        let expected = rate(&model, delta, &at(0.3));
        for (time, energy) in [(1e4, 1e-8), (1e-6, 1e12)] {
            let scaled = other_units(&model, time, energy);
            let found = rate(&scaled, delta * energy, &at(0.3));
            let what = format!("Delta = {delta}, time unit {time:e}");
            assert_close(time * found.rate_zr / expected.rate_zr, 1.0, 1e-9, &what);
            let c0 = time * time * found.c0_total;
            assert_close(c0 / expected.c0_total, 1.0, 1e-9, &what);
            assert_close(
                found.paths[0].tau / time,
                expected.paths[0].tau,
                1e-9,
                &what,
            );
        }
    }
}

/// The model with other guesses for its wells.
struct Nudged<'a>(&'a ZarotiadisDoubleHarmonic, f64);

impl GeneralizedNaModel for Nudged<'_> {
    fn v0_jet(&self, x: f64) -> (f64, f64, f64) {
        self.0.v0_jet(x)
    }

    fn v1_jet(&self, x: f64) -> (f64, f64, f64) {
        self.0.v1_jet(x)
    }

    fn mass(&self) -> f64 {
        self.0.mass
    }

    fn hbar(&self) -> f64 {
        self.0.hbar
    }

    fn x_reactant_guess(&self) -> f64 {
        self.0.x_reactant_guess() * (1.0 + self.1)
    }

    fn x_product_guess(&self) -> f64 {
        self.0.x_product_guess() * (1.0 + self.1)
    }

    fn is_symmetric(&self) -> bool {
        true
    }
}

#[test]
fn rounding_errors_of_the_first_path_do_not_change_the_rate() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let opts = GeneralizedLobattoOptions::default();
    for delta in [1e-4, 0.5, 3.0] {
        let expected = rate(&model, delta, &opts).rate_zr;
        for change in [-1e-14, 1e-14] {
            let nudged = Nudged(&model, change);
            let found = lobatto_generalized_na_rate(&nudged, model.beta, delta, &opts).unwrap();
            assert_close(
                found.rate_zr / expected,
                1.0,
                1e-9,
                &format!("Delta = {delta}"),
            );
        }
    }
}

/// `mesh_error` is the change from the last doubling, and the rate has a fraction of it.
#[test]
fn mesh_error_is_larger_than_the_error_of_the_rate() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [1e-3, 0.5, 5.0] {
        let found = rate(&model, delta, &GeneralizedLobattoOptions::default());
        let fine = GeneralizedLobattoOptions {
            elems_per_panel: 12,
            ..at(found.x_alpha_star)
        };
        let error = (found.rate_zr / rate(&model, delta, &fine).rate_zr - 1.0).abs();
        let estimate = found.mesh_error.unwrap();
        let what = format!("Delta = {delta}: error {error:e}, estimate {estimate:e}");
        assert!(
            estimate <= LARGEST_MESH_ERROR && error < 0.25 * estimate,
            "{what}"
        );
        assert_eq!(found.quad_nodes_per_instanton, 20 * found.elems_per_panel);
    }
}

/// The ring polymer goes to the rate of the panels with the square of its bead spacing.
#[test]
fn ring_polymer_converges_to_the_rate_of_the_panels() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    for delta in [1e-3, 0.5, 3.0] {
        let fine = GeneralizedLobattoOptions {
            elems_per_panel: 8,
            ..at(0.6)
        };
        let limit = rate(&model, delta, &fine).rate_zr;
        let [coarse, medium] = [160, 320].map(|beads| {
            let found = rpi_generalized_na_rate(&model, model.beta, delta, beads, Some(0.6));
            let found = found.unwrap();
            assert_eq!(
                (found.quad_nodes_per_instanton, found.mesh_error),
                (beads, None)
            );
            found.rate_zr / limit - 1.0
        });
        let what = format!("Delta = {delta}: {coarse:e} {medium:e}");
        assert!(
            medium.abs() < 2e-3 && (coarse / medium - 4.0).abs() < 0.2,
            "{what}"
        );
    }
}

/// Both discretizations look for the smallest `c(0)` with the cost of the distance from the
/// crossing, and they find nearly the same surface.
#[test]
fn ring_polymer_finds_the_surface_of_the_panels() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let half = 0.5 * (model.x_product_guess() - model.x_reactant_guess());
    let cost =
        |found: &GeneralizedNaRate| found.c0_total.ln() + SURFACE_COST * found.x_alpha_star / half;
    let beads = |x_alpha: Option<f64>| {
        rpi_generalized_na_rate(&model, model.beta, 0.01, 80, x_alpha).unwrap()
    };
    let found = beads(None);
    for step in [-0.01, 0.01] {
        let other = beads(Some(found.x_alpha_star + step));
        assert!(cost(&other) > cost(&found), "{step}");
    }
    let panels = rate(&model, 0.01, &GeneralizedLobattoOptions::default());
    assert_close(found.x_alpha_star, panels.x_alpha_star, 0.02, "x_alpha");
}

#[test]
fn the_rate_is_the_sum_over_its_paths() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let found = rate(&model, 1e-3, &GeneralizedLobattoOptions::default());
    let sum = |value: &dyn Fn(&BranchPath) -> f64| -> f64 {
        let paths = found.paths.iter();
        paths.map(|p| p.multiplicity as f64 * value(p)).sum()
    };
    let total = sum(&|p| p.rate_zr.unwrap_or(0.0));
    assert_close(total / found.rate_zr, 1.0, 1e-12, "rate");
    assert_close(sum(&|p| p.c0_zr) / found.c0_total, 1.0, 1e-12, "c(0)");
    let parts = found.rate_nn + found.rate_ne_en + found.rate_ee;
    assert_close(parts / found.rate_zr, 1.0, 1e-12, "parts");
    // Only the path on one state has no rate here.
    let loops = sum(&|p| if p.rate_zr.is_err() { p.c0_zr } else { 0.0 });
    assert!(loops > 0.0);
    assert_close(
        found.neglected_fraction,
        loops / found.c0_total,
        1e-9,
        "loops",
    );
}

/// At high temperature and weak coupling, the sum over the paths also has a minimum near
/// the crossing, where the rate is 2e5 times the exact one. At the larger coupling, the
/// smallest sum lies where a pair has no maximum, and that sum is no upper bound. In the
/// last case the pairs near the crossing have a maximum that is too close to the top of the
/// barrier.
#[test]
fn the_best_surface_is_found_at_high_temperature() {
    for (x0, beta, delta) in [(4.0, 3.0, 1e-4), (4.0, 2.0, 0.25), (5.0, 2.0, 0.25)] {
        let model = ZarotiadisDoubleHarmonic {
            x0,
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let found = rate(&model, delta, &GeneralizedLobattoOptions::default());
        let scattering = ExactScatteringOptions::default();
        let exact = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
        assert!(
            (found.rate_zr / exact - 1.0).abs() < 0.1,
            "x0 = {x0}, beta = {beta}: {:e}, exact {exact:e}",
            found.rate_zr
        );
        assert!(found.neglected_fraction < LARGEST_GAP);
    }
}

#[test]
fn the_error_names_the_pair_without_a_maximum() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let error = lobatto_generalized_na_rate(&model, model.beta, 6.0, &at(1.15)).unwrap_err();
    let GeneralizedNaRefusal::NoMaximum { branches, .. } = &error else {
        panic!("{error}");
    };
    assert!(branches.iter().any(|b| b.to_string() == "n0-0-n0-1"));
    let text = SiError::from(error).to_string();
    assert!(
        text.contains("no maximum in tau") && text.contains("n0-0-n0-1"),
        "{text}"
    );
}

#[test]
fn input_outside_its_range_is_an_error() {
    let model = ZarotiadisDoubleHarmonic::paper_default();
    let good = GeneralizedLobattoOptions::default;
    for opts in [
        GeneralizedLobattoOptions {
            elems_per_panel: 0,
            ..good()
        },
        GeneralizedLobattoOptions {
            degree: 0,
            ..good()
        },
        GeneralizedLobattoOptions {
            max_newton_iters: 0,
            ..good()
        },
        GeneralizedLobattoOptions {
            grad_tol: 0.0,
            ..good()
        },
        at(-0.1),
        at(f64::NAN),
        GeneralizedLobattoOptions {
            xa_grid: vec![0.2, 0.1],
            ..good()
        },
    ] {
        assert!(
            lobatto_generalized_na_rate(&model, 6.0, 0.5, &opts).is_err(),
            "{opts:?}"
        );
    }
    for (beta, delta) in [(0.0, 0.5), (-6.0, 0.5), (6.0, 0.0), (6.0, f64::NAN)] {
        assert!(lobatto_generalized_na_rate(&model, beta, delta, &good()).is_err());
    }
    for beads in [0, 4, 150] {
        assert!(rpi_generalized_na_rate(&model, 6.0, 0.5, beads, Some(0.3)).is_err());
    }
}

/// The rate was up to 1.44 times the exact one here. At the last coupling the rate of a distant
/// surface would be 0.55 times the exact one, although it does not depend on the position.
#[test]
fn the_rate_close_to_the_crossover_is_near_the_exact_one() {
    for (x0, beta, delta, distant) in [
        (1.8, 5.0, 1e-4, true),
        (2.345, 4.0, 1e-4, true),
        (2.345, 4.0, 0.35, true),
        (3.5, 3.0, 0.5, true),
        (2.0, 5.0, 0.5, false),
        (4.0, 3.0, 1.5, false),
    ] {
        let model = ZarotiadisDoubleHarmonic {
            x0,
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let opts = GeneralizedLobattoOptions::default();
        let rate = lobatto_generalized_na_rate(&model, beta, delta, &opts).unwrap();
        let scattering = ExactScatteringOptions::default();
        let exact = exact_two_channel_scattering_rate(&model, delta, &scattering).unwrap();
        let ratio = rate.rate_zr / exact;
        let what = format!("x0 = {x0}, beta = {beta}, Delta = {delta}");
        assert!((0.8..1.2).contains(&ratio), "{what}: {ratio}");
        assert_eq!(rate.frac_ee > 0.999, distant, "{what}");
    }
}

/// Harmonic wells without the nuclear flux. The path turns at `x0 (1 - 1 / cosh(beta / 4))`
/// behind the crossing, and minus the action is `2 x0^2 cosh(tau - beta / 2) / sinh(beta / 2)`
/// and a constant.
#[test]
fn energy_and_next_order_are_those_of_harmonic_wells() {
    let solve = |beta: f64| {
        let model = ZarotiadisDoubleHarmonic {
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let opts = GeneralizedLobattoOptions {
            xa_grid: vec![10.0],
            refine_xa: false,
            ..Default::default()
        };
        lobatto_generalized_na_rate(&model, beta, 1e-4, &opts)
    };
    for beta in [6.0, 8.0, 10.0] {
        let rate = solve(beta).unwrap();
        let energy = 16.0 / (0.25 * beta).cosh().powi(2);
        assert_close(rate.energy_ratio.unwrap(), energy, 1e-3, "energy ratio");
        let order = (0.5 * beta).sinh() / 256.0;
        assert_close(rate.next_order.unwrap(), order, 3e-3, "next order");
    }
    let Err(GeneralizedNaRefusal::TimeIntegral { next_order }) = solve(14.0) else {
        panic!("a rate at beta = 14");
    };
    assert_close(next_order, 7.0_f64.sinh() / 256.0, 3e-3, "next order");
}

/// With a bias of `e` quanta the path has no energy in the reactant well at low temperature,
/// and the next order is `-1 / (12 e)`, the one of Stirling's formula for the factorial in the
/// rate of harmonic wells. With `c = sqrt(e^2 + (l / sinh(beta / 2))^2)` and `l = 32` it is
/// `1 / (8 c) - 5 e^2 / (24 c^3)` at every temperature.
#[test]
fn a_strong_bias_leaves_a_small_next_order() {
    for beta in [6.0, 12.0, 40.0] {
        let bias = 22.4_f64;
        let opts = GeneralizedLobattoOptions::default();
        let model = BiasedHarmonic { bias };
        let rate = lobatto_generalized_na_rate(&model, beta, 1e-4, &opts).unwrap();
        let c = bias.hypot(32.0 / (0.5 * beta).sinh());
        let order = 1.0 / (8.0 * c) - 5.0 * bias * bias / (24.0 * c.powi(3));
        let found = rate.next_order.unwrap();
        assert!((found - order).abs() < 1e-3, "{beta}: {found} {order}");
        let ratios = [rate.energy_ratio, rate.product_energy_ratio].map(Option::unwrap);
        assert!(ratios[0] < 0.05, "{ratios:?}");
        assert_close(ratios[1] - ratios[0], 2.0 * bias, 1e-3, "energy");
    }
}

/// Close to the crossover one pair of flux operators has a flat maximum of the action. The
/// next order is -2.2 there, and the exact rate is 0.88 times this one.
#[test]
fn the_next_order_refuses_no_rate_close_to_the_crossover() {
    let model = ZarotiadisDoubleHarmonic {
        x0: 1.6,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let found = rate(&model, 0.5, &GeneralizedLobattoOptions::default());
    assert!(found.next_order.unwrap() < -LARGEST_NEXT_ORDER);
    assert!(found.action_margin < CLEAR_OF_CROSSOVER);
}

/// A path with one nuclear flux jumps to another one at a close time here. The differences
/// gave a next order of 1.1, and the rate is 1.11 times the exact one.
#[test]
fn the_next_order_is_unknown_where_the_path_jumps() {
    let model = ZarotiadisDoubleHarmonic {
        x0: 5.0,
        beta: 4.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let found = rate(&model, 5.0, &GeneralizedLobattoOptions::default());
    assert_eq!(found.next_order, None);
}

/// The integral over time can drop the branch that has the path of its pair, because its part
/// falls most slowly, and keep other branches of the pair.
#[test]
fn the_next_order_is_unknown_without_the_path_of_a_pair() {
    let model = ZarotiadisDoubleHarmonic {
        x0: 3.0,
        ..ZarotiadisDoubleHarmonic::paper_default()
    };
    let problem = Problem {
        system: Reduced::new(&model, model.beta, 5.0).unwrap(),
        mesh: Mesh::new(4, Element::new(6).unwrap()),
        max_newton_iters: 60,
        tolerance: 1e-10,
        ring_evaluations: Cell::new(0),
        coarse: Cell::new(false),
    };
    let rules = Rules::new().unwrap();
    let mut surface = Branches::new(&problem, Symmetry::Reflection, &rules).at(0.0);
    let total = |surface: &Surface| surface.sum(|p| p.rate.unwrap_or(0.0));
    assert!(next_order(&problem, &surface, total(&surface)).is_some());

    let with_path: Vec<Branch> = surface
        .paths
        .iter()
        .filter(|p| p.path.is_some() && p.rate.is_ok())
        .map(|p| p.branch)
        .collect();
    let rest =
        |own: &Branch| surface.known_share(|p| p.branch.flux == own.flux && p.branch != *own);
    let own = with_path
        .into_iter()
        .max_by(|a, b| rest(a).total_cmp(&rest(b)))
        .unwrap();
    assert!(rest(&own) > 0.1, "{}", rest(&own));
    for path in surface.paths.iter_mut().filter(|p| p.branch == own) {
        path.rate = Err(NoRate::NoMaximum);
    }
    assert_eq!(next_order(&problem, &surface, total(&surface)), None);
}

/// The main path is that of the pair of flux operators with the largest rate over all its
/// branches. With `beta = 5` the largest single branch belongs to another pair, whose path has
/// a ratio of 2.36. With `beta = 6` the pair also has a path that is held on the dividing
/// surface and has no rate, with a ratio of 1.18.
#[test]
fn the_energy_is_that_of_the_largest_pair_of_flux_operators() {
    for (beta, coupling, ratio) in [(5.0, 2.0, 2.152), (6.0, 3.0, 0.931)] {
        let model = ZarotiadisDoubleHarmonic {
            x0: 3.0,
            beta,
            ..ZarotiadisDoubleHarmonic::paper_default()
        };
        let found = rate(&model, coupling, &GeneralizedLobattoOptions::default());
        assert_close(found.energy_ratio.unwrap(), ratio, 5e-3, "energy ratio");
    }
}
