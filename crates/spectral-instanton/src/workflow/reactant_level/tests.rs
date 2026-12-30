use std::time::Instant;

use super::*;
use crate::workflow::crossover::Recommendation;
use crate::workflow::{refused, CouplingSummary};

fn row(bar: f64) -> RateRecord {
    let mut row = refused(60.0, SiError::runtime("none"), Instant::now());
    row.recommended = Some(Recommendation {
        formula: Formula::Plain,
        ln_kappa: 80.0,
        bar: Some(bar),
        reason: "both agree".to_string(),
        zero_point_push: 0.0,
        numerical: 0.0,
    });
    row
}

fn energies(shift: f64, threshold: f64, below: bool) -> Energies {
    let mut energies = Energies {
        mean: 0.0,
        spread: 1.0e-3,
        shift,
        rest: Default::default(),
        soft: 0.0,
        wave: 0.0,
        below,
        orbits_at: vec![],
        refusal: None,
    };
    energies.rest.threshold = threshold;
    energies.rest.orbits = 0.01;
    energies
}

fn applied(bar: f64, energies: Energies) -> RateRecord {
    with_path(bar, energies, false)
}

fn with_path(bar: f64, energies: Energies, path: bool) -> RateRecord {
    let mut row = row(bar);
    apply(&mut row, &mut LevelSummary::default(), energies, 0.0, path);
    row
}

#[test]
fn the_shift_and_its_bar_go_into_the_recommended_rate() {
    let row = applied(0.2, energies(-0.5, 0.1, false));
    let best = row.recommended.expect("rate");
    assert_eq!(
        (best.formula, best.ln_kappa),
        (Formula::FromReactantLevel, 79.5)
    );
    assert!((best.bar.expect("bar") - 0.31).abs() < 1.0e-15);
    assert!(best.reason.contains("plain rate by -0.50"));
    assert!(best.reason.ends_with("both agree"), "{}", best.reason);
    assert_eq!(row.warning, None);

    let untouched = applied(0.2, energies(0.0, 0.1, false));
    let best = untouched.recommended.expect("rate");
    assert_eq!((best.formula, best.ln_kappa), (Formula::Plain, 80.0));
}

#[test]
fn a_wide_threshold_part_warns_with_and_without_orbits_below_the_level() {
    let text = |row: RateRecord| row.warning.expect("warning");
    let wide = text(applied(0.2, energies(0.0, 0.3, false)));
    assert!(wide.contains("much of this rate") && wide.contains("0.30"));
    let below = text(applied(0.2, energies(0.0, 0.1, true)));
    assert!(below.contains("orbits lie below") && below.contains("0.10"));

    let mut other = row(0.2);
    other.warning = Some("a soft mode".to_string());
    apply(
        &mut other,
        &mut LevelSummary::default(),
        energies(0.0, 0.3, false),
        0.0,
        false,
    );
    assert!(text(other).starts_with("a soft mode. Also, much of"));
}

#[test]
fn a_known_path_leaves_the_levels_of_the_wells_out_of_the_warning() {
    let text = |row: RateRecord| row.warning.expect("warning");
    let known = text(with_path(0.2, energies(-0.5, 0.0, true), true));
    assert!(known.contains("orbits lie below") && known.contains("from the path"));
    assert!(!known.contains("can still raise"), "{known}");
    let soft = text(with_path(0.2, energies(-0.5, 0.4, true), true));
    assert!(soft.contains("soft") && soft.contains("0.40"), "{soft}");
    assert_eq!(
        with_path(0.2, energies(-0.5, 0.0, false), true).warning,
        None
    );
}

#[test]
fn a_cut_rate_has_no_first_order_but_its_size_in_the_bar() {
    let cut = |shift: f64| {
        let mut row = row(0.2);
        let mut first_order = anharmonic::AnharmonicSummary::default();
        first_order.correction = Some(-0.15);
        first_order.ln_kappa = Some(79.85);
        first_order.ln_kappa_bar = Some(0.1);
        row.anharmonic = Some(first_order);
        let mut summary = LevelSummary::default();
        apply(
            &mut row,
            &mut summary,
            energies(shift, 0.0, false),
            0.0,
            true,
        );
        let bar = row.recommended.expect("rate").bar.expect("bar");
        (row.anharmonic.expect("first order"), summary.bar, bar)
    };
    let (kept, part, bar) = cut(0.0);
    assert_eq!((kept.ln_kappa, kept.warning), (Some(79.85), None));
    assert_eq!(part.first_order, None);
    assert!((bar - 0.21).abs() < 1.0e-15);
    let (left, part, bar) = cut(-0.5);
    assert_eq!((left.ln_kappa, left.ln_kappa_bar), (None, None));
    let reason = left.warning.expect("reason");
    assert!(reason.contains("reactants"), "{reason}");
    assert_eq!(part.first_order, Some(0.15));
    assert!((bar - 0.36).abs() < 1.0e-15);
}

#[test]
fn a_rate_that_keeps_the_energies_below_the_level_says_so() {
    let cold = |ratio: f64, plain: Option<[f64; 2]>| {
        let mut row = row(0.2);
        row.uniform = Some(crate::workflow::crossover::UniformSummary {
            temperature_ratio: ratio,
            ..Default::default()
        });
        let mut summary = LevelSummary::default();
        leave(
            &mut row,
            &mut summary,
            plain,
            "it is integrated over the bend",
        );
        let best = row.recommended.expect("rate");
        assert_eq!((best.ln_kappa, best.bar), (80.0, Some(0.2)));
        assert_eq!(summary.shift, None);
        assert_eq!(
            summary.refusal.as_deref(),
            Some("it is integrated over the bend")
        );
        row.warning
    };
    let text = cold(0.2, Some([-1.6e-3, 1.0e-3])).expect("below the level");
    assert!(text.contains("not taken out of this rate: it is integrated over the bend"));
    assert!(text.contains("351 cm^-1 below that level"), "{text}");
    let text = cold(0.2, None).expect("nothing known");
    assert!(!text.contains("mean energy"), "{text}");
    assert_eq!(cold(0.9, Some([3.0e-3, 1.0e-3])), None);
    assert_eq!(cold(1.1, None), None);
}

#[test]
fn the_bar_of_the_level_goes_into_the_rate() {
    let level = |bar| Level::of_reactants(0.0, bar);
    assert!(known(level(1.0e-4), 60.0).is_ok());
    let reason = known(level(0.08), 60.0).expect_err("17558 cm^-1");
    assert!(
        reason.contains("17558 cm^-1") && reason.contains("separation_angstrom"),
        "{reason}"
    );

    let mut near = energies(0.0, 0.1, false);
    near.mean = 2.0e-3;
    let moved = near.if_level_moves(1.0e-4).expect("share");
    // The density over the share of a normal distribution two spreads above.
    assert!((0.005..0.007).contains(&moved), "{moved}");
    assert_eq!(near.if_level_moves(0.0).expect("exact"), 0.0);
    let mut row = row(0.2);
    apply(&mut row, &mut LevelSummary::default(), near, 0.05, false);
    let bar = row.recommended.expect("rate").bar.expect("bar");
    assert!((bar - 0.36).abs() < 1.0e-15);
}

#[test]
fn the_level_needs_the_uniform_rate_and_no_other_source() {
    let refusal = |top: &str, pes: &str, rest: &str| {
        let config: WorkflowConfig = toml::from_str(&format!(
            "temperatures = [60.0]\n{top}\n[system]\nname = \"level\"\n[pes]\n{pes}\n{rest}"
        ))
        .expect("config");
        validate(&config).err().map(|error| error.to_string())
    };
    let cbe = "kind = \"cbe\"\nlibrary = \"libcbe.so\"";
    let eckart = "kind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = 300.0";
    let level = "reactant_level_hartree = 0.01";
    assert_eq!(refusal(level, cbe, ""), None);
    for (top, pes, rest, reason) in [
        ("reactant_level_hartree = nan", cbe, "", "finite energy"),
        (level, eckart, "", "no wells"),
        (
            "uniform = false\nreactant_level_hartree = 0.01",
            cbe,
            "",
            "needs uniform = true",
        ),
        (
            level,
            cbe,
            "[[rate_constant.reactants]]\nname = \"A\"\natoms = [0]",
            "leave reactant_level_hartree out",
        ),
    ] {
        let found = refusal(top, pes, rest).expect(reason);
        assert!(found.contains(reason), "{found}");
    }
}

#[test]
fn a_mode_that_turns_soft_beside_the_barrier_has_a_warning() {
    let mut open = energies(-0.3, 0.45, true);
    open.soft = 0.4;
    let row = with_path(0.9, open, true);
    let warning = row.warning.expect("a soft mode");
    assert!(
        warning.contains("turns soft beside the barrier"),
        "{warning}"
    );
    assert!(warning.contains("The bar has 0.40"), "{warning}");
}

#[test]
fn a_soft_mode_names_no_part_of_a_bar_that_is_missing() {
    let mut open = energies(-0.3, 0.45, true);
    open.soft = 0.4;
    let mut row = row(0.9);
    row.recommended.as_mut().expect("rate").bar = None;
    apply(&mut row, &mut LevelSummary::default(), open, 0.0, true);
    let warning = row.warning.expect("a soft mode");
    assert!(warning.ends_with("only a part of that"), "{warning}");
}

/// The rate moves on in the direction of the integral over the bend, and half of that is
/// in the bar.
#[test]
fn an_integrated_bend_moves_a_rate_of_slow_reactants() {
    let moved_by = |shift: f64, formula: Formula, wave: f64, soft: f64| {
        let mut row = crossover::tests::row(80.3 - shift, 80.3);
        row.recommended = Some(Recommendation {
            formula,
            ln_kappa: 80.3,
            bar: Some(0.2),
            reason: "the bend is integrated".to_string(),
            zero_point_push: 0.0,
            numerical: 0.0,
        });
        let mut open = energies(-0.5, 0.1 + soft, true);
        (open.wave, open.soft) = (wave, soft);
        let mut summary = LevelSummary::default();
        apply(&mut row, &mut summary, open, 0.0, true);
        let best = row.recommended.expect("rate");
        let added = summary.bend_shift.expect("a shift");
        assert_eq!(summary.shift, Some(-0.5));
        assert!((best.ln_kappa - 79.8 - added).abs() < 1.0e-12, "{best:?}");
        let half = 0.5 * added.abs();
        let threshold = summary.bar.threshold.expect("threshold");
        assert!((threshold - 0.1 - soft - half).abs() < 1.0e-12);
        assert!((best.bar.expect("bar") - 0.31 - soft - half).abs() < 1.0e-12);
        (added, row.warning.expect("warning"))
    };
    let close = |found: f64, expected: f64| assert!((found - expected).abs() < 1.0e-12, "{found}");
    for formula in [Formula::BendIntegrated, Formula::UniformBendIntegrated] {
        for (shift, wave) in [(-0.3, 1.0), (-0.3, 0.5), (0.3, 0.5)] {
            let (added, warning) = moved_by(shift, formula, wave, 0.0);
            close(added, shift * wave);
            let named = format!("moves ln kappa by {added:.2}");
            assert!(
                warning.contains(&named) && warning.contains("empirical"),
                "{warning}"
            );
        }
    }
    // The harmonic rate diverges where the orbit splits.
    let far = |shift, wave| moved_by(shift, Formula::BendIntegrated, wave, 0.0).0;
    close(far(-2.0, 1.0), -SOFT_LOSS);
    close(far(-2.0, 0.5), -SOFT_LOSS);
    close(far(2.0, 1.0), SOFT_LOSS);
    // The plain rate, a rate without a path and one with a soft mode have none of it.
    close(moved_by(-0.3, Formula::Plain, 1.0, 0.0).0, 0.0);
    close(moved_by(-0.3, Formula::BendIntegrated, 0.0, 0.0).0, 0.0);
    close(moved_by(-0.3, Formula::BendIntegrated, 1.0, 0.4).0, 0.0);
}

/// The row keeps a small shift of an integral that did not move its rate.
#[test]
fn a_straightened_rate_gets_nothing_for_another_integral() {
    let mut row = crossover::tests::row(80.3, 80.2);
    row.straightening = Some(crate::workflow::StraighteningSummary {
        shift: Some(-0.5),
        ..Default::default()
    });
    row.recommended = Some(Recommendation {
        formula: Formula::BendIntegrated,
        ln_kappa: 79.8,
        bar: Some(0.7),
        reason: "the orbit straightens".to_string(),
        zero_point_push: 0.0,
        numerical: 0.0,
    });
    let mut open = energies(-0.5, 0.1, true);
    open.wave = 1.0;
    let mut summary = LevelSummary::default();
    apply(&mut row, &mut summary, open, 0.0, true);
    assert_eq!(summary.bend_shift, Some(0.0));
    let best = row.recommended.expect("rate");
    assert!((best.ln_kappa - 79.3).abs() < 1.0e-12, "{best:?}");
}

fn end(level_hartree: f64, free_rotations: f64) -> PathEnd {
    PathEnd {
        level_hartree,
        level_bar_hartree: 1.0e-4,
        free_rotations,
        well: false,
    }
}

fn checked(ends: Option<[PathEnd; 2]>, wave: Option<f64>) -> RateRecord {
    let mut row = row(0.2);
    row.uniform = Some(crate::workflow::crossover::UniformSummary {
        temperature_ratio: 0.3,
        ..Default::default()
    });
    row.resonance = Some(crate::workflow::ResonanceSummary {
        ends,
        wave,
        ..Default::default()
    });
    row
}

fn molecule(top: &str) -> WorkflowConfig {
    toml::from_str(&format!(
        "temperatures = [60.0]\n{top}\n[system]\nname = \"level\"\nmolecule = true\n[pes]\n\
         kind = \"cbe\"\nlibrary = \"libcbe.so\""
    ))
    .expect("config")
}

#[test]
fn the_higher_side_is_the_level_unless_the_reactants_are_as_high() {
    let ends = Some([end(0.010, 0.0), end(0.012, 1.5)]);
    let found = |known: Option<f64>, ends| {
        let known = known.map(|energy| Level::of_reactants(energy, 2.0e-4));
        let level = highest(known, &[checked(ends, None)])?;
        Some((level.energy, level.bar, level.free_rotations))
    };
    let of_path = Some((0.012, 1.0e-4, Some(1.5)));
    assert_eq!(found(None, ends), of_path);
    assert_eq!(found(Some(0.010), ends), of_path);
    // Within what both are known to, and above.
    for known in [0.0118, 0.013] {
        assert_eq!(found(Some(known), ends), Some((known, 2.0e-4, None)));
    }
    assert_eq!(found(Some(0.010), None), Some((0.010, 2.0e-4, None)));
    assert_eq!(found(None, None), None);
}

#[test]
fn a_bound_reactant_keeps_its_rate_and_a_higher_product_does_not() {
    let well = |level_hartree| PathEnd {
        well: true,
        ..end(level_hartree, 0.0)
    };
    let rows = [checked(Some([well(0.010), well(0.012)]), None)];
    let found = |known: Option<(f64, bool)>| {
        let known = known.map(|(energy, bound)| Level {
            bound,
            ..Level::of_reactants(energy, 0.0)
        });
        highest(known, &rows).map(|level| (level.energy, level.bound))
    };
    assert_eq!(found(None), Some((0.012, true)));
    assert_eq!(found(Some((0.010, true))), Some((0.012, false)));
    assert_eq!(found(Some((0.012, true))), None);
    assert_eq!(found(Some((0.010, false))), Some((0.012, false)));
    assert_eq!(found(Some((0.013, false))), Some((0.013, false)));
}

#[test]
fn the_end_of_the_reactants_does_not_count_against_their_known_level() {
    let known = Level::of_reactants(0.010, 1.0e-5);
    let found = |ends: [f64; 2], side: Option<usize>, known: Option<Level>| {
        let mut row = checked(Some(ends.map(|level| end(level, 0.5))), None);
        row.resonance.as_mut().expect("ends").reactant_end = side;
        highest(known, &[row]).expect("a level").energy
    };
    // The path stops above the separate reactants, and the products are lower.
    assert_eq!(found([0.0102, 0.002], Some(0), Some(known)), 0.010);
    assert_eq!(found([0.002, 0.0102], Some(1), Some(known)), 0.010);
    // The products are higher, whichever end is nearer to the known level.
    assert_eq!(found([0.0102, 0.0115], Some(0), Some(known)), 0.0115);
    assert_eq!(found([0.007, 0.0105], Some(0), Some(known)), 0.0105);
    assert_eq!(found([0.0120, 0.0105], Some(0), Some(known)), 0.0105);
    // Nobody knows which end it is, or how high the separate reactants are.
    assert_eq!(found([0.0102, 0.002], None, Some(known)), 0.0102);
    assert_eq!(found([0.0102, 0.002], Some(0), None), 0.0102);
}

#[test]
fn the_reactants_are_on_the_side_where_they_are_apart() {
    let mut config = molecule("");
    let far = |gap: f64| vec![0.0, 0.0, 0.0, gap, 0.0, 0.0, gap + 2.0, 0.0, 0.0];
    let side = |config: &WorkflowConfig, one: f64, other: f64| {
        crate::workflow::resonance::reactant_end(config, &[far(one), far(other)])
    };
    assert_eq!(side(&config, 9.0, 1.4), None);
    config.rate_constant = Some(
        toml::from_str(
            "[[reactants]]\nname = \"A\"\natoms = [0]\n[[reactants]]\nname = \"BC\"\natoms = [2, 1]",
        )
        .expect("two reactants"),
    );
    assert_eq!(side(&config, 9.0, 1.4), Some(0));
    assert_eq!(side(&config, 1.4, 9.0), Some(1));
    // Equally far apart.
    assert_eq!(side(&config, 5.0, 5.0), None);
    assert_eq!(side(&config, 5.0, 5.5), None);
}

#[test]
fn two_ends_within_their_bars_share_one_level() {
    let found = |apart: f64, [lower, upper]: [bool; 2]| {
        let lower = PathEnd {
            level_bar_hartree: 3.0e-4,
            well: lower,
            ..end(0.010, 0.5)
        };
        let upper = PathEnd {
            well: upper,
            ..end(0.010 + apart, 1.5)
        };
        let level = highest(None, &[checked(Some([lower, upper]), None)]).expect("two ends");
        assert_eq!(level.energy, upper.level_hartree);
        (level.bar, level.free_rotations, level.bound)
    };
    // A well refuses the cut only where the other end cannot be the higher one.
    for (wells, bound) in [
        ([false, true], false),
        ([true, false], false),
        ([true, true], true),
    ] {
        assert_eq!(found(3.0e-4, wells), (3.0e-4, Some(0.5), bound));
    }
    assert_eq!(found(5.0e-4, [false, true]), (1.0e-4, Some(1.5), true));
    assert_eq!(found(5.0e-4, [true, false]), (1.0e-4, Some(1.5), false));
}

#[test]
fn a_level_at_an_end_of_the_path_has_the_wave_there_in_the_bar() {
    let cut = |shift: f64, wave: Option<f64>| {
        let mut row = checked(None, wave);
        let mut summary = LevelSummary {
            from_path: true,
            ..Default::default()
        };
        apply(
            &mut row,
            &mut summary,
            energies(shift, 0.7, true),
            0.0,
            false,
        );
        let bar = row
            .recommended
            .as_ref()
            .and_then(|best| best.bar)
            .expect("bar");
        let part = summary.bar.threshold.expect("part");
        assert!((bar - 0.21 - part).abs() < 1.0e-15);
        (part, row)
    };
    for (shift, wave, part) in [
        (-2.0, Some(0.2), 0.45),
        (-2.0, Some(-0.6), 0.6),
        (-2.0, None, 0.7),
        (-0.01, Some(0.2), 0.09),
        (0.0, Some(0.2), 0.0),
    ] {
        let found = cut(shift, wave).0;
        assert!((found - part).abs() < 1.0e-12, "{shift} {wave:?} {found}");
    }
    let warning = cut(-2.0, Some(0.2)).1.warning.expect("a sentence");
    assert!(
        warning.contains("higher side") && warning.contains("-2.00"),
        "{warning}"
    );
    assert_eq!(cut(0.0, Some(0.2)).1.warning, None);
}

#[test]
fn a_rate_that_keeps_energies_below_the_higher_side_has_them_in_the_bar() {
    let mut row = checked(None, None);
    let mut summary = LevelSummary {
        from_path: true,
        ..Default::default()
    };
    leave(
        &mut row,
        &mut summary,
        Some([0.0, 1.0e-3]),
        "it has no energies",
    );
    let best = row.recommended.expect("rate");
    assert_eq!(best.ln_kappa, 80.0);
    assert!((best.bar.expect("bar") - 0.2 - 2.0_f64.ln()).abs() < 1.0e-12);
    let warning = row.warning.expect("a sentence");
    assert!(warning.contains("the bar has 0.69"), "{warning}");
}

#[test]
fn a_row_says_that_the_other_side_was_not_looked_at() {
    let text = |top: &str, known: bool, row: RateRecord| {
        let mut rows = [row];
        name_unknown_side(&molecule(top), known, &mut rows);
        rows[0].warning.take()
    };
    let mut plain = checked(None, None);
    plain.resonance = None;
    let found = text("bend_integral = false", false, plain.clone()).expect("a sentence");
    assert!(
        found.contains("one side lies higher") && found.contains("bend_integral = true follows"),
        "{found}"
    );
    let found = text("bend_integral = true", true, plain.clone()).expect("a sentence");
    assert!(
        found.contains("products lie higher") && found.contains("from a saddle with a degenerate"),
        "{found}"
    );
    let mut lost = checked(None, None);
    lost.resonance.as_mut().expect("a check").refusal = Some("no end".to_string());
    let found = text("bend_integral = true", false, lost).expect("a sentence");
    assert!(
        found.contains("was refused: no end") && found.contains("curved was not looked at either"),
        "{found}"
    );
    let mut half = checked(Some([end(0.0, 0.0), end(0.0, 0.0)]), None);
    half.resonance.as_mut().expect("a check").refusal = Some("no states".to_string());
    let found = text("bend_integral = true", false, half.clone()).expect("a sentence");
    assert!(
        found.starts_with("how strongly") && found.contains("was refused: no states"),
        "{found}"
    );

    let coupled = |mut row: RateRecord| {
        row.path_coupling = Some(CouplingSummary {
            first_order: Some(-0.05),
            ..Default::default()
        });
        row
    };
    let found = text("", false, coupled(plain.clone())).expect("a sentence");
    assert!(
        found.contains("was not looked at") && !found.contains("curved"),
        "{found}"
    );
    assert_eq!(text("bend_integral = true", false, coupled(half)), None);

    let known = checked(Some([end(0.0, 0.0), end(0.0, 0.0)]), None);
    assert_eq!(text("bend_integral = true", false, known), None);
    plain.uniform.as_mut().expect("a ratio").temperature_ratio = 1.1;
    assert_eq!(text("", false, plain), None);
}
