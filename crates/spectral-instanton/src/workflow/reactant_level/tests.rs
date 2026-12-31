use std::time::Instant;

use super::*;
use crate::workflow::crossover::Recommendation;
use crate::workflow::refused;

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
            None,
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
    let text = cold(1.1, None).expect("above the crossover too");
    assert!(text.contains("not taken out of this rate"), "{text}");
    assert_eq!(cold(1.6, None), None);
}

#[test]
fn the_bar_of_the_level_goes_into_the_rate() {
    let level = |bar| Level::of_reactants(0.0, bar);
    assert!(known(&level(1.0e-4), 60.0).is_ok());
    let reason = known(&level(0.08), 60.0).expect_err("17558 cm^-1");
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

fn end(level_hartree: f64, free_rotations: f64) -> PathEnd {
    PathEnd {
        level_hartree,
        level_bar_hartree: Some(1.0e-4),
        free_rotations,
        well: false,
        separate: true,
    }
}

fn sides(ends: [PathEnd; 2], reactant_end: Option<usize>) -> Option<Sides> {
    let ends = ends.each_ref().map(Level::of_end);
    Some(Sides { ends, reactant_end })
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
    let ends = sides([end(0.010, 0.0), end(0.012, 1.5)], None);
    let found = |known: Option<f64>, ends: &Option<Sides>| {
        let known = known.map(|energy| Level::of_reactants(energy, 2.0e-4));
        let level = highest(known, ends.clone())?;
        Some((level.energy, level.bar?, level.free_rotations))
    };
    let of_path = Some((0.012, 1.0e-4, Some(1.5)));
    assert_eq!(found(None, &ends), of_path);
    assert_eq!(found(Some(0.010), &ends), of_path);
    // Within what both are known to, and above.
    for known in [0.0118, 0.013] {
        assert_eq!(found(Some(known), &ends), Some((known, 2.0e-4, None)));
    }
    assert_eq!(found(Some(0.010), &None), Some((0.010, 2.0e-4, None)));
    assert_eq!(found(None, &None), None);
}

#[test]
fn a_bound_reactant_keeps_its_rate_and_a_higher_product_does_not() {
    let well = |level_hartree| PathEnd {
        well: true,
        ..end(level_hartree, 0.0)
    };
    let ends = sides([well(0.010), well(0.012)], None);
    let found = |known: Option<(f64, bool)>| {
        let known = known.map(|(energy, bound)| Level {
            bound,
            ..Level::of_reactants(energy, 0.0)
        });
        highest(known, ends.clone()).map(|level| (level.energy, level.bound))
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
    let found = |ends: [f64; 2], side: Option<usize>, known: Option<&Level>| {
        let ends = ends.map(|level| end(level, 0.5));
        highest(known.cloned(), sides(ends, side))
            .expect("a level")
            .energy
    };
    // The path stops above the separate reactants, and the products are lower.
    assert_eq!(found([0.0102, 0.002], Some(0), Some(&known)), 0.010);
    assert_eq!(found([0.002, 0.0102], Some(1), Some(&known)), 0.010);
    // The products are higher, whichever end is nearer to the known level.
    assert_eq!(found([0.0102, 0.0115], Some(0), Some(&known)), 0.0115);
    assert_eq!(found([0.007, 0.0105], Some(0), Some(&known)), 0.0105);
    assert_eq!(found([0.0120, 0.0105], Some(0), Some(&known)), 0.0105);
    // Nobody knows which end it is, or how high the separate reactants are.
    assert_eq!(found([0.0102, 0.002], None, Some(&known)), 0.0102);
    assert_eq!(found([0.0102, 0.002], Some(0), None), 0.0102);
}

/// An end that is neither two separate parts nor the minimum of a single molecule.
fn open(level_hartree: f64) -> PathEnd {
    PathEnd {
        level_bar_hartree: None,
        separate: false,
        well: true,
        ..end(level_hartree, 0.0)
    }
}

#[test]
fn an_end_of_an_unknown_level_leaves_the_level_unknown() {
    let found = |known: Option<f64>, ends: [PathEnd; 2]| {
        let known = known.map(|energy| Level::of_reactants(energy, 1.0e-5));
        let level = highest(known, sides(ends, None)).expect("a level");
        (level.energy, level.bar, level.of_products)
    };
    let (low, high) = (0.010, 0.012);
    // Free reactants of the lower end can lie higher than the other end.
    for ends in [
        [open(low), end(high, 1.5)],
        [end(low, 1.5), open(high)],
        [open(low), open(high)],
    ] {
        assert_eq!(found(None, ends), (high, None, false));
    }
    // Known reactants need no end of the path, unless the products lie higher.
    let known = |energy| (energy, Some(1.0e-5), false);
    assert_eq!(found(Some(0.013), [open(low), open(high)]), known(0.013));
    let ends = [open(low), end(high, 1.5)];
    assert_eq!(found(Some(0.011), ends), (high, Some(1.0e-4), true));
    let ends = [end(low, 1.5), open(high)];
    assert_eq!(found(Some(0.011), ends), (high, None, true));
}

#[test]
fn a_row_that_needs_an_unknown_level_is_not_ok() {
    let left = |bar: Option<f64>, ratio: f64, status: &'static str| {
        let mut row = checked(None, None);
        row.status = status;
        row.uniform.as_mut().expect("uniform").temperature_ratio = ratio;
        let mut summary = LevelSummary {
            level_bar_hartree: bar,
            from_path: true,
            ..Default::default()
        };
        let level = Level {
            bar,
            ..Level::of_end(&open(0.01))
        };
        let reason = known(&level, 200.0).expect_err("a level that is not known");
        leave(&mut row, &mut summary, None, None, &reason);
        (row.status, row.warning.unwrap_or_default())
    };
    for ratio in [0.3, 1.2] {
        let (status, warning) = left(None, ratio, "ok");
        assert_eq!(status, UNCERTAIN);
        for part in ["uncertain", "[rate_constant]", "reactant_level_hartree"] {
            assert!(warning.contains(part), "{part}: {warning}");
        }
        assert_eq!(left(None, ratio, "refused").0, "refused");
        // More than kT, as before.
        assert_eq!(left(Some(0.01), ratio, "ok").0, "ok");
    }
    // The part below the level is small there.
    assert_eq!(left(None, 1.6, "ok"), ("ok", String::new()));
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
            level_bar_hartree: Some(3.0e-4),
            well: lower,
            ..end(0.010, 0.5)
        };
        let upper = PathEnd {
            well: upper,
            ..end(0.010 + apart, 1.5)
        };
        let level = highest(None, sides([lower, upper], None)).expect("two ends");
        assert_eq!(level.energy, upper.level_hartree);
        (level.bar.expect("a bar"), level.free_rotations, level.bound)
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
        None,
        "it has no energies",
    );
    let best = row.recommended.expect("rate");
    assert_eq!(best.ln_kappa, 80.0);
    assert!((best.bar.expect("bar") - 0.2 - 2.0_f64.ln()).abs() < 1.0e-12);
    let warning = row.warning.expect("a sentence");
    assert!(warning.contains("the bar has 0.69"), "{warning}");
}

#[test]
fn a_row_says_what_was_not_looked_at() {
    let text = |known: bool, over_bend: bool, lost: Option<&str>, row: RateRecord| {
        let mut rows = [row];
        let walk = Walk {
            over_bend,
            ..Default::default()
        };
        name_unknown_side(&molecule(""), known, &walk, lost, &mut rows);
        rows[0].warning.take()
    };
    let mut plain = checked(None, None);
    plain.resonance = None;
    let found = text(false, false, None, plain.clone()).expect("a sentence");
    assert!(
        found.starts_with("how strongly") && found.contains("where bend_integral = true"),
        "{found}"
    );
    let found = text(false, false, Some("No end"), plain.clone()).expect("a sentence");
    assert!(
        found.contains("one side lies higher") && found.contains("does not contain that. No end"),
        "{found}"
    );
    assert!(found.contains("curved was not looked at"), "{found}");
    let found = text(true, false, Some("No end"), plain.clone()).expect("a sentence");
    assert!(found.contains("products lie higher"), "{found}");
    let mut refused = checked(None, None);
    refused.resonance.as_mut().expect("a check").refusal = Some("no states".to_string());
    let found = text(false, true, None, refused).expect("a sentence");
    assert!(
        found.starts_with("how strongly") && found.contains("was refused: no states"),
        "{found}"
    );
    assert_eq!(text(false, true, None, plain.clone()), None);
    plain.uniform.as_mut().expect("a ratio").temperature_ratio = 1.1;
    assert_eq!(text(false, false, Some("No end"), plain.clone()), None);

    // A rate out of a well says so on both sides of the crossover, but not where the input
    // names the reactants.
    let walk = Walk {
        in_well: true,
        ..Default::default()
    };
    for (known, expected) in [(false, true), (true, false)] {
        let mut rows = [plain.clone()];
        name_unknown_side(&molecule(""), known, &walk, None, &mut rows);
        let said = rows[0].warning.as_ref();
        assert_eq!(
            said.is_some_and(|text| text.contains("bound in it")),
            expected
        );
    }
}

/// Two wells of one depth have no higher side, and a path without a bend that ends at no
/// known level takes nothing from the rows.
#[test]
fn a_path_without_a_bend_adds_no_doubt_of_its_own() {
    let walk = |ends: [PathEnd; 2], over_bend: bool| Walk {
        sides: Some(Sides {
            ends: ends.map(|end| Level::of_end(&end)),
            reactant_end: None,
        }),
        over_bend,
        ..Default::default()
    };
    let well = |level: f64| PathEnd {
        well: true,
        ..end(level, 0.0)
    };
    let (level, lost) = of_walk(None, &walk([well(0.0), well(0.0)], false));
    assert!(level.is_none() && lost.is_none());
    let (level, _) = of_walk(None, &walk([well(0.0), well(0.0)], true));
    assert!(level.expect("today's treatment").bound);
    let (level, _) = of_walk(None, &walk([well(0.0), well(0.01)], false));
    assert!(level.expect("the higher well").bound);
    let ridge = PathEnd {
        level_bar_hartree: None,
        ..well(0.01)
    };
    let (level, lost) = of_walk(None, &walk([well(0.0), ridge], false));
    assert!(level.is_none() && lost.is_some());
    let failed = Walk {
        refusal: Some("no end".to_string()),
        ..Default::default()
    };
    let (level, lost) = of_walk(None, &failed);
    assert!(level.is_none());
    assert_eq!(lost.as_deref(), Some("no end"));
}

/// Rows at these `T/T_c` for `sech²` on a level that lies `depth/β_c` below its top.
fn on_a_level(depth: f64, ratios: &[f64]) -> Vec<RateRecord> {
    changed_on_a_level(depth, ratios, |_| {})
}

/// `ln` of the part of the rate over the `sech²` barrier of [`on_a_level`] from energies
/// above a level `depth` below its top, in `kT_c`, at `ratio` times that temperature.
fn ln_above(depth: f64, ratio: f64) -> f64 {
    let barrier = crate::Eckart::from_opacity(40.0, 300.0).expect("barrier");
    let through = |energy: f64| {
        crate::quantum_rate::eckart_exact_transmission(&barrier, energy).expect("a part")
    };
    let quantum = super::super::KB_DEFAULT * 300.0;
    let step = 1.0e-3;
    let sum = |from: f64| -> f64 {
        (0..80_000)
            .map(|i| from + (f64::from(i) + 0.5) * step)
            .map(|x| through(barrier.barrier + x * quantum) * (-x / ratio).exp() * step)
            .sum()
    };
    (sum(-depth) / sum(-barrier.barrier / quantum + step)).ln()
}

/// Where most of the rate lies below a level next to the top, no row is `ok`. Elsewhere the
/// bar holds what lies below it.
#[test]
fn a_level_near_the_top_takes_the_ok_where_most_of_the_rate_is_below_it() {
    let (mut kept, mut lost) = (0, 0);
    for depth in [-30.0, -1.0, 0.5, 1.5, 3.0, 4.5, 6.0] {
        for ratio in [0.5, 0.95, 1.05, 1.3, 1.6, 3.0, 6.0] {
            let plain = on_a_level(20.0, &[ratio]).remove(0);
            let mut row = on_a_level(depth, &[ratio]).remove(0);
            let missing = -ln_above(depth, ratio);
            let what = format!("{depth} {ratio} {missing}");
            let warning = row.warning.take().unwrap_or_default();
            assert_eq!(row.status == UNCERTAIN, warning.contains("is uncertain"));
            let level = row.reactant_level.as_ref().expect("a level");
            if row.status == UNCERTAIN {
                assert!(warning.contains("one quantum"), "{what}: {warning}");
                assert!(missing > 0.25, "{what}: {level:?}");
                lost += 1;
            } else {
                let bar = |row: &RateRecord| row.recommended.as_ref().and_then(|best| best.bar);
                let more = bar(&row).expect("a bar") - bar(&plain).expect("a bar");
                assert!(missing < more + 0.15, "{what} {more}: {level:?}");
                assert!(more < 2.0_f64.ln() + 1.0e-6, "{what} {more}");
                kept += 1;
            }
        }
    }
    assert!(kept > 5 && lost > 15, "{kept} {lost}");
}

#[test]
fn a_bound_reactant_near_the_top_keeps_its_rate() {
    let level = |bound: bool| Level {
        bound,
        ..Level::of_reactants(0.0, 0.0)
    };
    for (bound, status) in [(true, "ok"), (false, UNCERTAIN)] {
        let row = on_that_level(0.5, &[0.95], |_| {}, level(bound)).remove(0);
        assert_eq!(row.status, status);
    }
}

/// The same with a `change` of the rows before their energies are read.
fn changed_on_a_level(
    depth: f64,
    ratios: &[f64],
    change: impl FnOnce(&mut [RateRecord]),
) -> Vec<RateRecord> {
    on_that_level(depth, ratios, change, Level::of_reactants(0.0, 0.0))
}

fn on_that_level(
    depth: f64,
    ratios: &[f64],
    change: impl FnOnce(&mut [RateRecord]),
    level: Level,
) -> Vec<RateRecord> {
    const CROSSOVER: f64 = 300.0;
    let config: WorkflowConfig = toml::from_str(
        "temperatures = [300.0]\nuniform = true\n[system]\nname = \"level\"\n[pes]\n\
         kind = \"eckart\"\nopacity = 40.0\ncrossover_temperature = 300.0",
    )
    .expect("config");
    let mut barrier = crate::Eckart::from_opacity(40.0, CROSSOVER).expect("barrier");
    let masses = [barrier.mass];
    let system = ColdSystem {
        masses: &masses,
        x_ts: &[0.0],
        e_ts: barrier.barrier,
        molecule: false,
        periodic: false,
    };
    let mut report = crate::workflow::rate_constant::tests::empty_report(&config);
    report.results = (ratios.iter())
        .map(|ratio| {
            let none = SiError::runtime("no orbit");
            refused(ratio * CROSSOVER, none, Instant::now())
        })
        .collect();
    let mut monitor = |_: &mut crate::Eckart| SurfaceSnapshot::default();
    crossover::add_uniform(
        &config,
        &mut barrier,
        &system,
        &Default::default(),
        || cold_options(&config),
        vec![],
        &[],
        &mut None,
        &mut report,
        &mut monitor,
    );
    change(&mut report.results);
    let quantum = super::super::KB_DEFAULT * CROSSOVER;
    let level = Level {
        energy: system.e_ts - depth * quantum,
        ..level
    };
    cut(&config, &mut barrier, &system, &level, &mut report, monitor);
    report.results
}

#[test]
fn the_energies_below_the_level_go_on_both_sides_of_the_crossover() {
    let ratios = [0.9, 0.99, 1.01, 1.1, 1.3];
    let rows = on_a_level(8.0, &ratios);
    let shift = |row: &RateRecord| row.reactant_level.as_ref().and_then(|level| level.shift);
    let shifts: Vec<f64> = rows.iter().map(|row| shift(row).expect("a part")).collect();
    assert!(shifts[0] < -0.4, "{shifts:?}");
    assert!(
        shifts.windows(2).all(|pair| pair[0] < pair[1]),
        "{shifts:?}"
    );
    assert!(shifts[4] < 0.0, "{shifts:?}");
    // The slope next to the crossover is that farther out, without a step at it.
    let slope = |i: usize| (shifts[i + 1] - shifts[i]) / (ratios[i + 1] - ratios[i]);
    assert!(slope(0) > slope(1) && slope(1) > slope(2), "{shifts:?}");
    for (ratio, row) in ratios.iter().zip(&rows) {
        let best = row.recommended.as_ref().expect("rate");
        assert_eq!(best.formula, Formula::FromReactantLevel, "{ratio}");
        // No other temperature of the input has a say.
        let alone = &on_a_level(8.0, &[*ratio])[0];
        let alone = alone.recommended.as_ref().expect("rate");
        let apart = (alone.ln_kappa - best.ln_kappa).abs();
        assert!(apart < 1.0e-9, "{ratio}: {apart:e}");
        let bars = alone.bar.zip(best.bar).map(|(a, b)| (a - b).abs());
        assert!(
            bars.is_some_and(|apart| apart < 1.0e-9),
            "{ratio}: {bars:?}"
        );
    }
}

#[test]
fn a_row_without_a_crossover_leaves_the_next_ones_theirs() {
    let rows = changed_on_a_level(8.0, &[0.9, 1.01], |rows| rows[0].uniform = None);
    let [lost, next] = [0, 1].map(|i: usize| rows[i].reactant_level.as_ref().expect("a level"));
    assert_eq!(lost.shift, None);
    let reason = lost.refusal.as_deref().expect("a reason");
    assert!(reason.contains("no crossover temperature"), "{reason}");
    assert!(next.shift.is_some_and(|shift| shift < -0.1), "{next:?}");
}

#[test]
fn a_bend_counts_before_it_is_integrated() {
    let close = |formula: Formula, mean: f64| {
        let mut row = row(0.2);
        row.recommended.as_mut().expect("rate").formula = formula;
        Behind::of(&row, false).may_be_close([mean, 1.0])
    };
    assert!(close(Formula::Uniform, 3.9) && !close(Formula::Uniform, 4.5));
    let bent = Formula::UniformBendIntegrated;
    assert!(close(bent, 4.5) && !close(bent, 5.1));
}
