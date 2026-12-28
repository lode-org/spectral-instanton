use std::time::Instant;

use super::*;
use crate::workflow::crossover::Recommendation;
use crate::workflow::{refused, StraighteningSummary};

fn row(bar: f64) -> RateRecord {
    let mut row = refused(60.0, SiError::runtime("none"), Instant::now());
    row.recommended = Some(Recommendation {
        formula: Formula::Plain,
        ln_kappa: 80.0,
        bar: Some(bar),
        reason: "both agree".to_string(),
        zero_point_push: 0.0,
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
    let level = |bar| Level { energy: 0.0, bar };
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
    assert!(warning.ends_with("so it can be too high"), "{warning}");
}

/// A bend that moves the plain rate is in its bar, and the orbit is the harmonic one.
#[test]
fn a_moved_rate_of_the_same_shape_keeps_the_energies_of_its_orbit() {
    let moved = |same_shape: bool| {
        let mut row = row(0.2);
        row.formula = Some(RateFormula::Gaussian);
        row.straightening = Some(StraighteningSummary {
            same_shape,
            shift: Some(-0.5),
            ..StraighteningSummary::default()
        });
        row.recommended.as_mut().expect("rate").formula = Formula::BendIntegrated;
        (row.status, row.refusal) = ("ok", None);
        row
    };
    assert_eq!(orbit_of(&moved(true)).1, Ok(Reach::Gaussian));
    assert!(orbit_of(&moved(false)).1.is_err());

    let mut row = moved(true);
    apply(
        &mut row,
        &mut LevelSummary::default(),
        energies(-0.5, 0.1, false),
        0.0,
        false,
    );
    let rate = crate::workflow::crossover::recommended(&row).expect("rate");
    assert_eq!(
        row.recommended.map(|best| best.formula),
        Some(Formula::BendIntegratedFromReactantLevel)
    );
    assert_eq!(rate.ln_kappa, 79.5);
}
