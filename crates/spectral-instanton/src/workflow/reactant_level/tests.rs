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
    });
    row
}

fn energies(shift: f64, threshold: f64, below: bool) -> Energies {
    let mut energies = Energies {
        mean: 0.0,
        spread: 1.0e-3,
        shift,
        rest: Default::default(),
        below,
        orbits_at: vec![],
        refusal: None,
    };
    energies.rest.threshold = threshold;
    energies.rest.orbits = 0.01;
    energies
}

fn applied(bar: f64, energies: Energies) -> RateRecord {
    let mut row = row(bar);
    apply(&mut row, &mut LevelSummary::default(), energies);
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
    );
    assert!(text(other).starts_with("a soft mode. Also, much of"));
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
