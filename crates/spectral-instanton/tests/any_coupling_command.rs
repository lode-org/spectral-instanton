//! The `any-coupling` command from its configuration to its report.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const WELL: &str = include_str!("../examples/config/any-coupling-double-well.toml");
const COUPLINGS: &str = "[0.25, 1.5, 3.0]";

/// A surface that the solver finds itself for the shipped model at a weak coupling. A given one
/// keeps the rate of its paths in the cold.
const AT_THE_OPTIMUM: (&str, &str) = ("[output]", "[solver]\nsurface_position = 0.72\n\n[output]");
const AT_THE_CROSSING: (&str, &str) = ("[output]", "[solver]\nsurface_position = 0.0\n\n[output]");

fn any_coupling(config: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("any-coupling")
        .arg(config)
        .args(arguments)
        .output()
        .expect("run spectral-instanton")
}

/// The shipped model with some of its lines replaced, in a file of its own.
fn well(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let mut text = WELL.to_string();
    for (old, new) in changes {
        assert!(
            text.contains(old),
            "{old} is not in the shipped configuration"
        );
        text = text.replace(old, new);
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}.toml"));
    std::fs::write(&path, text).expect("write the configuration");
    path
}

fn report(output: &Output) -> Value {
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} is {}", row[key]))
}

fn close(found: f64, expected: f64, tolerance: f64) -> bool {
    (found / expected - 1.0).abs() < tolerance
}

/// The published rates are those of Table I of Zarotiadis, Lawrence and Richardson,
/// J. Chem. Phys. 163, 044114 (2025), doi:10.1063/5.0279454. The growth of the golden rule is
/// closer to the exact rate.
#[test]
fn the_shipped_model_is_closer_to_the_exact_rates_than_the_published_ones() {
    let output = any_coupling(&well("published", &[]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for (row, published) in rows.iter().zip([1.16e-15, 1.16e-13, 1.01e-11]) {
        assert_eq!(row["status"], "ok");
        let (rate, exact) = (number(row, "rate_zr"), number(row, "exact_rate_zr"));
        assert!(close(rate, published, 0.06), "{rate:e}");
        assert!(
            rate > published && close(rate, exact, 0.07),
            "{rate:e}, exact {exact:e}"
        );
        assert!(number(row, "growth") > 1.02);
        assert!(close(number(row, "ratio_to_exact"), rate / exact, 1e-12));
        assert!(number(row, "numerical_error") < 5e-3 && number(row, "exact_error") < 0.01);
        let error = number(row, "rate_error");
        assert!((exact / rate - 1.0).abs() < error && error < 0.25, "{row}");
        let parts = ["time_error", "theory_error", "numerical_error"].map(|key| number(row, key));
        let sum = parts.iter().sum::<f64>() + row["surface_error"].as_f64().unwrap_or(0.0);
        assert!(close(error, sum, 1e-12), "{row}");
        let shares =
            ["nuclear_share", "mixed_share", "electronic_share"].map(|key| number(row, key));
        assert!(close(shares.iter().sum(), 1.0, 1e-9), "{shares:?}");
    }
}

/// The flux-side rate has only rounding errors here.
#[test]
fn the_flux_side_rate_is_refused_below_its_rounding_limit() {
    let change = [("x0 = 4.0", "x0 = 6.0"), (COUPLINGS, "[1e-4]")];
    let report = report(&any_coupling(&well("floor", &change), &[]));
    let row = &report["results"][0];
    assert!(row["flux_side_rate_zr"].is_null());
    assert_eq!(row["flux_side_refusal"]["kind"], "numerical-refusal");
    let reason = row["flux_side_refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("rounding limit"), "{reason}");
    assert_eq!(row["exact_method"], "scattering");
    assert!(number(row, "exact_error") < 1e-3);
    assert!(close(number(row, "exact_rate_zr"), 2.3658e-38, 1e-3));
    assert!(close(
        number(row, "exact_rate_zr"),
        number(row, "golden_rule_rate_zr"),
        0.1
    ));
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.1));
    // No energy below the asymptotes matters, so there is one convention.
    assert!(row["projected_rate_zr"].is_null() && row["projected_refusal"].is_null());
}

/// Paths that never change the state gave 100 times the exact rate here.
#[test]
fn a_weak_coupling_gives_a_rate_near_the_exact_one() {
    let change = [("x0 = 4.0", "x0 = 2.345"), (COUPLINGS, "[1e-4]")];
    let report = report(&any_coupling(&well("weak", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.2), "{row}");
}

/// The rate of a path was 0.61 times the exact one here. The levels know the shape of the well.
#[test]
fn a_cold_well_that_is_not_harmonic_is_refused_by_name_for_a_surface_only() {
    let cold = [("[6.0]", "[16.0]"), (COUPLINGS, "[1e-4]")];
    let own = report(&any_coupling(&well("cold", &cold), &[]));
    let row = &own["results"][0];
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
    assert!(number(row, "levels") > 1.0, "{row}");
    for key in [
        "warning",
        "surface_position",
        "energy_ratio",
        "elements_per_panel",
    ] {
        assert!(row[key].is_null(), "{key}");
    }

    let surface = [cold[0], cold[1], AT_THE_OPTIMUM];
    let given = report(&any_coupling(&well("cold-surface", &surface), &[]));
    let row = &given["results"][0];
    assert_eq!(row["status"], "refused");
    assert_eq!(row["refusal"]["kind"], "anharmonic");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    for part in ["well is not harmonic", "changes the rate by about +"] {
        assert!(reason.contains(part), "{reason}");
    }
    assert!(row["expansion_change"].is_null() && row["levels"].is_null());
    assert!(number(row, "exact_rate_zr") > 0.0);
}

/// At strong coupling a tenth of the rate has energies below the asymptotes.
#[test]
fn the_exact_rate_has_the_energies_below_the_asymptotes_at_strong_coupling() {
    let report = report(&any_coupling(&well("strong", &[(COUPLINGS, "[5.0]")]), &[]));
    let row = &report["results"][0];
    assert_eq!(row["exact_method"], "flux-side");
    assert!(number(row, "flux_side_rounding_error") < 1e-6);
    let missing = number(row, "exact_rate_zr") / number(row, "scattering_rate_zr") - 1.0;
    assert!((0.08..0.13).contains(&missing), "{missing}");
}

/// The flux-side value still grows here, by a factor of three over its plateau.
#[test]
fn a_flux_side_value_that_does_not_settle_leaves_no_exact_rate() {
    let change = [("[6.0]", "[12.0]"), (COUPLINGS, "[3.0, 6.0]")];
    let report = report(&any_coupling(&well("unsettled", &change), &[]));
    let [slow, fast] = [0, 1].map(|i| &report["results"][i]);
    assert_eq!(slow["exact_method"], "flux-side");
    assert!(slow["exact_refusal"].is_null());
    let error = number(slow, "exact_error");
    assert!((0.12..0.14).contains(&error), "{error}");
    assert_eq!(fast["status"], "ok");
    for key in [
        "exact_rate_zr",
        "ratio_to_exact",
        "exact_error",
        "exact_method",
    ] {
        assert!(fast[key].is_null(), "{key}");
    }
    assert!(number(fast, "scattering_rate_zr") > 0.0);
    // The open product has a plateau, and separate code gave 2.12e-5 for it.
    let error = number(fast, "projected_error");
    assert!((0.25..0.35).contains(&error), "{error}");
    assert!(close(number(fast, "projected_rate_zr"), 2.12e-5, error));
    assert!(close(number(fast, "ratio_to_projected"), 0.73, error));
    assert!(fast["projected_refusal"].is_null());
    // At a coupling of 3 both are there, and separate code gave 7.664e-13 for the open one.
    for (rate, error) in [
        ("exact_rate_zr", "exact_error"),
        ("projected_rate_zr", "projected_error"),
    ] {
        assert!(close(number(slow, rate), 7.664e-13, number(slow, error)));
    }
    assert!(number(slow, "projected_error") < 0.07);
    assert!(close(number(slow, "product_end"), 3.93, 0.001));
    let conventions = report["conventions"].as_str().unwrap();
    for text in [
        "constant beyond product_end",
        "compare an instanton rate, such as rate_zr, with projected_rate_zr",
    ] {
        assert!(conventions.contains(text), "{conventions}");
    }
    for key in ["exact_refusal", "flux_side_refusal"] {
        assert_eq!(fast[key]["kind"], "numerical-refusal");
        let reason = fast[key]["reason"].as_str().unwrap();
        assert!(reason.contains("does not settle with time"), "{reason}");
    }
}

#[test]
fn a_fixed_distant_surface_gives_the_golden_rule() {
    let change = [
        (COUPLINGS, "[1e-4]"),
        ("[output]", "[solver]\nsurface_position = 10.0\n\n[output]"),
    ];
    let report = report(&any_coupling(&well("distant", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(number(row, "surface_position"), 10.0);
    assert!(number(row, "electronic_share") > 0.999);
    assert!(row["action_margin"].is_null());
    assert!(close(
        number(row, "rate_zr"),
        number(row, "golden_rule_rate_zr"),
        1e-4
    ));
}

#[test]
fn a_refused_row_has_no_rate_and_keeps_the_exact_one() {
    let config = well("mixed", &[(COUPLINGS, "[3.0, 7.0]"), AT_THE_CROSSING]);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["results"][0]["status"], "ok");
    let row = &report["results"][1];
    assert_eq!(row["status"], "refused");
    assert_eq!(row["refusal"]["kind"], "no-maximum");
    for key in ["rate_zr", "ratio_to_exact", "rate_error", "nuclear_share"] {
        assert!(row[key].is_null(), "{key}");
    }
    assert!(number(row, "exact_rate_zr") > 0.0);

    let output = any_coupling(&config, &["--format", "csv"]);
    let text = String::from_utf8(output.stdout).unwrap();
    let mut reader = csv::Reader::from_reader(text.as_bytes());
    let header = reader.headers().unwrap().clone();
    let place = |name: &str| header.iter().position(|item| item == name).unwrap();
    let rows: Vec<_> = reader.records().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 2);
    let ratio: f64 = rows[0][place("ratio_to_exact")].parse().unwrap();
    assert!(close(ratio, 1.0, 0.1), "{ratio}");
    assert_eq!(&rows[1][place("rate_zr")], "");
    assert_eq!(&rows[1][place("refusal_kind")], "no-maximum");
}

/// At `beta = 14` the rate was 0.68 times the exact one. The levels have it.
#[test]
fn a_large_next_order_of_the_time_integral_warns_and_then_refuses() {
    let change = [(COUPLINGS, "[1e-4]"), ("[6.0]", "[6.0, 10.0, 14.0]")];
    let own = report(&any_coupling(&well("time-integral", &change), &[]));
    for row in &own["results"].as_array().unwrap()[1..] {
        assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
        assert!(
            row["next_order"].is_null() && row["warning"].is_null(),
            "{row}"
        );
    }

    let change = [change[0], change[1], AT_THE_OPTIMUM];
    let report = report(&any_coupling(&well("time-integral-surface", &change), &[]));
    let [mild, cold, coldest] = [0, 1, 2].map(|i| &report["results"][i]);
    assert!(close(number(mild, "next_order"), 0.042, 0.05), "{mild}");
    assert!(mild["warning"].is_null());
    assert!(close(number(cold, "next_order"), 0.294, 0.05), "{cold}");
    let warning = cold["warning"].as_str().unwrap();
    assert!(warning.contains("zero-point energy") && warning.contains("next order"));
    assert!(warning.contains("0.55 to 1.4 times"), "{warning}");
    assert_eq!(coldest["refusal"]["kind"], "time-integral");
    let reason = coldest["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("+2.2 times the rate"), "{reason}");
    assert!(number(coldest, "exact_rate_zr") > 0.0);
}

/// The path has hardly any energy in the reactant well. The rate is within 0.4 % of the golden
/// rule, and the next order of the integral over time is as small.
#[test]
fn a_cold_rate_with_a_strong_bias_has_no_warning() {
    let changes = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 22.4"),
        ("[6.0]", "[6.0, 12.0, 40.0]"),
        (COUPLINGS, "[1e-4]"),
    ];
    let report = report(&any_coupling(&well("strong-bias", &changes), &[]));
    for row in report["results"].as_array().unwrap() {
        assert!(number(row, "energy_ratio") < 0.05, "{row}");
        assert!(number(row, "product_energy_ratio") > 44.0, "{row}");
        assert!(number(row, "next_order").abs() < 0.005, "{row}");
        assert!(row["status"] == "ok" && row["warning"].is_null(), "{row}");
    }
}

#[test]
fn the_exit_status_is_three_when_every_row_is_refused() {
    let output = any_coupling(&well("refused", &[(COUPLINGS, "[9.5]")]), &[]);
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(report(&output)["results"][0]["status"], "refused");
}

#[test]
fn a_configuration_that_cannot_be_used_exits_two_without_a_report() {
    for (name, old, new) in [
        ("unknown-key", "x0 = 4.0", "x0 = 4.0\nbias = 1.0"),
        ("unknown-model", "double-harmonic", "molecule"),
        ("no-width", "x0 = 4.0", "x0 = 0.0"),
        ("no-coupling", COUPLINGS, "[]"),
        ("zero-coupling", COUPLINGS, "[0.0]"),
        ("negative-beta", "[6.0]", "[-6.0]"),
        (
            "surface",
            "[output]",
            "[solver]\nsurface_position = -1.0\n[output]",
        ),
        ("time", "[output]", "[exact]\ntime = 0.0\n[output]"),
        ("steps", "[output]", "[solver]\nnewton_steps = 0\n[output]"),
        ("schema", "schema_version = 1", "schema_version = 2"),
    ] {
        let output = any_coupling(&well(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

#[test]
fn the_help_and_the_report_say_where_the_rate_is_too_large() {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["any-coupling", "--help"])
        .output()
        .expect("run spectral-instanton");
    let help = String::from_utf8(output.stdout).unwrap();
    let report = report(&any_coupling(
        &well("validity", &[(COUPLINGS, "[1.5]")]),
        &[],
    ));
    for text in [help.as_str(), report["validity"].as_str().unwrap()] {
        assert!(
            text.contains("crossover") && text.contains("too large"),
            "{text}"
        );
    }
}

/// The states cross far from the middle of the wells. All three rows were refused.
#[test]
fn a_cold_biased_model_gives_its_golden_rule() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 22.4"),
        ("[6.0]", "[6.0, 12.0, 40.0]"),
        (COUPLINGS, "[1e-4]"),
    ];
    let report = report(&any_coupling(&well("biased", &change), &[]));
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for row in rows {
        assert_eq!(row["status"], "ok");
        let (rate, limit) = (number(row, "rate_zr"), number(row, "golden_rule_rate_zr"));
        assert!(close(rate, limit, 0.05), "{rate:e}, golden rule {limit:e}");
        for key in ["exact_rate_zr", "ratio_to_exact", "exact_method"] {
            assert!(row[key].is_null(), "{key}");
        }
        assert!(close(number(row, "ratio_to_projected"), 1.0, 0.02), "{row}");
        assert!(number(row, "projected_error") < 0.01, "{row}");
    }
    assert!(number(&rows[2], "position_error") < 0.01);
}

/// The first rate was 1.74 times the exact one, with the status `ok`.
#[test]
fn biased_wells_at_medium_coupling_have_their_exact_rate_beside_them() {
    let row = |name: &str, x0: &str, bias: &str, beta: &str, coupling: &str, solver: &str| {
        let kind = format!("biased-harmonic\"\nbias = {bias}");
        let change = [
            ("double-harmonic\"", kind.as_str()),
            ("x0 = 4.0", x0),
            ("[6.0]", beta),
            (COUPLINGS, coupling),
            ("[output]", solver),
        ];
        report(&any_coupling(&well(name, &change), &[]))["results"][0].take()
    };
    let found = row(
        "medium",
        "x0 = 2.5361",
        "2.5887",
        "[5.9039]",
        "[0.5201]",
        "[output]",
    );
    assert_eq!(found["status"], "ok");
    assert!(close(number(&found, "projected_rate_zr"), 6.793e-5, 0.001));
    assert!(close(number(&found, "ratio_to_projected"), 1.0, 0.03));
    assert!(close(number(&found, "growth"), 1.36, 0.01));
    let end = number(&found, "product_end");
    assert!(end > 2.4 && end < 2.5361, "{end}");
    let reason = found["exact_refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("projected_rate_zr"), "{reason}");

    // The best surface has the golden rule only. The levels have the rate.
    let strong = |name: &str, solver: &str| {
        let row = row(
            name,
            "x0 = 2.6518",
            "1.4364",
            "[2.8575]",
            "[0.7902]",
            solver,
        );
        assert!(close(number(&row, "projected_rate_zr"), 2.731e-4, 0.002));
        row
    };
    let found = strong("strong-biased", "[output]");
    assert!(
        close(number(&found, "ratio_to_projected"), 1.0, 0.05),
        "{found}"
    );
    assert!(number(&found, "levels") > 2.0);
    // The levels are wide here, so the rate is uncertain and the row says so.
    let error = number(&found, "rate_error");
    assert!(error > 0.2 && error < 0.3, "{found}");
    let warning = found["warning"].as_str().unwrap();
    assert!(warning.contains("only a low barrier"), "{warning}");
    let refused = strong(
        "strong-surface",
        "[solver]\nsurface_position = 2.6\n[output]",
    );
    assert_eq!(refused["refusal"]["kind"], "strong-coupling");
}

/// The path has no rate here, and the one level of the reactant has it.
#[test]
fn a_correlation_function_that_does_not_decay_is_refused() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = -0.02676"),
        ("x0 = 4.0", "x0 = 2.51375"),
        ("[6.0]", "[22.7378]"),
        (COUPLINGS, "[0.03581]"),
    ];
    let own = report(&any_coupling(&well("undamped", &change), &[]));
    let row = &own["results"][0];
    assert!(close(number(row, "ratio_to_projected"), 1.0, 0.01), "{row}");
    assert!(close(number(row, "levels"), 1.0, 0.01), "{row}");
    assert!(row["golden_rule_rate_zr"].is_null() && row["warning"].is_null());

    let change = [change[0], change[1], change[2], change[3], AT_THE_CROSSING];
    let report = report(&any_coupling(&well("undamped-surface", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(row["status"], "refused");
    assert!(row["rate_zr"].is_null());
    assert_eq!(row["refusal"]["kind"], "no-decay");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("does not decay"), "{reason}");
    assert!(reason.contains("95 %"), "{reason}");
    assert!(row["golden_rule_rate_zr"].is_null());
}

/// The rate of the surface is 1.3 times the exact one. At the larger coupling the golden rule is
/// 0.44 times it, and the warning said that it is too large as well.
#[test]
fn a_rate_that_is_too_large_because_the_correlation_comes_back_has_a_warning() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 0.1174"),
        ("x0 = 4.0", "x0 = 3.0"),
        ("[6.0]", "[11.89]"),
        (COUPLINGS, "[1e-3, 1.0]"),
    ];
    let own = report(&any_coupling(&well("comes-back", &change), &[]));
    for row in own["results"].as_array().unwrap() {
        assert!(close(number(row, "ratio_to_projected"), 1.0, 0.01), "{row}");
        assert!(row["warning"].is_null(), "{row}");
    }

    let change = [change[0], change[1], change[2], change[3], AT_THE_CROSSING];
    let report = report(&any_coupling(&well("comes-back-surface", &change), &[]));
    let [weak, strong] = [0, 1].map(|i| &report["results"][i]);
    for row in [weak, strong] {
        let excess = number(row, "return_excess");
        assert!(close(excess, 0.16, 0.05), "{row}");
        assert!(number(row, "rate_error") > excess, "{row}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("16 % of the rate"), "{warning}");
        assert!(!warning.contains("too small"), "{warning}");
    }
    assert!(weak["warning"].as_str().unwrap().contains("golden rule"));
    assert!(number(strong, "golden_rule_rate_zr") < 0.5 * number(strong, "projected_rate_zr"));
    assert!(!strong["warning"].as_str().unwrap().contains("golden rule"));
}

/// These rates were 0.67, 1.42 and 0.86 times the exact ones, the first one without a warning and
/// with a `rate_error` of 0.40.
#[test]
fn a_high_barrier_at_a_coupling_of_about_one_has_a_good_rate() {
    for (name, x0, bias, beta, coupling) in [
        (
            "grown",
            "4.6417969709169",
            "-7.413996946884476",
            "5.746242431582518",
            "1.3078772037069375",
        ),
        (
            "grown-cold",
            "4.083669743078617",
            "-11.138620883036522",
            "5.834635414579518",
            "0.9746105931136918",
        ),
        (
            "crossover-step",
            "5.51762",
            "-3.34852",
            "2.25197",
            "1.26388",
        ),
    ] {
        let kind = format!("biased-harmonic\"\nbias = {bias}");
        let change = [
            ("double-harmonic\"", kind.as_str()),
            ("x0 = 4.0", &format!("x0 = {x0}")),
            ("[6.0]", &format!("[{beta}]")),
            (COUPLINGS, &format!("[{coupling}]")),
        ];
        let report = report(&any_coupling(&well(name, &change), &[]));
        let row = &report["results"][0];
        assert!(number(row, "growth") > 1.5, "{row}");
        let ratio = number(row, "ratio_to_projected");
        assert!(close(ratio, 1.0, 0.03), "{row}");
        assert!(
            (1.0 / ratio - 1.0).abs() < number(row, "rate_error"),
            "{row}"
        );
        assert!(row["warning"].is_null(), "{row}");
    }
}

/// The rate changes from that of a surface, which is too small, to that of the levels. The warning
/// of the first one is about the growth of the golden rule, which is 15 % larger.
#[test]
fn the_step_from_a_surface_is_in_its_error() {
    let change = [
        ("x0 = 4.0", "x0 = 4.0676382250033765"),
        ("[6.0]", "[2.34302, 2.34308]"),
        (COUPLINGS, "[0.7690263177958028]"),
    ];
    let report = report(&any_coupling(&well("handover", &change), &[]));
    let [surface, levels] = [0, 1].map(|i| &report["results"][i]);
    assert!(surface["growth"].is_null() && number(levels, "levels") > 2.0);
    assert!(
        close(number(levels, "ratio_to_exact"), 1.0, 0.02),
        "{levels}"
    );
    let step = number(levels, "rate_zr") / number(surface, "rate_zr");
    assert!(close(step, 1.085, 0.01), "{step}");
    assert!(number(surface, "rate_error") > step - 1.0, "{surface}");
    // The levels are the better rate, and their error holds the exact one only.
    let distance = (number(levels, "ratio_to_exact") - 1.0).abs();
    assert!(number(levels, "rate_error") > 5.0 * distance, "{levels}");
    assert!(close(number(surface, "surface_error"), 0.15, 0.05));
    let warning = surface["warning"].as_str().unwrap();
    assert!(
        warning.contains("change places") && levels["warning"].is_null(),
        "{warning}"
    );
}

/// No path has a rate at the first temperature. At the second one the growth is 24 % too large.
#[test]
fn the_step_from_the_levels_to_the_growth_is_in_the_error_on_both_sides() {
    let change = [
        ("x0 = 4.0", "x0 = 3.0"),
        ("[6.0]", "[3.9, 4.0]"),
        (COUPLINGS, "[1.5]"),
    ];
    let report = report(&any_coupling(&well("levels-growth", &change), &[]));
    let [levels, grown] = [0, 1].map(|i| &report["results"][i]);
    assert!(number(levels, "levels") > 2.0 && grown["levels"].is_null());
    assert!(
        close(number(levels, "ratio_to_exact"), 1.0, 0.05),
        "{levels}"
    );
    for row in [levels, grown] {
        assert!(number(row, "surface_error") > 0.1, "{row}");
    }
    assert!(levels["warning"].is_null(), "{levels}");
    let warning = grown["warning"].as_str().unwrap();
    assert!(warning.contains("sum over the levels"), "{warning}");
}

/// At the two larger couplings hardly any barrier is left. The levels replace the growth at the
/// last one, where that would give 1.4 times the exact rate.
#[test]
fn a_low_barrier_has_the_rate_of_the_levels_and_a_warning() {
    let report = report(&any_coupling(
        &well("low-barrier", &[(COUPLINGS, "[4.0, 6.3, 6.8]")]),
        &[],
    ));
    let [certain, grown, levels] = [0, 1, 2].map(|i| &report["results"][i]);
    assert!(certain["warning"].is_null(), "{certain}");
    assert!(grown["levels"].is_null() && number(levels, "levels") > 2.0);
    let excess = number(grown, "ratio_to_projected") - 1.0;
    assert!(
        excess > 0.1 && excess < number(grown, "rate_error"),
        "{grown}"
    );
    assert!(
        close(number(levels, "ratio_to_projected"), 1.0, 0.08),
        "{levels}"
    );
    for row in [grown, levels] {
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("its growth"), "{warning}");
    }
}

/// The barrier is 1.7 `k_B T` at the first coupling and none at the second one.
#[test]
fn a_barrier_below_two_thermal_energies_has_the_rate_of_the_transmission() {
    let change = [
        ("x0 = 4.0", "x0 = 3.0"),
        ("[6.0]", "[1.5]"),
        (COUPLINGS, "[4.5, 9.5]"),
    ];
    let output = any_coupling(&well("thermal-barrier", &change), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let [row, none] = [0, 1].map(|i| &report["results"][i]);
    assert_eq!(row["rate_method"], "transmission", "{row}");
    assert!(row["status"] == "ok" && row["growth"].is_null(), "{row}");
    let distance = (number(row, "ratio_to_projected") - 1.0).abs();
    assert!(distance < 0.05 && distance < number(row, "rate_error"));
    assert!(number(row, "rate_error") < 0.3, "{row}");
    let parts = ["theory_error", "numerical_error"].map(|key| number(row, key));
    assert!(parts[0] + parts[1] < number(row, "rate_error") * (1.0 + 1e-12));
    assert_eq!(none["refusal"]["kind"], "no-barrier", "{none}");
}

/// The levels of this well leave within about a vibration. Their widths give one exact rate, and
/// wave packets that start from each state of the reactant another one.
#[test]
fn a_biased_well_with_a_low_barrier_holds_both_exact_rates() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 3.0"),
        ("x0 = 4.0", "x0 = 4.5"),
        ("[6.0]", "[4.0]"),
        (COUPLINGS, "[14.0]"),
    ];
    let report = report(&any_coupling(&well("biased-low-barrier", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "levels", "{row}");
    for exact in [8.257e7, 1.226e8_f64] {
        let distance = (exact / number(row, "rate_zr")).ln().abs();
        assert!(distance < number(row, "rate_error"), "{exact:e}: {row}");
    }
    assert!(number(row, "rate_error") < 0.5, "{row}");
}

/// The barriers are 0.5 and 1.6 `k_B T`, the second one from the higher well. The exact rates are
/// those of wave packets. The transmission is 0.53 and 0.95 times these, with errors of 0.92 and 0.80.
#[test]
fn the_levels_of_a_biased_well_have_the_rate_over_a_low_barrier_both_ways() {
    let wells = [
        ("low-down", "2.1106", "4.3359", "6.5564", "13.991", 3.89e14),
        ("low-up", "-0.11107", "2.4446", "5.5888", "4.2776", 89.95),
    ];
    for (name, bias, x0, beta, coupling, exact) in wells {
        let change = [
            (
                "double-harmonic\"",
                &*format!("biased-harmonic\"\nbias = {bias}"),
            ),
            ("x0 = 4.0", &format!("x0 = {x0}")),
            ("[6.0]", &format!("[{beta}]")),
            (COUPLINGS, &format!("[{coupling}]")),
        ];
        let report = report(&any_coupling(&well(name, &change), &[]));
        let row = &report["results"][0];
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["rate_method"], "levels", "{row}");
        assert!(close(number(row, "rate_zr"), exact, 0.09), "{row}");
        assert!(number(row, "rate_error") < 0.5, "{row}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("that rate_error holds"), "{warning}");
    }
}

/// The error of the levels is not clearly smaller here.
#[test]
fn a_biased_well_over_a_low_barrier_can_keep_the_transmission() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 2.33"),
        ("x0 = 4.0", "x0 = 2.53"),
        ("[6.0]", "[2.03]"),
        (COUPLINGS, "[2.2]"),
    ];
    let report = report(&any_coupling(&well("low-transmission", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(row["rate_method"], "transmission", "{row}");
    assert!(row["levels"].is_null(), "{row}");
}

/// Without a bias the wells are those of `double-harmonic`, and so is the rate.
#[test]
fn wells_without_a_bias_have_the_transmission_of_equal_wells() {
    let kinds = ["double-harmonic\"", "biased-harmonic\"\nbias = 0.0"];
    let [equal, unbiased] = kinds.map(|kind| {
        let change = [
            ("double-harmonic\"", kind),
            ("x0 = 4.0", "x0 = 3.18947"),
            ("[6.0]", "[11.0561]"),
            (COUPLINGS, "[8.26244]"),
        ];
        let report = report(&any_coupling(&well("low-equal", &change), &[]));
        report["results"][0].clone()
    });
    for row in [&equal, &unbiased] {
        assert_eq!(row["rate_method"], "transmission", "{row}");
    }
    let expected = number(&equal, "rate_zr");
    assert!(
        close(number(&unbiased, "rate_zr"), expected, 1e-9),
        "{unbiased}"
    );
}

/// The states cross close to the minimum of the reactant, and no coupling of these leaves a
/// barrier. The exact rate at the first one is the decay of the reactant state in wave packets.
#[test]
fn a_weak_coupling_without_a_barrier_keeps_its_rate() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 34.8"),
        ("x0 = 4.0", "x0 = 4.2"),
        ("[6.0]", "[1.1]"),
        (COUPLINGS, "[0.35, 0.8]"),
    ];
    let report = report(&any_coupling(&well("weak-without-barrier", &change), &[]));
    let [weak, strong] = [0, 1].map(|i| &report["results"][i]);
    assert_eq!(weak["status"], "ok", "{weak}");
    let distance = (number(weak, "rate_zr") / 3.140e-2 - 1.0).abs();
    assert!(
        distance < 0.12 && distance < number(weak, "rate_error"),
        "{weak}"
    );
    assert_eq!(strong["refusal"]["kind"], "no-barrier", "{strong}");
}

/// At a weak coupling both rates are the golden rule.
#[test]
fn a_coupling_without_growth_keeps_the_rate_of_its_surface() {
    let report = report(&any_coupling(
        &well("no-growth", &[(COUPLINGS, "[1e-4]")]),
        &[],
    ));
    let row = &report["results"][0];
    assert!(row["status"] == "ok" && row["growth"].is_null(), "{row}");
}

/// Four branches had no value on the mesh of this rate, and nothing in the row said so.
#[test]
fn a_rate_that_would_miss_branches_is_refused_by_name() {
    let run = |name: &str, solver: &str| {
        let change = [
            ("double-harmonic\"", "biased-harmonic\"\nbias = 22.4"),
            ("[6.0]", "[24.0]"),
            (COUPLINGS, "[0.005]"),
            ("[output]", solver),
        ];
        report(&any_coupling(&well(name, &change), &[]))["results"][0].take()
    };
    let row = run("every-branch", "[output]");
    assert_eq!(row["status"], "ok");
    assert_eq!(row["unresolved_branches"], 0);
    let limit = number(&row, "golden_rule_rate_zr");
    assert!(close(number(&row, "rate_zr"), limit, 0.05), "{row}");

    // The levels of the reactant need no path.
    let row = run("few-steps", "[solver]\nnewton_steps = 30\n[output]");
    assert!(
        close(number(&row, "ratio_to_projected"), 1.0, 0.001),
        "{row}"
    );

    let solver = "[solver]\nnewton_steps = 30\nsurface_position = 2.48\n[output]";
    let row = run("few-steps-surface", solver);
    assert_eq!(row["refusal"]["kind"], "unresolved");
    assert!(number(&row, "unresolved_branches") > 0.0 && row["rate_zr"].is_null());
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("Newton iteration stopped"), "{reason}");
}

#[test]
fn a_bias_belongs_to_the_biased_model_only() {
    for (name, model) in [
        ("no-bias", "biased-harmonic\""),
        ("extra-bias", "double-harmonic\"\nbias = 1.0"),
        ("infinite-bias", "biased-harmonic\"\nbias = inf"),
    ] {
        let config = well(name, &[("double-harmonic\"", model)]);
        let output = any_coupling(&config, &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        let errors = String::from_utf8_lossy(&output.stderr);
        assert!(errors.contains("bias"), "{errors}");
    }
}

/// The levels decay about as fast as they vibrate in both rows. A heavy bond still has an
/// instanton rate there.
#[test]
fn a_bond_without_a_single_exact_rate_says_where_that_starts() {
    let bond = include_str!("../examples/config/any-coupling-predissociation.toml");
    let row = |name: &str, mass: &str, beta: &str, coupling: &str| {
        let text: String = bond
            .lines()
            .map(|line| match line.split(" =").next() {
                Some("betas") => format!("betas = [{beta}]\n"),
                Some("couplings") => format!("couplings = [{coupling}]\n"),
                Some("mass") => format!("mass = {mass}\n"),
                _ => format!("{line}\n"),
            })
            .collect();
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}.toml"));
        std::fs::write(&path, text).expect("write the configuration");
        any_coupling(&path, &[])
    };
    let heavy = report(&row("wide-heavy", "35000.0", "526.2917", "9.5683e-4"));
    let heavy = &heavy["results"][0];
    assert!(heavy["exact_rate_zr"].is_null() && heavy["exact_error"].is_null());
    assert!(number(heavy, "rate_zr") > 1e-7, "{heavy}");
    let warning = heavy["warning"].as_str().unwrap();
    assert!(warning.contains("no exact rate to compare"), "{warning}");
    let reason = heavy["exact_refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("about as fast as they vibrate"), "{reason}");
    assert!(reason.ends_with("a coupling of about 9.04e-4"), "{reason}");

    let light = row("wide-light", "1781.0", "656.7634", "6.0910e-3");
    let light: Value = serde_json::from_slice(&light.stdout).expect("a report");
    let light = &light["results"][0];
    assert!(
        light["exact_rate_zr"].is_null() && light["exact_error"].is_null(),
        "{light}"
    );
    assert!(number(light, "flux_side_rate_zr") > 0.0, "{light}");
}

/// Two ways to count the decays of the wide levels differ by more than the error here.
#[test]
fn a_rate_that_depends_on_the_count_of_wide_levels_is_not_ok() {
    let bond = include_str!("../examples/config/any-coupling-predissociation.toml");
    let text: String = bond
        .lines()
        .map(|line| match line.split(" =").next() {
            Some("betas") => "betas = [791.9965]\n".to_owned(),
            Some("couplings") => "couplings = [0.00874449]\n".to_owned(),
            Some("mass") => "mass = 2656.70259\n".to_owned(),
            Some("height") => "height = 0.0228020749\n".to_owned(),
            Some("position") if line.contains("3.17") => "position = 3.18402558\n".to_owned(),
            _ => format!("{line}\n"),
        })
        .collect();
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("any-coupling-wide-count.toml");
    std::fs::write(&path, text).expect("write the configuration");
    let found = report(&any_coupling(&path, &[]))["results"][0].take();
    assert_eq!(found["status"], "approximate", "{found}");
    assert_eq!(found["rate_method"], "levels");
    let error = number(&found, "rate_error");
    assert!(error > 0.35 && error < 0.44, "{found}");
    let warning = found["warning"].as_str().unwrap();
    assert!(
        warning.contains(
            "other ways to count give 21 % less to 25 % more, a range wider than rate_error"
        ),
        "{warning}"
    );
}

/// The levels leave so that the count matters, and the error covers all of the ways to count.
#[test]
fn a_rate_whose_error_holds_every_count_is_ok_and_says_so() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 5.2027"),
        ("x0 = 4.0", "x0 = 2.2017"),
        ("[6.0]", "[13.0]"),
        (COUPLINGS, "[0.46]"),
    ];
    let report = report(&any_coupling(&well("counted-levels", &change), &[]));
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok", "{row}");
    assert_eq!(row["rate_method"], "levels");
    assert!(close(number(row, "ratio_to_projected"), 1.0, 0.01), "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("ways to count give") && warning.contains("a range that rate_error holds"),
        "{warning}"
    );
}

/// At 275 K the rate comes from a distant surface. The path of SH at 150 K has the wrong
/// imaginary time, and its rate would be 3.3 times the exact one. The levels have the rate there.
#[test]
fn a_bond_that_breaks_through_a_crossing_has_its_exact_rate_beside_it() {
    let bond = include_str!("../examples/config/any-coupling-predissociation.toml");
    let run = |name: &str, betas: &str, mass: Option<&str>| {
        let text: String = bond
            .lines()
            .map(|line| match line.split(" =").next() {
                Some("betas") => format!("betas = {betas}\n"),
                Some("couplings") => "couplings = [0.000455634]\n".to_string(),
                Some("mass") if mass.is_some() => format!("mass = {}\n", mass.unwrap()),
                _ => format!("{line}\n"),
            })
            .collect();
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}.toml"));
        std::fs::write(&path, text).expect("write the configuration");
        report(&any_coupling(&path, &[]))
    };

    let deuteride = run("sd", "[1148.272817, 1578.875124]", None);
    let row = &deuteride["results"][0];
    assert_eq!(deuteride["model"], "predissociation");
    assert_eq!(
        (&row["status"], &row["exact_method"]),
        (&"ok".into(), &"decay-widths".into())
    );
    assert!(number(row, "exact_error") < 0.01, "{row}");
    assert!(
        close(
            number(row, "flux_side_rate_zr"),
            number(row, "exact_rate_zr"),
            0.01
        ),
        "{row}"
    );
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.05), "{row}");
    assert!(row["scattering_rate_zr"].is_null());
    assert!(row["warning"].is_null(), "{row}");
    let row = &deuteride["results"][1];
    assert!(close(number(row, "energy_ratio"), 1.4, 0.05), "{row}");
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
    assert!(number(row, "levels") < 2.0, "{row}");
    assert!(row["warning"].is_null(), "{row}");

    // The surface changes between these temperatures, 248 and 249 K, and the rate went from 1.12
    // to 1.00 times the exact one.
    let step = run("sd-step", "[1273.286390, 1268.172790]", None);
    let [cold, warm] = [0, 1].map(|i| number(&step["results"][i], "ratio_to_exact"));
    assert!(
        close(cold, 1.0, 0.04) && close(warm, cold, 0.01),
        "{cold} {warm}"
    );

    // At 150 K the path gave 0.76 times the exact rate.
    let coldest = run("sd-cold", "[2105.166832]", None);
    let row = &coldest["results"][0];
    assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
    assert!(
        row["warning"].is_null() && number(row, "rate_error") < 0.05,
        "{row}"
    );

    // Close to the crossover nothing shows which one of two surfaces is right. The levels need
    // none, and the difference to the path stays in the error.
    let crossover = run("sh-step", "[954.003096, 951.129593]", Some("1781.011519"));
    for row in crossover["results"].as_array().unwrap() {
        assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
        assert!(row["warning"].is_null(), "{row}");
        assert!(number(row, "surface_error") > 0.1, "{row}");
    }

    let hydride = run("sh", "[2105.166832, 971.615461]", Some("1781.011519"));
    let row = &hydride["results"][0];
    assert!(
        row["energy_ratio"].is_null() && row["surface_position"].is_null(),
        "{row}"
    );
    for row in hydride["results"].as_array().unwrap() {
        assert!(close(number(row, "ratio_to_exact"), 1.0, 0.01), "{row}");
        assert!(row["warning"].is_null(), "{row}");
    }
}

/// Every level is above the barrier or close to it, and no path has a rate there. A weak hop needs
/// none, and at the larger coupling the levels pass above the barrier.
#[test]
fn a_warm_reaction_with_a_weak_coupling_has_its_golden_rule() {
    let change = [
        ("x0 = 4.0", "x0 = 1.6"),
        ("[6.0]", "[1.0]"),
        (COUPLINGS, "[1e-4, 1.0]"),
    ];
    let report = report(&any_coupling(&well("warm-weak", &change), &[]));
    let [weak, strong] = [0, 1].map(|i| &report["results"][i]);
    assert!(close(number(weak, "ratio_to_exact"), 1.0, 0.01), "{weak}");
    assert!(number(weak, "rate_error") < 0.05, "{weak}");
    assert!(weak["warning"].is_null() && weak["energy_ratio"].is_null());
    let ratio = number(strong, "ratio_to_exact");
    assert!(close(ratio, 1.0, 0.15), "{strong}");
    assert!((1.0 / ratio - 1.0).abs() < number(strong, "rate_error"));
}

/// `exact.time` counts from the frequency of the bound state, whose default is `10 / omega`.
#[test]
fn the_time_of_the_exact_rate_also_belongs_to_a_bond() {
    let bond = include_str!("../examples/config/any-coupling-predissociation.toml")
        .replace("[0.000455634, 0.001822534]", "[0.000455634]");
    let (depth, steepness, quadratic) = (0.0395262083_f64, 1.5346139116_f64, -0.6524664529_f64);
    let omega = (depth * (steepness.powi(2) - 2.0 * quadratic) / 3453.902093).sqrt();
    let rate = |name: &str, end: &str| {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}.toml"));
        std::fs::write(&path, format!("{bond}{end}")).expect("write the configuration");
        let report = report(&any_coupling(&path, &[]));
        assert!(report["results"][0]["projected_rate_zr"].is_null());
        number(&report["results"][0], "flux_side_rate_zr")
    };
    let default = rate("bond", "");
    let same = rate(
        "bond-same",
        &format!("\n[exact]\ntime = {}\n", 10.0 / omega),
    );
    assert!(close(same / default, 1.0, 1e-6), "{same:e} {default:e}");
    let later = rate(
        "bond-later",
        &format!("\n[exact]\ntime = {}\n", 12.0 / omega),
    );
    assert!(
        later != default && close(later / default, 1.0, 0.05),
        "{later:e} {default:e}"
    );
}

#[test]
fn an_exact_rate_without_a_time_takes_none() {
    let change = [
        ("double-harmonic\"", "biased-harmonic\"\nbias = 1.0"),
        ("[output]", "[exact]\ntime = 8.0\n[output]"),
    ];
    let output = any_coupling(&well("biased-time", &change), &[]);
    assert_eq!(output.status.code(), Some(2));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(errors.contains("exact.time has no use"), "{errors}");
}
