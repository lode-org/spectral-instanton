//! The `golden-rule` command from its configuration to its report.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

const BATH: &str = include_str!("../examples/config/golden-rule-bath.toml");

fn golden_rule(config: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .args(arguments)
        .output()
        .expect("run spectral-instanton")
}

/// The shipped bath with some of its lines replaced, in a file of its own.
fn bath(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let mut text = BATH.to_string();
    for (old, new) in changes {
        assert!(
            text.contains(old),
            "{old} is not in the shipped configuration"
        );
        text = text.replace(old, new);
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-rule-{name}.toml"));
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

/// Table 1 of Richardson, J. Chem. Phys. 143, 134116 (2015), doi:10.1063/1.4932362.
#[test]
fn the_shipped_bath_gives_the_published_rates() {
    let output = golden_rule(&bath("published", &[]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert!(report["validity"]
        .as_str()
        .unwrap()
        .contains("weak coupling only"));
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    assert_eq!(format!("{:.1}", number(row, "ratio_to_classical")), "36.3");
    assert_eq!(
        format!("{:.1}", number(row, "exact_ratio_to_classical")),
        "36.6"
    );
    assert_eq!(format!("{:.3}", number(row, "action")), "6.011");
    assert_eq!(
        format!("{:.4}", number(row, "product_time_fraction")),
        "0.3116"
    );
    assert!(number(row, "ln_rate_error") < 1e-7);
    assert!(number(row, "correlation_return") < 1e-8);
    let rate = number(row, "rate_per_s") / number(row, "classical_rate_per_s");
    assert!((rate / number(row, "ratio_to_classical") - 1.0).abs() < 1e-12);
    assert!((number(row, "ln_rate").exp() / number(row, "rate_per_s") - 1.0).abs() < 1e-12);
}

#[test]
fn the_ratio_does_not_depend_on_the_coupling() {
    let weak = report(&golden_rule(&bath("coupling-10", &[]), &[]));
    let change = [("coupling_cm1 = 10.0", "coupling_cm1 = -1.0")];
    let weaker = report(&golden_rule(&bath("coupling-1", &change), &[]));
    let (weak, weaker) = (&weak["results"][0], &weaker["results"][0]);
    for key in ["ratio_to_classical", "exact_ratio_to_classical"] {
        assert!(
            (number(weak, key) / number(weaker, key) - 1.0).abs() < 1e-12,
            "{key}"
        );
    }
    for key in ["rate_per_s", "exact_rate_per_s", "classical_rate_per_s"] {
        assert!(
            (number(weak, key) / number(weaker, key) - 100.0).abs() < 1e-9,
            "{key}"
        );
    }
}

fn assert_near_the_exact_rate(row: &Value, largest: f64) {
    assert_ne!(row["status"], "refused", "{row}");
    assert!(row["refusal"].is_null(), "{row}");
    let ratio = number(row, "ratio_to_classical") / number(row, "exact_ratio_to_classical");
    assert!((ratio - 1.0).abs() < largest, "{row}");
    assert!(number(row, "ln_rate_error") < 5e-3, "{row}");
}

#[test]
fn a_cold_bath_has_a_rate_close_to_the_exact_one() {
    let change = [("[300.0]", "[120.0, 100.0, 50.0]")];
    let report = report(&golden_rule(&bath("cold", &change), &[]));
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for row in rows {
        assert_near_the_exact_rate(row, 0.01);
    }
    // At 50 K a part of the correlation function comes back also in this bath.
    let status = [0, 1, 2].map(|row| rows[row]["status"].as_str().unwrap());
    assert_eq!(status, ["ok", "ok", "approximate"]);
}

/// The temperatures are `hbar w_c / 6 k_B`, `/ 12` and `/ 24` for the shipped cutoff.
#[test]
fn a_bath_that_comes_back_in_full_has_no_rate() {
    for (name, temperatures) in [
        ("one-mode-cold", "[119.9, 59.95, 29.97]"),
        ("one-mode-warm", "[300.0]"),
    ] {
        let change = [("modes = 12", "modes = 1"), ("[300.0]", temperatures)];
        let config = bath(name, &change);
        let output = golden_rule(&config, &[]);
        assert_eq!(output.status.code(), Some(3), "{name}");
        for row in report(&output)["results"].as_array().unwrap() {
            assert_eq!(row["status"], "refused", "{row}");
            assert!(
                (number(row, "correlation_return") - 1.0).abs() < 1e-9,
                "{row}"
            );
            for key in ["refusal", "exact_refusal"] {
                assert_eq!(row[key]["kind"], "no-rate", "{row}");
                let reason = row[key]["reason"].as_str().unwrap();
                assert!(reason.contains("this bath has no rate"), "{reason}");
            }
            for key in ["rate_per_s", "ratio_to_classical", "exact_rate_per_s"] {
                assert!(row[key].is_null(), "{key}");
            }
        }
    }
}

#[test]
fn a_bath_of_a_few_modes_says_that_its_rate_is_approximate() {
    let config = bath("few-modes", &[("modes = 12", "modes = 4")]);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let row = &report(&output)["results"][0];
    assert_eq!(row["status"], "approximate");
    assert!((number(row, "correlation_return") - 0.31).abs() < 0.01);
    assert_near_the_exact_rate(row, 0.02);

    let output = golden_rule(&config, &["--format", "csv"]);
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains(",approximate,3.09"), "{text}");
    let output = golden_rule(&config, &["--format", "text"]);
    assert_eq!(output.status.code(), Some(2));
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("use json or csv"), "{message}");
}

/// Both times are long and not the same here.
#[test]
fn a_small_driving_force_gives_both_surfaces_a_fine_path() {
    let changes = [
        ("[300.0]", "[30.0]"),
        ("energy_kcal_mol = 40.0", "energy_kcal_mol = 160.0"),
        ("force_kcal_mol = 10.0", "force_kcal_mol = 1.6"),
    ];
    let report = report(&golden_rule(&bath("two-long", &changes), &[]));
    assert_near_the_exact_rate(&report["results"][0], 0.01);
}

/// At 50 kcal/mol the instanton itself is 9 % above the exact rate.
#[test]
fn every_driving_force_has_a_rate_close_to_the_exact_one() {
    for (force, largest) in [
        ("-60.0", 0.05),
        ("0.0", 0.05),
        ("40.0", 0.05),
        ("50.0", 0.1),
        ("60.0", 0.05),
    ] {
        let change = [(
            "driving_force_kcal_mol = 10.0",
            &*format!("driving_force_kcal_mol = {force}"),
        )];
        let report = report(&golden_rule(&bath(&format!("force{force}"), &change), &[]));
        let row = &report["results"][0];
        assert_near_the_exact_rate(row, largest);
        let on_the_product = number(row, "product_time_fraction");
        let inverted = matches!(force, "50.0" | "60.0");
        assert_eq!(on_the_product < 0.0, inverted, "{row}");
    }
}

/// Far in the inverted regime at 10 K the finest path is still too coarse.
const REFUSED: [(&str, &str); 2] = [
    ("modes = 12", "modes = 6"),
    (
        "driving_force_kcal_mol = 10.0",
        "driving_force_kcal_mol = 100.0",
    ),
];

#[test]
fn a_refused_row_has_no_instanton_rate_and_keeps_the_exact_one() {
    let change = [("[300.0]", "[300.0, 10.0]"), REFUSED[0], REFUSED[1]];
    let config = bath("mixed", &change);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["results"][0]["status"], "ok");
    let row = &report["results"][1];
    assert_eq!(row["status"], "refused");
    assert!(!row["refusal"]["reason"].as_str().unwrap().is_empty());
    for key in [
        "ratio_to_classical",
        "rate_per_s",
        "ln_rate",
        "ln_rate_error",
        "action",
    ] {
        assert!(row[key].is_null(), "{key}");
    }
    assert!(number(row, "exact_rate_per_s") > 0.0);

    let output = golden_rule(&config, &["--format", "csv"]);
    let text = String::from_utf8(output.stdout).unwrap();
    let mut reader = csv::Reader::from_reader(text.as_bytes());
    let header = reader.headers().unwrap().clone();
    let place = |name: &str| header.iter().position(|item| item == name).unwrap();
    let rows: Vec<_> = reader.records().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 2);
    let ratio: f64 = rows[0][place("ratio_to_classical")].parse().unwrap();
    assert!(ratio > 1.0);
    assert_eq!(&rows[1][place("status")], "refused");
    assert_eq!(&rows[1][place("ratio_to_classical")], "");
    assert!(!rows[1][place("refusal_reason")].is_empty());
}

#[test]
fn the_exit_status_is_three_when_every_row_is_refused() {
    let output = golden_rule(
        &bath("refused", &[("[300.0]", "[10.0]"), REFUSED[0], REFUSED[1]]),
        &[],
    );
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(report(&output)["results"][0]["status"], "refused");
}

#[test]
fn a_configuration_that_cannot_be_used_exits_two_without_a_report() {
    for (name, old, new) in [
        (
            "unknown-key",
            "modes = 12",
            "modes = 12\nstrong_coupling = true",
        ),
        ("unknown-model", "spin-boson", "molecule"),
        ("no-modes", "modes = 12", "modes = 0"),
        ("no-coupling", "coupling_cm1 = 10.0", "coupling_cm1 = 0.0"),
        ("negative-energy", "= 40.0", "= -40.0"),
        ("no-temperature", "[300.0]", "[]"),
        ("negative-temperature", "[300.0]", "[-300.0]"),
        ("schema", "schema_version = 1", "schema_version = 2"),
    ] {
        let output = golden_rule(&bath(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

#[test]
fn the_report_goes_to_the_configured_file_unless_the_command_line_says_otherwise() {
    let file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden-rule-report.json");
    let _ = std::fs::remove_file(&file);
    let change = [(
        "format = \"json\"",
        "format = \"json\"\npath = \"golden-rule-report.json\"",
    )];
    let config = bath("path", &change);
    let output = golden_rule(&config, &["--output", "-"]);
    assert_eq!(report(&output)["results"][0]["status"], "ok");
    assert!(!file.exists());
    let output = golden_rule(&config, &[]);
    assert!(output.status.success() && output.stdout.is_empty());
    let written: Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(written["command"], "golden-rule");
}

#[test]
fn the_help_says_that_the_command_is_for_weak_coupling_only() {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["golden-rule", "--help"])
        .output()
        .expect("run spectral-instanton");
    let text = String::from_utf8(output.stdout).unwrap();
    assert!(text.contains("weak coupling only"), "{text}");
    assert!(text.contains("do not hold at strong coupling"), "{text}");
}
