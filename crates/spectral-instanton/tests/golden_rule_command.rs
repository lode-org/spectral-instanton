//! The `golden-rule` command from its configuration to its report.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

const BATH: &str = include_str!("../examples/config/golden-rule-bath.toml");
const LINES: &str = include_str!("../examples/config/golden-rule-lines.toml");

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
    changed(BATH, name, changes)
}

/// The same for the shipped crossing of two lines.
fn lines(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    changed(LINES, name, changes)
}

fn changed(shipped: &str, name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let mut text = shipped.to_string();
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

/// The error of a bath is the distance to the exact rate of the row and that of the equations.
fn assert_error_reaches_the_exact_rate(row: &Value, equations: f64) {
    let away = (number(row, "rate_per_s") / number(row, "exact_rate_per_s"))
        .ln()
        .abs();
    let error = number(row, "ln_rate_error");
    assert!(error > away - 1e-12, "{away}: {row}");
    assert!(error < away + equations, "{away}: {row}");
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
    assert_error_reaches_the_exact_rate(row, 1e-7);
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
    assert_error_reaches_the_exact_rate(row, 5e-3);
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

/// A stiff bath in the inverted regime takes up the energy in quanta, and the instanton does not
/// contain this. The path itself is good there.
#[test]
fn a_rate_far_from_the_exact_one_has_a_warning() {
    let stiff = [
        ("energy_kcal_mol = 40.0", "energy_kcal_mol = 25.0"),
        ("cutoff_cm1 = 500.0", "cutoff_cm1 = 1000.0"),
    ];
    let warning = |row: &Value| row["warning"].as_str().map(str::to_string);
    for (driving_force, times) in [
        ("50.0", Some("2.32")),
        ("35.0", None),
        ("70.0", Some("0.77")),
    ] {
        let force = format!("driving_force_kcal_mol = {driving_force}");
        let changes = [
            stiff[0],
            stiff[1],
            ("driving_force_kcal_mol = 10.0", &force),
        ];
        let config = bath(&format!("stiff-{driving_force}"), &changes);
        let row = &report(&golden_rule(&config, &[]))["results"][0];
        let status = if driving_force == "50.0" {
            "approximate"
        } else {
            "ok"
        };
        assert_eq!(row["status"], status, "{row}");
        assert_error_reaches_the_exact_rate(row, 5e-3);
        let text = times.map(|times| {
            let wide = match status {
                "ok" => "",
                _ => "the rate is approximate: its error bar is a factor of 2.3; ",
            };
            format!(
                "{wide}the instanton rate is {times} times the exact golden-rule rate of this model"
            )
        });
        assert_eq!(warning(row), text);

        let output = golden_rule(&config, &["--format", "csv"]);
        let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
        let header = reader.headers().unwrap().clone();
        let place = header.iter().position(|item| item == "warning").unwrap();
        let cells = reader.records().next().unwrap().unwrap();
        assert_eq!(cells[place], text.unwrap_or_default());
    }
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

#[test]
fn a_soft_bath_far_in_the_inverted_regime_has_a_rate_close_to_the_exact_one() {
    for force in ["80.0", "120.0"] {
        let changes = [
            ("cutoff_cm1 = 500.0", "cutoff_cm1 = 20.0"),
            (
                "driving_force_kcal_mol = 10.0",
                &*format!("driving_force_kcal_mol = {force}"),
            ),
        ];
        let report = report(&golden_rule(&bath(&format!("soft{force}"), &changes), &[]));
        let row = &report["results"][0];
        assert_near_the_exact_rate(row, 1e-3);
        assert!(number(row, "product_time_fraction") < -0.4, "{row}");
    }
}

/// The driving force is the reorganization energy, or so close to it that the path cannot be
/// told from the one at rest.
#[test]
fn a_soft_bath_without_a_barrier_has_a_rate_close_to_the_exact_one() {
    for (cutoff, force) in [
        ("20.0", "40.0"),
        ("20.0", "39.999999"),
        ("20.0", "40.000001"),
        ("20.0", "-40.0"),
        ("50.0", "40.0"),
    ] {
        let changes = [
            ("cutoff_cm1 = 500.0", &*format!("cutoff_cm1 = {cutoff}")),
            (
                "driving_force_kcal_mol = 10.0",
                &*format!("driving_force_kcal_mol = {force}"),
            ),
        ];
        let name = format!("no-barrier{cutoff}{force}");
        let report = report(&golden_rule(&bath(&name, &changes), &[]));
        let row = &report["results"][0];
        assert_near_the_exact_rate(row, 2e-3);
        let time = number(row, "product_time_fraction").abs();
        assert!(time.min((1.0 - time).abs()) < 1e-5, "{row}");
    }
}

/// The classical time on the product is longer than the shortest one of the solver, and still
/// too short for a path.
#[test]
fn a_soft_bath_almost_without_a_barrier_has_a_rate_close_to_the_exact_one() {
    for force in ["39.99996", "-39.99996"] {
        let changes = [
            ("cutoff_cm1 = 500.0", "cutoff_cm1 = 5.0"),
            (
                "driving_force_kcal_mol = 10.0",
                &*format!("driving_force_kcal_mol = {force}"),
            ),
        ];
        let name = format!("almost-no-barrier{force}");
        let report = report(&golden_rule(&bath(&name, &changes), &[]));
        let row = &report["results"][0];
        assert_ne!(row["status"], "refused", "{row}");
        let ratio = number(row, "ratio_to_classical") / number(row, "exact_ratio_to_classical");
        assert!((ratio - 1.0).abs() < 1e-3, "{row}");
        assert_error_reaches_the_exact_rate(row, 0.02);
    }
}

/// Far above the reorganization energy the stiff modes of a cold bath move only close to the
/// hop. Elements of one length did not resolve this.
#[test]
fn a_cold_bath_far_in_the_inverted_regime_has_a_rate_close_to_the_exact_one() {
    for (force, temperature, largest) in [("100.0", "30.0", 0.05), ("120.0", "40.0", 0.04)] {
        let changes = [
            (
                "driving_force_kcal_mol = 10.0",
                &*format!("driving_force_kcal_mol = {force}"),
            ),
            ("[300.0]", &*format!("[{temperature}]")),
        ];
        let name = format!("cold-inverted{force}");
        let report = report(&golden_rule(&bath(&name, &changes), &[]));
        assert_near_the_exact_rate(&report["results"][0], largest);
    }
}

/// At 1 K no path of this bath is found on the largest number of elements.
const REFUSED: (&str, &str) = ("modes = 12", "modes = 6");

#[test]
fn a_refused_row_has_no_instanton_rate_and_keeps_the_exact_one() {
    let change = [("[300.0]", "[300.0, 1.0]"), REFUSED];
    let config = bath("refused-in-part", &change);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["results"][0]["status"], "ok");
    let row = &report["results"][1];
    assert_eq!(row["status"], "refused");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("at most 16"), "{reason}");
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
    let output = golden_rule(&bath("refused", &[("[300.0]", "[1.0]"), REFUSED]), &[]);
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(report(&output)["results"][0]["status"], "refused");
}

/// The limit of the address space stands in for a computer with too little memory.
#[test]
#[cfg(target_os = "linux")]
fn a_bath_that_needs_too_much_memory_is_refused_with_the_size() {
    let config = bath("memory", &[("modes = 12", "modes = 3000")]);
    let output = Command::new("sh")
        .args(["-c", "ulimit -v 2000000 && exec \"$0\" golden-rule \"$1\""])
        .arg(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(&config)
        .output()
        .expect("run spectral-instanton");
    assert_eq!(output.status.code(), Some(3));
    let row = &report(&output)["results"][0];
    assert_eq!(row["ln_rate"], Value::Null);
    assert_eq!(row["refusal"]["kind"], "insufficient-memory");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("a path in 3000 coordinates") && reason.contains(" GB of memory, and "),
        "{reason}"
    );
}

#[test]
fn a_configuration_that_cannot_be_used_exits_two_without_a_report() {
    for (name, old, new) in [
        (
            "unknown-key",
            "modes = 12",
            "modes = 12\nstrong_coupling = true",
        ),
        ("unknown-model", "spin-boson", "crystal"),
        ("no-modes", "modes = 12", "modes = 0"),
        ("no-coupling", "coupling_cm1 = 10.0", "coupling_cm1 = 0.0"),
        ("negative-energy", "= 40.0", "= -40.0"),
        ("no-temperature", "[300.0]", "[]"),
        ("negative-temperature", "[300.0]", "[-300.0]"),
        ("schema", "schema_version = 1", "schema_version = 2"),
        (
            "momenta-of-a-bath",
            "temperatures = [300.0]",
            "energies_kcal_mol = [5.0]\nangular_momenta = [1]",
        ),
        ("no-scale", "temperatures = [300.0]", ""),
        (
            "no-energy",
            "temperatures = [300.0]",
            "energies_kcal_mol = []",
        ),
        (
            "endless-energy",
            "temperatures = [300.0]",
            "energies_kcal_mol = [inf]",
        ),
    ] {
        let output = golden_rule(&bath(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

const DEPTHS: &str = "[-2.0, -5.0, -10.0]";

/// Each of these gave a rate of zero or infinity, or ran out of memory.
#[test]
fn an_extreme_value_is_an_error_that_names_it() {
    let assert_named = |config: PathBuf, key: &str, value: &str| {
        let output = golden_rule(&config, &[]);
        assert_eq!(output.status.code(), Some(2), "{key} {value}");
        assert!(output.stdout.is_empty(), "{key} {value}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(key) && error.contains(value), "{error}");
    };
    for (key, old, values) in [
        ("coupling_cm1", "10.0", vec!["1e300", "-1e300", "1e-200"]),
        ("driving_force_kcal_mol", "10.0", vec!["1e300", "-1e300"]),
        ("reorganization_energy_kcal_mol", "40.0", vec!["1e300"]),
        ("cutoff_cm1", "500.0", vec!["1e300"]),
        ("temperatures", "[300.0]", vec!["[300.0, 1e-3]", "[1e30]"]),
    ] {
        for value in values {
            let name = format!("extreme-{key}-{value}");
            let change = (format!("{key} = {old}"), format!("{key} = {value}"));
            let config = bath(&name, &[(&change.0, &change.1)]);
            let named = value.rsplit(' ').next().unwrap();
            assert_named(config, key, named.trim_matches(['[', ']']));
        }
    }
    for value in ["1e300", "1e-200"] {
        let change = format!("coupling_cm1 = {value}");
        let config = lines(
            &format!("extreme-{value}"),
            &[("coupling_cm1 = 10.0", &change)],
        );
        assert_named(config, "coupling_cm1", value);
    }
    let cold = molecule("extreme-cold", &[("[600.0]", "[1e-3]")]);
    assert_named(cold, "temperatures", "1e-3");
    let damped = "oscillator_cm1 = 800.0\nfriction_cm1 = 300.0";
    for (key, old, value) in [
        ("oscillator_cm1", "800.0", "1e300"),
        ("friction_cm1", "300.0", "1e10"),
    ] {
        let change = damped.replace(old, value);
        let config = bath(
            &format!("extreme-{key}"),
            &[("cutoff_cm1 = 500.0", &change)],
        );
        assert_named(config, key, value);
    }
    for (key, old, value) in [
        ("coupling_cm1", "= 45.7", "= 1e-200"),
        ("crossing_height_kcal_mol", "= 14.29968588", "= -1e300"),
        ("reactant_frequencies_cm1", "[848.04", "[1e300"),
        ("crossing_frequencies_cm1", "[670.56", "[1e-300"),
        ("reactant_moments_amu_bohr2", "[12.15054", "[1e300"),
        ("crossing_moments_amu_bohr2", "[12.08498", "[1e-300"),
        ("masses_amu", "[12.0", "[1e-300"),
        ("reactant_gradient_hartree_bohr", "[-0.030285144", "[-1e300"),
        ("product_gradient_hartree_bohr", "[0.022253110", "[1e300"),
        ("temperatures", "[295.0]", "[295.0, 1e30]"),
        ("temperatures", "[295.0]", "[295.0, 1e-3]"),
    ] {
        let config = crossing(&format!("extreme-{key}-{value}"), &[(old, value)]);
        let named = value.rsplit(' ').next().unwrap();
        assert_named(config, key, named.trim_matches(['[', ']']));
    }
    for (key, sizes) in [
        ("reduced_mass_amu", ["1e300", "0.05", "0.05"]),
        ("mean_gradient_hartree_bohr", ["1.3", "1e-300", "0.05"]),
        ("gradient_difference_hartree_bohr", ["1.3", "0.05", "1e300"]),
    ] {
        let [mass, mean, difference] = sizes;
        let slopes = format!(
            "reduced_mass_amu = {mass}\nmean_gradient_hartree_bohr = {mean}\n\
             gradient_difference_hartree_bohr = {difference}\n"
        );
        let value = sizes.iter().find(|size| size.contains('e')).unwrap();
        assert_named(lengths(&format!("extreme-{key}"), &slopes), key, value);
    }
}

#[test]
fn two_lines_have_the_rate_of_the_airy_function_below_the_crossing() {
    let deep = [(DEPTHS, "[-1.0, -2.0, -5.0, -10.0, -40.0, -200.0]")];
    let output = golden_rule(&lines("deep", &deep), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["energy_reference"], "crossing of the two lines");
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 6);
    for row in rows {
        assert_eq!(row["status"], "ok", "{row}");
        for (key, exact) in [
            ("rate_per_s", "exact_rate_per_s"),
            ("cumulative_probability", "exact_cumulative_probability"),
        ] {
            let ratio = number(row, key) / number(row, exact);
            // From two natural units below the crossing the next order of steepest descent
            // takes most of the rest.
            let deep = number(row, "energy_kcal_mol") < -6.0;
            assert!(
                (ratio - 1.0).abs() < if deep { 2e-3 } else { 0.02 },
                "{row}"
            );
        }
        let distance = (number(row, "rate_per_s") / number(row, "exact_rate_per_s")).ln();
        assert!(distance.abs() < number(row, "ln_error"), "{row}");
        assert!(
            number(row, "ln_error")
                < if number(row, "energy_kcal_mol") < -4.0 {
                    0.02
                } else {
                    0.2
                },
            "{row}"
        );
        assert_eq!(row["time_integral_factor"], 1.0);
        assert!((number(row, "product_time_fraction") - 0.4).abs() < 1e-6);
        // k = N w / 2 pi with the vibration at 3000 cm^-1.
        let attempts = number(row, "rate_per_s") / number(row, "cumulative_probability");
        assert!((attempts / (3000.0 * 2.997_924_58e10) - 1.0).abs() < 1e-6);
    }
}

/// Close to the crossing the next order of steepest descent is large.
#[test]
fn two_lines_say_where_the_method_ends() {
    let output = golden_rule(&lines("top", &[(DEPTHS, "[0.0, 3.0]")]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let rows = &report(&output)["results"];
    assert_eq!(rows[0]["status"], "approximate");
    let warning = rows[0]["warning"].as_str().unwrap();
    assert!(warning.contains("steepest descent for N(E)"), "{warning}");
    assert!(number(&rows[0], "next_order") > 0.05);
    let ratio = number(&rows[0], "rate_per_s") / number(&rows[0], "exact_rate_per_s");
    assert!((ratio - 1.0).abs() < 0.05, "{ratio}");
    assert_eq!(rows[1]["status"], "refused");
    assert_eq!(rows[1]["refusal"]["kind"], "above-crossing");
    assert!(rows[1]["rate_per_s"].is_null());
    assert!(number(&rows[1], "exact_rate_per_s") > 0.0);

    let output = golden_rule(&lines("above", &[(DEPTHS, "[3.0]")]), &[]);
    assert_eq!(output.status.code(), Some(3));
}

/// No probability is above 1, so one of the golden rule that is has no place in the report.
#[test]
fn two_lines_with_a_strong_coupling_are_refused() {
    let changes = [
        (DEPTHS, "[-0.5, 3.0]"),
        ("coupling_cm1 = 10.0", "coupling_cm1 = 3000.0"),
    ];
    let output = golden_rule(&lines("strong", &changes), &[]);
    assert_eq!(output.status.code(), Some(3));
    let rows = &report(&output)["results"];
    assert_eq!(rows[0]["refusal"]["kind"], "strong-coupling");
    for row in rows.as_array().unwrap() {
        assert_eq!(row["exact_refusal"]["kind"], "strong-coupling", "{row}");
        for key in ["cumulative_probability", "exact_cumulative_probability"] {
            assert!(row[key].is_null(), "{row}");
        }
    }
}

#[test]
fn two_lines_without_a_vibration_have_a_probability_and_no_rate() {
    let change = [("attempt_frequency_cm1 = 3000.0\n", "")];
    let row = &report(&golden_rule(&lines("no-vibration", &change), &[]))["results"][0];
    assert_eq!(row["status"], "ok");
    assert!(row["warning"].is_null(), "{row}");
    assert!(number(row, "cumulative_probability") > 0.0);
    assert!(row["rate_per_s"].is_null() && row["exact_rate_per_s"].is_null());
}

#[test]
fn two_lines_that_cannot_be_used_exit_two() {
    for (name, old, new) in [
        ("same-sign", "= -60.0", "= 60.0"),
        ("no-mass", "mass_amu = 1.0", "mass_amu = 0.0"),
        (
            "no-line-coupling",
            "coupling_cm1 = 10.0",
            "coupling_cm1 = 0.0",
        ),
        ("no-vibration-energy", "= 3000.0", "= 0.0"),
        (
            "thermal",
            "energies_kcal_mol = [-2.0, -5.0, -10.0]",
            "temperatures = [300.0]",
        ),
    ] {
        let output = golden_rule(&lines(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

#[test]
fn a_bath_has_a_rate_at_a_fixed_energy() {
    let change = [("temperatures = [300.0]", "energies_kcal_mol = [5.0, 0.0]")];
    let config = bath("energy", &change);
    let report = report(&golden_rule(&config, &[]));
    assert_eq!(
        report["energy_reference"],
        "lowest vibrational level of the reactant"
    );
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    let states = number(row, "reactant_states_per_kcal_mol");
    // h in kcal/mol s.
    let from_probability =
        number(row, "cumulative_probability") / (states * 6.626_070_15e-34 * 1.439_326_2e20);
    assert!((number(row, "rate_per_s") / from_probability - 1.0).abs() < 1e-6);
    assert_eq!(row["exact_refusal"]["kind"], "no-exact-result");
    assert_eq!(report["results"][1]["refusal"]["kind"], "no-rate");

    let output = golden_rule(&config, &["--format", "csv"]);
    let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
    let header = reader.headers().unwrap().clone();
    let place = |name: &str| header.iter().position(|item| item == name).unwrap();
    let rows: Vec<_> = reader.records().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 2);
    let rate: f64 = rows[0][place("rate_per_s")].parse().unwrap();
    assert!((rate / number(row, "rate_per_s") - 1.0).abs() < 1e-9);
    assert_eq!(&rows[1][place("refusal_kind")], "no-rate");
    assert_eq!(&header[header.len() - 1], "git_sha");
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

const MOLECULE: &str = include_str!("../examples/config/golden-rule-molecule.toml");
const LIGHT: &str = "1.00782503, 1.00782503, 1.00782503";
const MIXED: &str = "1.00782503, 2.01410178, 2.01410178";

/// The shipped molecule with some of its lines replaced. It still finds its files.
fn molecule(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/");
    let changes: Vec<_> = changes
        .iter()
        .copied()
        .chain([("../../testdata/", files)])
        .collect();
    changed(MOLECULE, &format!("molecule-{name}"), &changes)
}

fn assert_close(what: &str, value: f64, expected: f64, largest: f64) {
    let gap = (value / expected - 1.0).abs();
    assert!(gap < largest, "{what}: {value:e} and {expected:e}");
}

#[test]
fn the_shipped_molecule_has_the_rate_of_three_equal_crossings() {
    let config =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/config/golden-rule-molecule.toml");
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["modes"], 6);
    let molecule = &report["molecule"];
    assert_close(
        "height",
        number(molecule, "crossing_height_kcal_mol"),
        0.5 * 0.3 * 0.36 * 0.36 * 627.509_474,
        1e-8,
    );
    assert_eq!(number(molecule, "crossing_gap_kcal_mol"), 0.0);
    let frequencies = molecule["reactant_frequencies_cm1"].as_array().unwrap();
    assert_eq!(frequencies.len(), 6);

    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row}");
    assert_eq!(row["exact_refusal"]["kind"], "no-exact-result");
    let channels = row["channels"].as_array().unwrap();
    assert_eq!(channels.len(), 1);
    assert_eq!(channels[0]["equivalent_crossings"], 3);
    assert_close(
        "rate",
        number(&channels[0], "rate_per_s"),
        number(row, "rate_per_s"),
        1e-12,
    );
    assert_close(
        "ratio",
        number(row, "rate_per_s") / number(row, "classical_rate_per_s"),
        number(row, "ratio_to_classical"),
        1e-12,
    );
}

/// The six vibrations of the shipped molecule bring its correlation function back.
#[test]
fn a_molecule_whose_correlation_function_comes_back_has_a_warning() {
    let config = molecule("returns", &[]);
    let row = &report(&golden_rule(&config, &[]))["results"][0];
    assert_eq!(row["status"], "approximate");
    assert!(number(row, "correlation_return") > 0.9);
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("comes back"), "{warning}");

    let output = golden_rule(&config, &["--format", "csv"]);
    let mut reader = csv::Reader::from_reader(&output.stdout[..]);
    let header = reader.headers().unwrap().clone();
    let place = header.iter().position(|item| item == "warning").unwrap();
    let rows: Vec<_> = reader.records().map(Result::unwrap).collect();
    assert_eq!(&rows[0][place], warning);
}

/// The function of the cold molecule returns, so the integral over the time says nothing there.
#[test]
fn a_molecule_has_its_ratio_to_the_exact_rate_of_the_harmonic_surfaces() {
    let config = molecule("ratio", &[("[600.0]", "[8000.0, 600.0]")]);
    let rows = &report(&golden_rule(&config, &[]))["results"];
    let ratio = number(&rows[0], "harmonic_ratio_to_exact");
    assert!((ratio - 1.0).abs() < 0.15, "{ratio}");
    let channel = &rows[0]["channels"][0];
    assert_close(
        "channel",
        number(channel, "harmonic_ratio_to_exact"),
        ratio,
        1e-12,
    );
    assert!(rows[1]["harmonic_ratio_to_exact"].is_null());

    let output = golden_rule(&config, &["--format", "csv"]);
    let mut reader = csv::Reader::from_reader(&output.stdout[..]);
    let mut header = reader.headers().unwrap().iter();
    let place = header
        .position(|item| item == "harmonic_ratio_to_exact")
        .unwrap();
    let cells: Vec<_> = reader
        .records()
        .map(|row| row.unwrap()[place].to_string())
        .collect();
    assert_close("csv", cells[0].parse().unwrap(), ratio, 1e-9);
    assert_eq!(cells[1], "");
}

/// The classical limit counts the crossings, the rigid motions and the vibrations of both
/// theories in the same way.
#[test]
fn a_hot_molecule_has_the_classical_rate() {
    let mut last = f64::INFINITY;
    for (name, temperature, largest) in [
        ("hot", "[2000.0]", 0.2),
        ("hotter", "[8000.0]", 0.01),
        ("hottest", "[32000.0]", 0.002),
    ] {
        let config = molecule(name, &[("[600.0]", temperature), (LIGHT, MIXED)]);
        let row = &report(&golden_rule(&config, &[]))["results"][0];
        let above = (number(row, "ratio_to_classical") - 1.0).abs();
        assert!(above < largest && above < last, "{row}");
        last = above;
    }
}

#[test]
fn isotopes_split_the_crossings_and_the_rate_is_their_sum() {
    let config = molecule("mixed", &[(LIGHT, MIXED)]);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let row = &report(&output)["results"][0];
    let channels = row["channels"].as_array().unwrap();
    assert_eq!(channels.len(), 2);
    let mut sum = 0.0;
    for channel in channels {
        let leaves = channel["masses_amu"][1].as_f64().unwrap();
        let count = if leaves < 1.5 { 1 } else { 2 };
        assert_eq!(channel["equivalent_crossings"], count, "{channel}");
        sum += number(channel, "rate_per_s");
    }
    assert_close("sum", sum, number(row, "rate_per_s"), 1e-12);
    // Two paths have no action together.
    assert!(row["action"].is_null() && row["product_time_fraction"].is_null());

    let light = &report(&golden_rule(&molecule("light", &[]), &[]))["results"][0];
    let per_path =
        |channel: &Value| number(channel, "rate_per_s") / number(channel, "equivalent_crossings");
    let of_light = per_path(&light["channels"][0]);
    let deuterium = channels
        .iter()
        .find(|channel| channel["equivalent_crossings"] == 2)
        .unwrap();
    assert!(per_path(deuterium) < 0.5 * of_light);

    let output = golden_rule(&config, &["--format", "csv"]);
    let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
    let header = reader.headers().unwrap().clone();
    let cells = reader.records().next().unwrap().unwrap();
    let place = header.iter().position(|item| item == "rate_per_s").unwrap();
    assert_close("csv", cells[place].parse().unwrap(), sum, 1e-9);
}

#[test]
fn a_molecule_has_a_rate_at_a_fixed_energy() {
    let change = [
        (
            "temperatures = [600.0]",
            "energies_kcal_mol = [8.0, -1.0, 0.5, 25.0]",
        ),
        (LIGHT, MIXED),
    ];
    let output = golden_rule(&molecule("energy-of-molecule", &change), &[]);
    let report = report(&output);
    assert_eq!(
        report["energy_reference"],
        "lowest vibrational level of the reactant"
    );
    let row = &report["results"][0];
    assert_ne!(row["status"], "refused", "{row}");
    // At the higher energy nothing comes back. The error has the integral over the time on the
    // harmonic surfaces and what steepest descent leaves.
    let high = &report["results"][3];
    for row in [row, high] {
        let factor = number(row, "time_integral_factor");
        assert!(factor > 0.5 && factor < 2.0, "{row}");
    }
    let factor = number(high, "time_integral_factor");
    assert!(number(high, "ln_error") > factor.ln().abs(), "{high}");
    assert!(number(high, "ln_error") < 0.5, "{high}");
    assert!(number(row, "correlation_return") > 0.05, "{row}");
    assert!(row["ln_error"].is_null(), "{row}");
    // Four atoms have few levels at this energy.
    let scatter = number(row, "level_scatter");
    let warning = row["warning"].as_str().unwrap_or_default();
    assert!(scatter > 0.0 && scatter < 1.0, "{row}");
    assert_eq!(
        warning.contains("separate levels at this"),
        scatter > 0.05,
        "{row}"
    );
    let channels = row["channels"].as_array().unwrap();
    let sum: f64 = channels.iter().map(|one| number(one, "rate_per_s")).sum();
    assert_close("sum", sum, number(row, "rate_per_s"), 1e-12);
    // h in kcal/mol s.
    let from_probability = number(row, "cumulative_probability")
        / (number(row, "reactant_states_per_kcal_mol") * 6.626_070_15e-34 * 1.439_326_2e20);
    assert_close("k(E)", number(row, "rate_per_s"), from_probability, 1e-6);
    assert_eq!(report["results"][1]["refusal"]["kind"], "no-rate");
    // The quadratic surface of the reactant has its lowest level above this energy.
    let low = &report["results"][2];
    assert_eq!(low["refusal"]["kind"], "no-rate");
    assert_eq!(low["thermal_paths"], 0);
}

/// The product is a straight fall, so the molecule does not come back. Close to the lowest level
/// the levels show one by one, and the exact rate depends on the width of the average.
#[test]
fn the_error_at_a_fixed_energy_has_the_exact_rate_at_the_thermal_width() {
    let falls = changed_point("product", "falls", |point| {
        point["hessian_hartree_bohr2"] = json!(vec![0.0; 144]);
    });
    let shipped = "../../testdata/model_pyramid_product.json";
    let energies = "energies_kcal_mol = [3.0, 6.0, 8.0, 25.0]";
    let changes = [(shipped, &falls[..]), ("temperatures = [600.0]", energies)];
    let config = molecule("every-width", &changes);
    let found = report(&golden_rule(&config, &[]));
    let rows = found["results"].as_array().unwrap();
    let values = |row: &Value, key: &str| -> Vec<f64> {
        let values = row["energy_average"][key].as_array().unwrap().iter();
        values.map(|value| value.as_f64().unwrap()).collect()
    };
    let warning = |row: &Value| row["warning"].as_str().unwrap().to_string();
    for row in &rows[1..] {
        let widths = values(row, "widths_kcal_mol");
        // The gas constant in kcal/mol/K.
        let thermal = 1.987_204e-3 * number(row, "stationary_temperature_k");
        for (width, share) in widths.into_iter().zip([1.0, 0.5, 0.25]) {
            assert_close("width", width, share * thermal, 1e-5);
        }
        let error = number(row, "ln_error");
        let ratios = values(row, "ratios_to_exact");
        let distance = ratios[0].ln().abs();
        assert!(
            error > distance + 0.07 && error < distance + 0.22,
            "{row:#}"
        );
        let most = ratios
            .iter()
            .fold(0.0, |most, ratio: &f64| ratio.ln().abs().max(most));
        let [least, largest] =
            [f64::min, f64::max].map(|ends| ratios.iter().copied().reduce(ends).unwrap());
        let depends = warning(row).contains("depends on the width of the average");
        assert_eq!(depends, (largest / least).ln() > 0.1, "{row:#}");
        let expected = if most < 1.5_f64.ln() {
            "ok"
        } else {
            "approximate"
        };
        assert_eq!(row["status"], expected, "{row:#}");
    }
    // Next to the lowest level the average depends on its window. It says nothing about the rate, so
    // the row has no error, and the estimate is only in the warning.
    let ratios = &rows[0]["energy_average"]["ratios_to_exact"];
    assert!(ratios.as_array().unwrap().iter().any(Value::is_null));
    assert_eq!(rows[0]["status"], "approximate", "{:#}", rows[0]);
    assert!(rows[0]["ln_error"].is_null(), "{:#}", rows[0]);
    assert!(rows[0]["channels"][0]["ln_error"].is_null());
    for part in [
        "depends on its window",
        "no ln_error",
        "without this check is 1.",
    ] {
        assert!(warning(&rows[0]).contains(part), "{:#}", rows[0]);
    }
    // Far above it no width matters.
    let far = values(&rows[3], "ratios_to_exact");
    assert_close("width", far[0], far[2], 0.01);

    let output = golden_rule(&config, &["--format", "csv"]);
    let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
    let header = reader.headers().unwrap().clone();
    let place = |name: &str| header.iter().position(|item| item == name).unwrap();
    let cells: Vec<_> = reader.records().map(Result::unwrap).collect();
    for (column, key) in [
        ("average_widths_kcal_mol", "widths_kcal_mol"),
        ("average_ratios_to_exact", "ratios_to_exact"),
    ] {
        let first = cells[0][place(column)].split(';').count();
        assert_eq!(
            first,
            rows[0]["energy_average"][key].as_array().unwrap().len()
        );
        for (row, cells) in rows.iter().zip(&cells).skip(1) {
            let cell = cells[place(column)].split(';');
            let cell: Vec<f64> = cell.map(|value| value.parse().unwrap()).collect();
            assert_eq!(cell, values(row, key));
        }
    }
}

#[test]
fn energies_and_temperatures_together_give_rows_and_averages() {
    let change = [(
        "temperatures = [600.0]",
        "temperatures = [600.0]\nenergies_kcal_mol = [8.0]\nangular_momenta = [0, 10]",
    )];
    let config = molecule("both-scales", &change);
    let both = report(&golden_rule(&config, &[]));
    let rows = both["results"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1]["angular_momentum"], 10);
    assert!(number(&rows[1], "rate_per_s") < number(&rows[0], "rate_per_s"));
    let alone = report(&golden_rule(&molecule("one-scale", &[]), &[]));
    assert!(alone.get("averages").is_none());
    assert_close(
        "average",
        number(&both["averages"][0], "rate_per_s"),
        number(&alone["results"][0], "rate_per_s"),
        1e-12,
    );
    let lines = csv_lines(&golden_rule(&config, &["--format", "csv"]));
    assert_eq!(lines.len(), 3);
    for (line, row) in lines.iter().zip(rows.iter().chain([&both["averages"][0]])) {
        for key in [
            "energy_kcal_mol",
            "temperature_k",
            "angular_momentum",
            "rate_per_s",
        ] {
            assert_eq!(line[key].parse().ok(), row[key].as_f64(), "{key}");
        }
    }
}

/// A rotating body takes a part of the energy, and at the crossing point it has about as many
/// states as at the minimum.
#[test]
fn a_fixed_energy_can_contain_the_rotation() {
    let energy = ("temperatures = [600.0]", "energies_kcal_mol = [8.0]");
    let turning = (
        "coupling_cm1 = 10.0",
        "coupling_cm1 = 10.0\nrotation = true",
    );
    let still = report(&golden_rule(&molecule("still", &[energy]), &[]));
    let turning = report(&golden_rule(&molecule("turning", &[energy, turning]), &[]));
    let [still, turning] = [&still, &turning].map(|report| &report["results"][0]);
    assert!(number(turning, "rate_per_s") < number(still, "rate_per_s"));
    let states = "reactant_states_per_kcal_mol";
    assert!(number(turning, states) > 100.0 * number(still, states));
    assert!(turning.get("angular_momentum").is_none());
}

/// Atoms this heavy are classical. The exact rate is the microcanonical integral over the whole
/// surfaces of the model, from an independent program. The files have their second order only.
#[test]
fn the_error_at_a_fixed_energy_holds_what_the_instanton_misses() {
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/heavy_triatomic");
    let config = changed(
        &format!(
            r#"
schema_version = 1
energies_kcal_mol = [18.455777288065146]
[system]
name = "heavy"
[model]
kind = "molecule"
rotation = true
masses_amu = [1960000.0, 4210000.0, 9473000.0]
coupling_cm1 = 21.947463136319698
[model.surfaces]
kind = "quadratic"
minimum = "{files}_minimum.json"
reactant = "{files}_reactant.json"
product = "{files}_product.json"
"#
        ),
        "heavy-triatomic",
        &[],
    );
    let found = report(&golden_rule(&config, &[]));
    let row = &found["results"][0];
    let off = (number(row, "rate_per_s").ln() - 22.923_896).abs();
    assert_eq!(row["status"], "ok", "{row:#}");
    assert!(off > 0.03 && off < number(row, "ln_error"), "{row:#}");
}

/// The exact values are the first pass of the golden rule of these surfaces with the kinetic
/// energy of the atoms in space, which has the coupling of the vibrations to the rotation. The
/// rate has the counted levels of the reactant. The molecule comes back to the crossing point, so
/// the row itself has no error.
#[test]
fn a_turning_molecule_has_the_exact_rate_just_above_its_lowest_level() {
    let change = [
        ("temperatures = [600.0]", "energies_kcal_mol = [1.65, 1.8]"),
        (
            "coupling_cm1 = 10.0",
            "coupling_cm1 = 10.0\nrotation = true",
        ),
    ];
    let output = golden_rule(&molecule("just-above", &change), &[]);
    let found = report(&output);
    let row = &found["results"][0];
    let off = (number(row, "rate_per_s") / 9.76e7).ln();
    let error = number(&row["without_lowest_levels"], "ln_error");
    assert!(off.abs() < error, "{row:#}");
    for (row, exact) in [(0, 0.006_10), (1, 0.015_71)] {
        let smooth = &found["results"][row]["without_lowest_levels"];
        let error = number(smooth, "ln_error");
        let off = (number(smooth, "cumulative_probability") / exact).ln();
        assert!(off.abs() < error && error < 0.6, "{smooth}");
    }
}

#[test]
fn an_energy_just_above_the_lowest_level_is_too_low_for_a_path() {
    // The quadratic surface of the reactant has its lowest level at 1.622 kcal/mol,
    // with the frequencies that it has at its minimum in space.
    for (name, energies, model, above) in [
        (
            "low-energy",
            "energies_kcal_mol = [1.64, 1.65]",
            "coupling_cm1 = 10.0",
            "0.028",
        ),
        (
            "low-rotation",
            "energies_kcal_mol = [1.625, 1.63]",
            "coupling_cm1 = 10.0\nrotation = true",
            "0.008",
        ),
    ] {
        let change = [
            ("temperatures = [600.0]", energies),
            ("coupling_cm1 = 10.0", model),
        ];
        let output = golden_rule(&molecule(name, &change), &[]);
        assert_eq!(output.status.code(), Some(3), "{name}");
        let found = report(&output);
        // The paths of the lowest level are those of the first row.
        assert!(found["results"][0]["thermal_paths"].as_u64() > Some(0));
        let row = &found["results"][1];
        assert!(row["without_lowest_levels"].is_object(), "{row}");
        assert_eq!(row["refusal"]["kind"], "no-rate", "{row}");
        let reason = row["refusal"]["reason"].as_str().unwrap();
        let place = format!("too low for a path: it is {above} kcal/mol above");
        assert!(reason.contains(&place), "{reason}");
        assert_eq!(row["thermal_paths"], 0);
    }
}

#[test]
fn the_height_of_the_crossing_can_come_from_another_method() {
    let height = "kind = \"quadratic\"\ncrossing_height_kcal_mol = 9.0";
    let config = molecule("height", &[("kind = \"quadratic\"", height)]);
    let report = report(&golden_rule(&config, &[]));
    let used = number(&report["molecule"], "crossing_height_kcal_mol");
    assert_close("height", used, 9.0, 1e-9);
}

#[test]
fn a_crossing_that_is_not_above_the_minimum_is_an_error_that_names_the_key() {
    for height in ["0.0", "-5.0", "nan", "inf", "1e300"] {
        let lines = format!("kind = \"quadratic\"\ncrossing_height_kcal_mol = {height}");
        let config = molecule("low", &[("kind = \"quadratic\"", &lines)]);
        let output = golden_rule(&config, &[]);
        assert_eq!(output.status.code(), Some(2), "{height}");
        let errors = String::from_utf8_lossy(&output.stderr);
        let value = height.to_lowercase().replace("nan", "NaN");
        let named = format!("model.surfaces.crossing_height_kcal_mol is {value} kcal/mol");
        assert!(errors.contains(&named), "{errors}");
    }
    let high = changed_point("minimum", "high", |point| {
        let energy = point["energy_hartree"].as_f64().unwrap();
        point["energy_hartree"] = json!(energy + 0.05);
    });
    let config = molecule(
        "high",
        &[("../../testdata/model_pyramid_minimum.json", &high)],
    );
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("is -19.18 kcal/mol above"));
}

/// The crossing point with the energy of the minimum and no force, which looks like a minimum. Its
/// place and its axes in space do not matter, and neither do the last decimals.
#[test]
fn a_minimum_that_is_a_copy_of_the_crossing_point_exits_two_with_what_to_do() {
    let error = |name: &str, change: &dyn Fn(&mut Vec<f64>, &mut Vec<f64>)| {
        let copy = changed_point("reactant", name, |point| {
            let list = |key: &str| serde_json::from_value(point[key].clone()).unwrap();
            let (mut place, mut slope) = (list("coordinates_bohr"), list("gradient_hartree_bohr"));
            change(&mut place, &mut slope);
            point["coordinates_bohr"] = json!(place);
            point["gradient_hartree_bohr"] = json!(slope);
            point["energy_hartree"] = json!(0.0);
        });
        let shipped = "../../testdata/model_pyramid_minimum.json";
        let output = golden_rule(&molecule(name, &[(shipped, &copy)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let same = "model.surfaces.minimum and model.surfaces.reactant have the same geometry";
    let texts = [
        error("copied", &|_, slope| slope.fill(0.0)),
        error("copied-with-few-decimals", &|place, slope| {
            place[3] += 1e-4;
            slope.fill(0.0);
        }),
        error("copied-and-turned", &|place, slope| {
            for atom in place.chunks_mut(3) {
                atom.rotate_right(1);
                atom[0] += 2.0;
            }
            slope.fill(0.0);
        }),
    ];
    for text in texts {
        assert!(text.contains(same), "{text}");
        assert!(text.contains("9.9e-2 in the second"), "{text}");
        assert!(text.contains("Optimize the geometry"), "{text}");
    }
    let own_force = error("copied-with-its-force", &|_, _| {});
    assert!(!own_force.contains(same), "{own_force}");
    let elsewhere = error("no-copy", &|place, slope| {
        place[3] += 1e-2;
        slope[0] = 0.0;
        slope[3] = 0.0;
    });
    assert!(!elsewhere.contains(same), "{elsewhere}");
}

/// The rate leaves out what moves or turns the whole molecule.
#[test]
fn a_molecule_with_a_net_force_has_a_warning_that_states_its_size() {
    let warning = |state: &str, name: &str, push: [f64; 12]| {
        let file = changed_point(state, name, |point| {
            for (value, push) in point["gradient_hartree_bohr"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .zip(push)
            {
                *value = json!(value.as_f64().unwrap() + push);
            }
        });
        let shipped = format!("../../testdata/model_pyramid_{state}.json");
        let report = report(&golden_rule(&molecule(name, &[(&shipped, &file)]), &[]));
        let row = &report["results"][0];
        assert_eq!(row["status"], "approximate", "{row}");
        row["warning"].as_str().unwrap().to_string()
    };
    let force = |size: f64| std::array::from_fn(|i| if i % 3 == 0 { 0.25 * size } else { 0.0 });
    for (state, place) in [
        ("minimum", "the reactant at its minimum"),
        ("reactant", "the reactant at the crossing point"),
        ("product", "the product at the crossing point"),
    ] {
        let text = warning(state, &format!("pushed-{state}"), force(0.01));
        let named = format!("{place} has a net force of 1.0e-2 hartree/bohr");
        assert!(text.contains(&named), "{text}");
        let text = warning(state, &format!("touched-{state}"), force(1e-4));
        assert!(!text.contains("net force"), "{text}");
    }
    let mut turn = [0.0; 12];
    (turn[4], turn[7]) = (0.02, -0.02);
    let text = warning("product", "turned", turn);
    assert!(text.contains("a net torque of 5.4e-2 hartree"), "{text}");
}

/// The product has the larger torque, and the minimum has the larger rigid part of the gradient,
/// which is what the limit is for.
#[test]
fn the_warning_of_a_net_force_names_the_gradient_that_is_furthest_above_the_limit() {
    let minimum = pushed("minimum", "furthest-minimum", 0, 0.01);
    let product = pushed("product", "furthest-product", 4, 0.006);
    let changes = [
        ("../../testdata/model_pyramid_minimum.json", &minimum[..]),
        ("../../testdata/model_pyramid_product.json", &product[..]),
    ];
    let report = report(&golden_rule(&molecule("furthest", &changes), &[]));
    let text = report["results"][0]["warning"].as_str().unwrap();
    let named = "the reactant at its minimum has a net force of 1.0e-2 hartree/bohr";
    assert!(text.contains(named), "{text}");
}

/// The rigid part of this gradient is below the limit with the masses in the order of the
/// configuration, and above it with those of the crossing where the light atom is elsewhere.
#[test]
fn the_warning_of_a_net_force_takes_the_masses_of_every_crossing() {
    let reactant = pushed("reactant", "isotope-reactant", 3, 0.0021);
    let shipped = "../../testdata/model_pyramid_reactant.json";
    let config = molecule("isotope-push", &[(LIGHT, MIXED), (shipped, &reactant)]);
    let report = report(&golden_rule(&config, &[]));
    let text = report["results"][0]["warning"].as_str().unwrap();
    assert!(text.contains("a net force of 2.1e-3"), "{text}");
}

/// A shipped file with one component of its gradient changed.
fn pushed(state: &str, name: &str, component: usize, push: f64) -> String {
    changed_point(state, name, |point| {
        let value = &mut point["gradient_hartree_bohr"][component];
        *value = json!(value.as_f64().unwrap() + push);
    })
}

/// A copy of a shipped file with a change, and its path.
fn changed_point(state: &str, name: &str, change: impl Fn(&mut Value)) -> String {
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/");
    let text = std::fs::read_to_string(format!("{files}model_pyramid_{state}.json")).unwrap();
    let mut point = serde_json::from_str(&text).unwrap();
    change(&mut point);
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-rule-{name}.json"));
    std::fs::write(&path, point.to_string()).unwrap();
    path.to_str().unwrap().to_string()
}

#[test]
fn a_molecule_that_cannot_be_used_exits_two() {
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/");
    let short = Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden-rule-short.json");
    let text = std::fs::read_to_string(format!("{files}model_pyramid_product.json")).unwrap();
    std::fs::write(&short, text.replace("\"N\", ", "")).unwrap();
    let other = Path::new(env!("CARGO_TARGET_TMPDIR")).join("golden-rule-other.json");
    std::fs::write(&other, text.replace("\"N\"", "\"P\"")).unwrap();
    let product = "../../testdata/model_pyramid_product.json";
    for (name, old, new) in [
        ("few-masses", LIGHT, "1.00782503, 1.00782503"),
        ("no-mass-of-an-atom", LIGHT, "0.0, 1.00782503, 1.00782503"),
        ("no-file", "pyramid_product", "pyramid_nothing"),
        ("no-minimum", "pyramid_minimum", "pyramid_reactant"),
        ("other-place", "pyramid_product", "pyramid_minimum"),
        ("short-lists", product, short.to_str().unwrap()),
        ("other-atoms", product, other.to_str().unwrap()),
        ("no-molecule-coupling", "= 10.0", "= 0.0"),
        ("unknown-surface", "\"quadratic\"", "\"cubic\""),
    ] {
        let output = golden_rule(&molecule(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

/// The time integral of one state with itself has no maximum, and rounding decided on a rate.
#[test]
fn one_state_twice_exits_two() {
    let config = molecule("one-state", &[("pyramid_product", "pyramid_reactant")]);
    let output = golden_rule(&config, &[]);
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("one state"), "{error}");
}

/// Without an engine the shipped files still have to be complete.
#[test]
fn the_methoxy_examples_differ_in_their_masses_only() {
    let [light, mixed] = [
        include_str!("../examples/config/golden-rule-ch3o.toml"),
        include_str!("../examples/config/golden-rule-chd2o.toml"),
    ];
    assert_ne!(light, mixed);
    assert_eq!(light.replace(LIGHT, MIXED), mixed);
}

/// The shipped file of one state with its Hessian changed.
fn with_hessian(state: &str, name: &str, change: impl Fn(usize, usize, f64) -> f64) -> PathBuf {
    let files = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/");
    let text = std::fs::read_to_string(format!("{files}model_pyramid_{state}.json")).unwrap();
    let mut point: Value = serde_json::from_str(&text).unwrap();
    let entries = point["hessian_hartree_bohr2"].as_array_mut().unwrap();
    let d = entries.len().isqrt();
    for (i, entry) in entries.iter_mut().enumerate() {
        *entry = change(i / d, i % d, entry.as_f64().unwrap()).into();
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("golden-rule-{name}.json"));
    std::fs::write(&path, point.to_string()).unwrap();
    path
}

/// The energy has the symmetric part of the matrix only, so one triangle is another surface.
#[test]
fn a_hessian_with_one_triangle_exits_two() {
    let upper = |row, column, h| if row <= column { h } else { 0.0 };
    let lower = |row, column, h| if row >= column { h } else { 0.0 };
    for state in ["minimum", "reactant", "product"] {
        let files = [
            with_hessian(state, &format!("{state}-upper"), upper),
            with_hessian(state, &format!("{state}-lower"), lower),
        ];
        for file in files {
            let shipped = format!("../../testdata/model_pyramid_{state}.json");
            let name = file.file_stem().unwrap().to_str().unwrap();
            let config = molecule(name, &[(&shipped, file.to_str().unwrap())]);
            let output = golden_rule(&config, &[]);
            assert_eq!(output.status.code(), Some(2), "{name}");
            assert!(output.stdout.is_empty(), "{name}");
            let error = String::from_utf8_lossy(&output.stderr);
            assert!(error.contains("one triangle only"), "{name}: {error}");
        }
    }
}

#[test]
fn a_small_asymmetry_of_a_hessian_does_not_change_the_rate() {
    let rate = |changes: &[(&str, &str)], name| {
        let output = golden_rule(&molecule(name, changes), &[]);
        number(&report(&output)["results"][0], "ln_rate")
    };
    let noisy = |row: usize, column: usize, h| h + 1e-3 * f64::from(row.cmp(&column) as i8);
    let file = with_hessian("reactant", "reactant-noisy", noisy);
    let shipped = "../../testdata/model_pyramid_reactant.json";
    let (exact, noisy) = (
        rate(&[], "symmetric"),
        rate(&[(shipped, file.to_str().unwrap())], "noisy"),
    );
    assert!((noisy - exact).abs() < 1e-9, "{noisy} and {exact}");
}

const CROSSING: &str = include_str!("../examples/config/golden-rule-crossing-point.toml");

fn crossing(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    changed(CROSSING, &format!("crossing-{name}"), changes)
}

/// A mass that does not belong to the gradients of the shipped example.
const OTHER_MASS: (&str, &str) = (
    "coupling_cm1 = 45.7",
    "coupling_cm1 = 45.7\nreduced_mass_amu = 2.5",
);

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).unwrap()
}

/// The shipped example without the lines from the masses of the atoms to the coupling.
fn lengths(name: &str, slopes: &str) -> PathBuf {
    let start = CROSSING.find("masses_amu").unwrap();
    let end = CROSSING.find("coupling_cm1").unwrap();
    crossing(name, &[(&CROSSING[start..end], slopes)])
}

#[test]
fn the_gradients_give_the_mass_of_the_shipped_crossing_point() {
    let output = golden_rule(&crossing("gradients", &[]), &[]);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty(), "{}", stderr(&output));
    let report = report(&output);
    let point = &report["crossing_point"];
    for (key, expected, tolerance) in [
        ("reduced_mass_amu", 4.202_821_3, 1e-6),
        ("matching_mass_amu", 4.202_821_3, 1e-6),
        ("mean_gradient_hartree_bohr", 0.081_903_265_91, 1e-4),
        ("gradient_difference_hartree_bohr", 0.165_756_391_7, 1e-7),
    ] {
        assert_close(key, number(point, key), expected, tolerance);
    }
    assert!(point["mass_warning"].is_null());
    let level = number(point, "lowest_level_kcal_mol");
    assert_close("level", level, 4498.0 / 349.7551, 1e-3);
    let average = &report["averages"][0];
    let weak = number(average, "weak_coupling_rate_per_s");
    assert_close("weak coupling", weak, 1.151e5, 1e-3);
    let landau_zener = number(average, "landau_zener_rate_per_s");
    assert_close("Landau-Zener", landau_zener, 20.38, 1e-3);
    assert_eq!(average["instanton_refusal"]["kind"], "below-lowest-level");
    assert!(average["refusal"].is_null());

    let rows = report["results"].as_array().unwrap();
    for row in rows {
        let below = number(row, "energy_kcal_mol") < level;
        assert_eq!(number(row, "landau_zener_rate_per_s") == 0.0, below);
    }
    for row in &rows[2..] {
        assert_eq!(row["instanton_status"], "ok");
        let rate = number(row, "weak_coupling_rate_per_s");
        assert_close("instanton", number(row, "instanton_rate_per_s"), rate, 0.05);
    }
}

#[test]
fn a_cold_crossing_point_has_no_average_over_a_continuous_energy() {
    let change = ("temperatures = [295.0]", "temperatures = [295.0, 1.0]");
    let report = report(&golden_rule(&crossing("cold", &[change]), &[]));
    let averages = report["averages"].as_array().unwrap();
    assert!(averages[0]["refusal"].is_null());
    let cold = &averages[1];
    assert_eq!(cold["refusal"]["kind"], "no-rate", "{cold}");
    let reason = cold["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("temperature is too low"), "{reason}");
    assert!(cold["weak_coupling_rate_per_s"].is_null());
    assert!(cold["landau_zener_rate_per_s"].is_null());
}

#[test]
fn a_mass_that_does_not_belong_to_the_gradients_has_a_warning() {
    let warmer = ("temperatures = [295.0]", "temperatures = [400.0]");
    let output = golden_rule(&crossing("other-mass", &[OTHER_MASS, warmer]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let point = &report["crossing_point"];
    assert_eq!(number(point, "reduced_mass_amu"), 2.5);
    let warning = point["mass_warning"].as_str().unwrap();
    assert!(warning.contains("2.5 amu") && warning.contains("4.2028 amu"));
    assert!(stderr(&output).contains(warning));
    // A lighter coordinate tunnels more than the shipped one with its 4.6e5.
    let weak = number(&report["averages"][0], "weak_coupling_rate_per_s");
    assert!(weak > 1.5e6, "{weak}");
}

/// The lengths of the gradients have the same rates, but nothing to compare the mass with.
#[test]
fn the_mass_next_to_lengths_is_not_checked() {
    let slopes = "reduced_mass_amu = 4.2028213\nmean_gradient_hartree_bohr = 0.08190326591\ngradient_difference_hartree_bohr = 0.1657563917\n";
    let output = golden_rule(&lengths("lengths", slopes), &[]);
    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).contains("the mass of 4.2028213 amu was not checked"));
    let short = report(&output);
    assert!(short["crossing_point"]["matching_mass_amu"].is_null());
    let whole = report(&golden_rule(&crossing("whole", &[]), &[]));
    let [short, whole] =
        [&short, &whole].map(|report| number(&report["averages"][0], "weak_coupling_rate_per_s"));
    assert_close("weak coupling", short, whole, 1e-3);
}

#[test]
fn symmetry_numbers_multiply_every_rate_of_a_crossing_point() {
    let one_energy = (
        "[2.0, 4.0, 6.0, 10.0, 14.0, 20.0, 40.0]",
        "[20.0]\nangular_momenta = [0, 20]",
    );
    let symmetry = (
        "coupling_cm1 = 45.7",
        "coupling_cm1 = 45.7\nreactant_symmetry_number = 6\ncrossing_symmetry_number = 4\ncrossing_optical_isomers = 2",
    );
    let single = report(&golden_rule(&crossing("single", &[one_energy]), &[]));
    let three = report(&golden_rule(
        &crossing("three", &[one_energy, symmetry]),
        &[],
    ));
    assert_eq!(number(&three["crossing_point"], "path_degeneracy"), 3.0);
    let row = |report: &Value, index: usize| report["results"][index].clone();
    for key in [
        "weak_coupling_rate_per_s",
        "landau_zener_rate_per_s",
        "instanton_rate_per_s",
    ] {
        for index in [0, 1] {
            let [one, all] = [&single, &three].map(|report| number(&row(report, index), key));
            assert_close(key, all, 3.0 * one, 1e-12);
        }
        assert!(number(&row(&single, 1), key) < number(&row(&single, 0), key));
    }
    assert_eq!(row(&single, 1)["angular_momentum"], 20);
    let [one, all] =
        [&single, &three].map(|report| number(&report["averages"][0], "weak_coupling_rate_per_s"));
    assert_close("average", all, 3.0 * one, 1e-12);
}

/// Both hands of a chiral reactant share a planar crossing point.
#[test]
fn a_chiral_reactant_halves_every_rate_of_a_crossing_point() {
    let coupling = "coupling_cm1 = 45.7";
    let with = |name: &str, isomers: &str| {
        let changed = format!("{coupling}\n{isomers}");
        report(&golden_rule(&crossing(name, &[(coupling, &changed)]), &[]))
    };
    let one = with("one-form", "");
    let chiral = with("two-hands", "reactant_optical_isomers = 2");
    assert_eq!(number(&chiral["crossing_point"], "path_degeneracy"), 0.5);
    for key in ["weak_coupling_rate_per_s", "landau_zener_rate_per_s"] {
        let [one, half] = [&one, &chiral].map(|report| number(&report["averages"][0], key));
        assert_close(key, half, 0.5 * one, 1e-12);
    }
    let both = "reactant_optical_isomers = 2\ncrossing_optical_isomers = 2";
    let both = with("both-chiral", both);
    assert_eq!(number(&both["crossing_point"], "path_degeneracy"), 1.0);
}

/// The lines of a CSV report by the names of their columns.
fn csv_lines(output: &Output) -> Vec<HashMap<String, String>> {
    assert_eq!(output.status.code(), Some(0), "{}", stderr(output));
    let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
    reader.deserialize().map(Result::unwrap).collect()
}

/// The averages of the shipped example are below its rows, and no value differs from the JSON.
#[test]
fn the_csv_of_a_crossing_point_has_the_averages() {
    let config = crossing("csv-both", &[]);
    let report = report(&golden_rule(&config, &[]));
    let rows = report["results"].as_array().unwrap().iter();
    let rows: Vec<&Value> = rows.chain(report["averages"].as_array().unwrap()).collect();
    let lines = csv_lines(&golden_rule(&config, &["--format", "csv"]));
    assert_eq!(lines.len(), rows.len());
    for (line, row) in lines.iter().zip(rows) {
        for (key, value) in row.as_object().unwrap() {
            let cell = |key: &str| line[key].as_str();
            match value {
                _ if key == "wall_seconds" => {}
                Value::Object(refusal) => {
                    assert_eq!(cell(&format!("{key}_kind")), refusal["kind"]);
                    assert_eq!(cell(&format!("{key}_reason")), refusal["reason"]);
                }
                Value::Null if key.ends_with("refusal") => {
                    assert_eq!(cell(&format!("{key}_kind")), "", "{key}");
                }
                Value::Null => assert_eq!(cell(key), "", "{key}"),
                Value::Number(number) => assert_eq!(cell(key).parse().ok(), number.as_f64()),
                _ => assert_eq!(cell(key), value.as_str().unwrap()),
            }
        }
    }
}

#[test]
fn a_crossing_point_has_one_table_in_csv() {
    for (name, removed, column) in [
        (
            "csv-energies",
            "temperatures = [295.0]\n",
            "landau_zener_rate_per_s",
        ),
        (
            "csv-temperatures",
            "energies_kcal_mol = [2.0, 4.0, 6.0, 10.0, 14.0, 20.0, 40.0]\n",
            "temperature_k",
        ),
    ] {
        let config = crossing(name, &[(removed, "")]);
        let output = golden_rule(&config, &["--format", "csv"]);
        assert_eq!(output.status.code(), Some(0), "{name}");
        let mut reader = csv::Reader::from_reader(output.stdout.as_slice());
        let header = reader.headers().unwrap().clone();
        assert!(header.iter().any(|item| item == column), "{name}");
        assert_eq!(&header[header.len() - 1], "git_sha");
        assert!(reader.records().all(|record| record.is_ok()));
    }
}

#[test]
fn a_crossing_point_that_cannot_be_used_exits_two() {
    for (name, old, new) in [
        (
            "no-mass",
            OTHER_MASS.0,
            "coupling_cm1 = 45.7\nreduced_mass_amu = 0.0",
        ),
        ("no-atom", "[12.0, 1.0", "[0.0, 1.0"),
        ("few-atoms", "[12.0, 1.0", "[1.0"),
        (
            "few-gradients",
            "    [-0.026004342, 0.024452360, -0.023572481],\n",
            "",
        ),
        (
            "one-gradient",
            "product_gradient_hartree_bohr",
            "reactant_gradient",
        ),
        (
            "both-slopes",
            "coupling_cm1 = 45.7",
            "coupling_cm1 = 45.7\nmean_gradient_hartree_bohr = 0.08",
        ),
        ("many-vibrations", "2855.30, ", ""),
        ("no-vibration", "670.56", "0.0"),
        (
            "one-body",
            "reactant_moments_amu_bohr2 = [12.15054, 59.52699, 59.53090]\n",
            "",
        ),
        ("linear", "[12.08498,", "[0.0,"),
        (
            "no-symmetry",
            "coupling_cm1 = 45.7",
            "coupling_cm1 = 45.7\ncrossing_symmetry_number = 0",
        ),
        (
            "no-momentum",
            "temperatures =",
            "angular_momenta = []\ntemperatures =",
        ),
    ] {
        let output = golden_rule(&crossing(name, &[(old, new)]), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(!output.stderr.is_empty(), "{name}");
    }
}

#[test]
fn lengths_without_a_usable_mass_or_slope_exit_two() {
    let both = |mean: f64| {
        format!(
            "mean_gradient_hartree_bohr = {mean}\ngradient_difference_hartree_bohr = 0.1657563917\n"
        )
    };
    let mass = "reduced_mass_amu = 4.2\n";
    for (name, slopes, word) in [
        ("lengths-only", both(0.08), "reduced_mass_amu is missing"),
        (
            "negative-length",
            mass.to_owned() + &both(-0.08),
            "mean_gradient_hartree_bohr",
        ),
        (
            "mass-only",
            mass.to_owned(),
            "the slopes of a crossing point",
        ),
    ] {
        let output = golden_rule(&lengths(name, &slopes), &[]);
        assert_eq!(output.status.code(), Some(2), "{name}");
        assert!(
            stderr(&output).contains(word),
            "{name}: {}",
            stderr(&output)
        );
    }
}
