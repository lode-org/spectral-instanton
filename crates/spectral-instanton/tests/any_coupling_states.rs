//! The `any-coupling` command for models with many coordinates.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Value};

const BATH: &str = include_str!("../examples/config/any-coupling-bath.toml");
const DRIVING_FORCE: &str = "driving_force_kcal_mol = 0.0";
const FACTORS: &str = "coupling_factors = [0.1, 1.0, 2.51, 3.16]";

fn any_coupling(config: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("any-coupling")
        .arg(config)
        .args(arguments)
        .output()
        .expect("run spectral-instanton")
}

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

/// The shipped bath with some of its lines replaced.
fn bath(name: &str, changes: &[(&str, &str)]) -> PathBuf {
    let mut text = BATH.to_string();
    for (old, new) in changes {
        assert!(text.contains(old), "{old} is not in the shipped file");
        text = text.replace(old, new);
    }
    let path = folder(name).join("config.toml");
    std::fs::write(&path, text).unwrap();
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

/// The exact rates are those of the hierarchical equations of motion in the supporting
/// information of Lawrence, Fletcher, Lindoy and Manolopoulos, doi:10.1063/1.5116800.
#[test]
fn the_shipped_bath_has_the_exact_rates_inside_its_error_bars() {
    let output = any_coupling(&bath("shipped", &[]), &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["model"], "spin-boson");
    assert_eq!(report["modes"], 14);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), 4);
    for (row, exact) in rows.iter().zip([-8.00, -5.98, -5.10, -4.84]) {
        assert_eq!(row["status"], "ok", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.2, "{row}");
        assert_eq!(row["golden_rule_method"], "exact");
        let parts = row["errors"].as_object().unwrap().values();
        let squares: f64 = parts.map(|part| part.as_f64().unwrap().powi(2)).sum();
        assert!((squares.sqrt() / error - 1.0).abs() < 1e-12, "{row}");
    }
    // The golden rule at a weak coupling, and between the limits at a strong one.
    assert!(number(&rows[0], "adiabatic_weight") < 1e-3);
    assert!(number(&rows[0], "log10_error") < 0.01);
    for key in ["log10_golden_rule", "log10_lower_surface"] {
        assert!(number(&rows[3], "log10_reduced_rate") < number(&rows[3], key) + 0.15);
    }
}

/// A well of one coordinate as a file of diabatic states, in units of its frequency.
fn double_well(name: &str, crossings: Value, temperature: f64, factors: &[f64]) -> PathBuf {
    let frequency = 0.005;
    let stiffness = 1_822.888_486 * frequency * frequency;
    let centre = 4.0 / (1_822.888_486_f64 * frequency).sqrt();
    let well = |name: &str, side: f64| {
        json!({
            "name": name,
            "energy_hartree": [
                {"coefficient": 0.5 * stiffness, "powers": {"x": 2}},
                {"coefficient": -side * stiffness * centre, "powers": {"x": 1}},
                {"coefficient": 0.5 * stiffness * centre * centre},
            ],
            "minima_bohr": [[side * centre]],
        })
    };
    let file = json!({
        "coordinates": ["x"],
        "states": [well("a", -1.0), well("b", 1.0)],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [{"coefficient": frequency}],
            "crossings_bohr": crossings,
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = [{temperature}]\ncoupling_factors = {factors:?}\n\
         [system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// The exact rates are those of the command for a model with one coordinate, over the
/// harmonic partition function of the reactant on the lower surface.
#[test]
fn a_double_well_from_a_file_has_its_exact_rates_at_all_couplings() {
    let temperature = 0.005 / (6.0 * 3.166_811_563e-6);
    let factors = [1e-4, 0.25, 0.5, 1.0, 3.0, 5.0];
    let config = double_well("double-well", json!([[0.0]]), temperature, &factors);
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    assert_eq!(report["states"]["crossings"].as_array().unwrap().len(), 1);
    let rows = report["results"].as_array().unwrap();
    let exact = [-19.628, -12.825, -12.200, -11.506, -9.621, -7.532];
    assert_eq!(rows.len(), exact.len());
    for (row, exact) in rows.iter().zip(exact) {
        assert_eq!(row["status"], "ok", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.2, "{exact}: {row}");
        assert!(distance < 0.03, "{exact}: {row}");
    }
}

/// A harmonic well and a line that falls to an open product, with a coupling that grows
/// across the path. The mode across has 1.3 at the saddle and 3 in the well, in units of the
/// frequency along it.
fn stiffening_mode(name: &str, betas: &[f64]) -> PathBuf {
    let frequency = 0.005;
    let mass: f64 = 1_822.888_486;
    let length = 1.0 / (mass * frequency).sqrt();
    let term = |value: f64, name: &str, power: i32| {
        json!({
            "coefficient": value * frequency / length.powi(power),
            "powers": if power == 0 { json!({}) } else { json!({ name: power }) },
        })
    };
    let [crossing, fall, across] = [4.0, 3.5, 3.0];
    let bend = term(0.5 * across * across, "y", 2);
    let height = 0.5 * crossing * crossing + fall * crossing;
    let file = json!({
        "coordinates": ["x", "y"],
        "states": [
            {
                "name": "a",
                "energy_hartree": [term(0.5, "x", 2), bend],
                "minima_bohr": [[0.0, 0.0]],
            },
            {
                "name": "b",
                "energy_hartree": [term(height, "x", 0), term(-fall, "x", 1), bend],
            },
        ],
        "couplings": [{
            "between": ["a", "b"],
            "energy_hartree": [term(2.5, "y", 0), term(3.66, "y", 2)],
            "crossings_bohr": [[crossing * length, 0.0]],
        }],
    });
    let folder = folder(name);
    std::fs::write(folder.join("states.json"), file.to_string()).unwrap();
    let temperatures: Vec<f64> = betas
        .iter()
        .map(|beta| frequency / (beta * 3.166_811_563e-6))
        .collect();
    let config = folder.join("config.toml");
    let text = format!(
        "temperatures = {temperatures:?}\ncoupling_factors = [1.0]\n\
         [system]\nname = \"{name}\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [1.0, 1.0]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"a\"\nproduct = \"b\"\n"
    );
    std::fs::write(&config, text).unwrap();
    config
}

/// The exact rates are from the scattering of both states in both coordinates, over the levels
/// of the well.
#[test]
fn a_mode_that_stiffens_along_the_orbit_has_its_exact_rates_inside_the_error_bars() {
    let exact = [
        (2.4825, -5.548),
        (2.8962, -6.221),
        (3.0341, -6.436),
        (3.1720, -6.645),
        (3.3099, -6.848),
    ];
    let config = stiffening_mode("stiffening-mode", &exact.map(|(beta, _)| beta));
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(0));
    let report = report(&output);
    let rows = report["results"].as_array().unwrap();
    assert_eq!(rows.len(), exact.len());
    for (row, (_, exact)) in rows.iter().zip(exact) {
        assert_eq!(row["status"], "ok", "{row}");
        assert_eq!(row["lower_surface_method"], "uniform-instanton", "{row}");
        let error = number(row, "log10_error");
        let distance = (number(row, "log10_reduced_rate") - exact).abs();
        assert!(distance < error && error < 0.35, "{exact}: {row}");
        assert!(distance < 0.1, "{exact}: {row}");
    }
}

#[test]
fn the_sign_of_the_coupling_does_not_matter() {
    let factors = (FACTORS, "coupling_factors = [0.1, 1.0]");
    let sign = ("coupling_cm1 = 208.51044", "coupling_cm1 = -208.51044");
    let [plus, minus] = [bath("plus", &[factors]), bath("minus", &[factors, sign])]
        .map(|config| report(&any_coupling(&config, &[])));
    for row in 0..2 {
        let [plus, minus] = [&plus, &minus].map(|report| &report["results"][row]);
        for key in ["log10_reduced_rate", "log10_error", "coupling_cm1"] {
            assert_eq!(number(plus, key), number(minus, key), "{key}");
        }
    }
}

#[test]
fn a_row_without_one_of_the_limits_is_refused() {
    let config = bath(
        "no-barrier",
        &[(FACTORS, "coupling_factors = [20.0, 40.0]")],
    );
    let output = any_coupling(&config, &[]);
    assert_eq!(output.status.code(), Some(3));
    for (row, message) in report(&output)["results"]
        .as_array()
        .unwrap()
        .iter()
        .zip(["barrier on the lower adiabatic surface is 1.67", "no "])
    {
        assert_eq!(row["status"], "refused");
        assert!(row["rate_per_s"].is_null() && row["log10_error"].is_null());
        let reason = row["refusal"]["reason"].as_str().unwrap();
        assert!(reason.contains(message), "{reason}");
        assert!(number(row, "log10_golden_rule") < 0.0);
    }

    let inverted = [
        (DRIVING_FORCE, "driving_force_kcal_mol = 50.0"),
        (FACTORS, "coupling_factors = [0.1]"),
    ];
    let output = any_coupling(&bath("inverted", &inverted), &["--format", "csv"]);
    assert_eq!(output.status.code(), Some(3));
    let table = String::from_utf8_lossy(&output.stdout);
    assert!(table.starts_with("system,command,model,modes,temperature_k,coupling_factor"));
    assert!(table.contains("inverted regime"), "{table}");
}

/// The rate would miss the other wells of the reactant without a word.
#[test]
fn a_reactant_with_several_minima_is_refused() {
    let config = double_well("several-minima", json!([[0.0]]), 263.0, &[1.0]);
    let path = config.with_file_name("states.json");
    let mut file: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let minima = file["states"][0]["minima_bohr"].as_array_mut().unwrap();
    minima.push(json!([5.0]));
    std::fs::write(&path, file.to_string()).unwrap();
    let output = any_coupling(&config, &[]);
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{errors}");
    assert!(output.stdout.is_empty());
    assert!(errors.contains("one entry in `minima_bohr`"), "{errors}");
}

#[test]
fn a_configuration_that_cannot_be_used_exits_two_and_says_why() {
    for (name, changes, message) in [
        (
            "two-densities",
            (
                DRIVING_FORCE,
                "driving_force_kcal_mol = 0.0\ncutoff_cm1 = 500.0",
            ),
            "either cutoff_cm1, or oscillator_cm1",
        ),
        (
            "zero-factor",
            (FACTORS, "coupling_factors = [0.0]"),
            "coupling_factors",
        ),
        (
            "no-temperature",
            ("temperatures = [300.0]", "temperatures = []"),
            "temperatures",
        ),
    ] {
        let output = any_coupling(&bath(name, &[changes]), &[]);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{name}: {errors}");
        assert!(output.stdout.is_empty(), "{name}");
        assert!(errors.contains(message), "{name}: {errors}");
    }
    let lines =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/config/golden-rule-lines.toml");
    let text = std::fs::read_to_string(lines).unwrap();
    let text = text.replace(
        "energies_kcal_mol = [-2.0, -5.0, -10.0]",
        "temperatures = [300.0]",
    );
    let path = folder("lines").join("config.toml");
    std::fs::write(&path, text).unwrap();
    let output = any_coupling(&path, &[]);
    assert_eq!(output.status.code(), Some(2));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(errors.contains("spin-boson and diabatic"), "{errors}");
}

#[test]
fn a_crossing_point_has_no_rate_at_any_coupling() {
    let config = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/config/golden-rule-crossing-point.toml");
    let text = std::fs::read_to_string(config).unwrap();
    let start = text.find("energies_kcal_mol").unwrap();
    let end = text.find("temperatures").unwrap();
    let path = folder("crossing-point").join("config.toml");
    std::fs::write(&path, text.replace(&text[start..end], "")).unwrap();
    let output = any_coupling(&path, &[]);
    assert_eq!(output.status.code(), Some(2));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(
        errors.contains("no rate for the model crossing-point"),
        "{errors}"
    );
}
