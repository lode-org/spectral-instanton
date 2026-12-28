//! The `any-coupling` command for a molecule with energies and forces from an engine.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("any-coupling-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn own_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(name)
}

fn engine(folder: &Path, source: &str) -> PathBuf {
    let library = folder.join("engine.so");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(own_file(&format!("tests/fixtures/{source}")))
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    library
}

fn run(command: &str, config: &Path) -> Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(command)
        .arg(config)
        .output()
        .expect("run spectral-instanton")
}

fn rows(command: &str, config: &Path) -> Vec<Value> {
    let output = run(command, config);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    report["results"].as_array().expect("rows").clone()
}

fn number(row: &Value, field: &str) -> f64 {
    let value = &row[field];
    value.as_f64().unwrap_or_else(|| panic!("{field}: {row}"))
}

/// The bath of the shipped example as a molecule, whose engine turns and moves it freely.
fn bath(name: &str, factors: &str) -> PathBuf {
    let folder = folder(name);
    let library = engine(&folder, "rgpot_turning_bath.c");
    let data = |name: &str| own_file(&format!("testdata/bath_molecule_{name}"));
    let path = folder.join("config.toml");
    let text = format!(
        r#"
            schema_version = 1
            temperatures = [300.0]
            coupling_factors = {factors}
            [system]
            name = "bath as a molecule"
            [model]
            kind = "molecule"
            masses_amu = [200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0]
            coupling_cm1 = 208.51044
            [model.surfaces]
            kind = "rgpot"
            minimum = {:?}
            crossing = {:?}
            reactant = {{ engine = {library:?}, config = {:?} }}
            product = {{ engine = {library:?}, config = {:?} }}
        "#,
        data("minimum.xyz"),
        data("crossing.xyz"),
        data("reactant.txt"),
        data("product.txt"),
    );
    std::fs::write(&path, text).unwrap();
    path
}

/// The exact rates are those of the shipped bath, from hierarchical equations of motion.
#[test]
fn a_bath_served_as_a_molecule_has_its_exact_rates() {
    let found = rows(
        "any-coupling",
        &bath("bath-molecule", "[0.1, 1.0, 2.51, 3.16]"),
    );
    let of_the_bath = rows(
        "any-coupling",
        &own_file("examples/config/any-coupling-bath.toml"),
    );
    let exact = [-8.00, -5.98, -5.10, -4.84];
    for ((row, own), exact) in found.iter().zip(&of_the_bath).zip(exact) {
        let rate = number(row, "log10_reduced_rate");
        let error = number(row, "log10_error");
        assert!((rate - exact).abs() < error && error < 0.3, "{row}");
        assert!(
            (rate - number(own, "log10_reduced_rate")).abs() < 0.01,
            "{row} {own}"
        );
        assert!(
            (number(row, "effective_over_engine") - 1.0).abs() < 1e-3,
            "{row}"
        );
        assert!(number(row, "effective_misfit_over_kt") < 1e-3, "{row}");
        let [golden, states] = [0, 1].map(|k| row["engine_calls"][k].as_u64().unwrap());
        assert!(states < golden, "{row}");
    }
}

/// `coupling_factors` from a weak to a strong coupling, over 100 cm^-1.
const FACTORS: [f64; 5] = [0.001, 0.5, 2.0, 7.0, 10.0];

#[test]
fn an_anharmonic_molecule_grows_like_its_exact_rate() {
    let folder = folder("predissociation-molecule");
    let library = engine(&folder, "rgpot_predissociation.c");
    // The minimum and the crossing of the curves, in angstrom.
    for (name, bond) in [("minimum", 1.423_000_002_4), ("crossing", 1.756_571_166_8)] {
        let text = format!("2\n\nS 0.0 0.0 0.0\nH 0.0 0.0 {bond}\n");
        std::fs::write(folder.join(format!("{name}.xyz")), text).unwrap();
    }
    for state in ["reactant", "product"] {
        std::fs::write(folder.join(format!("{state}.txt")), state).unwrap();
    }
    let config = |name: &str, keys: &str| {
        let path = folder.join(name);
        let text = format!(
            r#"
                schema_version = 1
                temperatures = [300.0]
                {keys}
                [system]
                name = "SH"
                [model]
                kind = "molecule"
                masses_amu = [31.97207117, 1.0078250319]
                coupling_cm1 = 100.0
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = {library:?}, config = "reactant.txt" }}
                product = {{ engine = {library:?}, config = "product.txt" }}
            "#
        );
        std::fs::write(&path, text).unwrap();
        path
    };
    let golden = &rows("golden-rule", &config("golden.toml", ""))[0];
    let keys = format!("coupling_factors = {FACTORS:?}");
    let found = rows("any-coupling", &config("any.toml", &keys));

    let weak = number(&found[0], "rate_per_s") / FACTORS[0].powi(2);
    assert!(
        (weak / number(golden, "rate_per_s") - 1.0).abs() < 1e-4,
        "{weak} {golden}"
    );
    // The exact rate over the exact golden rule, from the same curves in the example
    // any-coupling-predissociation.toml with the reduced mass of SH.
    let exact = [1.0, 1.0028, 1.0459, 1.7174, 2.9554];
    for (row, exact) in found.iter().zip(exact) {
        let growth = number(row, "log10_reduced_rate") - number(row, "log10_golden_rule");
        // The golden rule of a turning molecule is not that of the curves alone.
        let golden = number(&row["errors"], "golden_rule");
        let error = (number(row, "log10_error").powi(2) - golden * golden).sqrt();
        assert!((growth - f64::log10(exact)).abs() < error, "{exact} {row}");
        assert!(
            (number(row, "effective_over_engine") - 1.0).abs() < 0.01,
            "{row}"
        );
    }
}

/// A molecule on quadratic surfaces. With one deuterium there are two kinds of crossings, whose
/// rates add up.
#[test]
fn the_weak_limit_is_the_golden_rule_of_all_crossings() {
    let shipped = own_file("examples/config/golden-rule-molecule.toml");
    let shipped = std::fs::read_to_string(shipped).unwrap();
    let shipped = shipped.replace("../../testdata", own_file("testdata").to_str().unwrap());
    let light = "1.00782503, 1.00782503, 1.00782503]";
    assert!(shipped.contains(light));
    let folder = folder("pyramid");
    for (name, last) in [("light", "1.00782503"), ("mixed", "2.01410178")] {
        let text = shipped.replace(light, &format!("1.00782503, 1.00782503, {last}]"));
        let golden = folder.join(format!("{name}-golden.toml"));
        std::fs::write(&golden, &text).unwrap();
        let any = folder.join(format!("{name}-any.toml"));
        let text = text.replace(
            "[system]",
            "coupling_factors = [0.001, 1.0, 1000.0]\n[system]",
        );
        std::fs::write(&any, text).unwrap();
        let golden = number(&rows("golden-rule", &golden)[0], "rate_per_s");
        let found = rows("any-coupling", &any);
        for (row, factor) in found.iter().zip([1e-3_f64, 1.0]) {
            let own = number(row, "log10_golden_rule") - number(row, "log10_reduced_rate");
            let rate = number(row, "rate_per_s") * 10_f64.powf(own) / factor.powi(2);
            assert!((rate / golden - 1.0).abs() < 1e-9, "{name} {rate} {golden}");
        }
        let weak = number(&found[0], "rate_per_s") * 1e6;
        assert!((weak / golden - 1.0).abs() < 1e-4, "{name} {weak} {golden}");
        assert!(found[0]["engine_calls"].is_null(), "{}", found[0]);
        for row in &found[..2] {
            let parts = row["errors"].as_object().unwrap().values();
            let squares: f64 = parts.map(|part| part.as_f64().unwrap().powi(2)).sum();
            let error = number(row, "log10_error");
            assert!((squares.sqrt() / error - 1.0).abs() < 1e-9, "{name} {row}");
        }
        // The golden rule of a row without a barrier is still that of all crossings.
        assert_eq!(found[2]["status"], "refused", "{}", found[2]);
        let rise = number(&found[2], "log10_golden_rule") - number(&found[1], "log10_golden_rule");
        assert!((rise - 6.0).abs() < 1e-9, "{name} {rise}");
    }
}

#[test]
fn a_coupling_that_changes_with_the_geometry_is_refused() {
    let output = run(
        "any-coupling",
        &own_file("examples/config/golden-rule-potlibc.toml"),
    );
    let said = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{said}");
    assert!(
        said.contains("coupling changes with the geometry"),
        "{said}"
    );
}
