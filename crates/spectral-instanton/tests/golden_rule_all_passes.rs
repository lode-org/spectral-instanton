//! `golden-rule` with rgpot engines gives the rate with every later pass for a product that bends
//! down at the crossing and is held further out.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

const HYDROGEN: f64 = 1.007_825_03;
const DEUTERIUM: f64 = 2.014_101_78;
const CARBON: f64 = 12.0;
const NITROGEN: f64 = 14.003_074;

/// A molecule with its geometries in angstrom and the terms of both engines.
struct Molecule {
    name: &'static str,
    masses: &'static [f64],
    temperature: f64,
    minimum: &'static str,
    crossing: &'static str,
    reactant: &'static str,
    product: &'static str,
}

/// The model pyramid of `testdata`, with the wall that holds its bend.
const PYRAMID: Molecule = Molecule {
    name: "pyramid",
    masses: &[NITROGEN, HYDROGEN, HYDROGEN, HYDROGEN],
    temperature: 1000.0,
    minimum: "N 0 0 0.337458538222
H 0.947113876009 0 0
H -0.473556938004 0.8202246769 0
H -0.473556938004 -0.8202246769 0",
    crossing: "N -0.147596018804 0 0.481543266701
H 0.947113876009 0 0
H -0.473556938004 0.8202246769 0
H -0.473556938004 -0.8202246769 0",
    reactant: "spring 0 1 0.3 1.9
spring 0 2 0.3 1.9
spring 0 3 0.3 1.9
spring 1 2 0.05 3.1
spring 1 3 0.05 3.1
spring 2 3 0.05 3.1",
    product: "energy 0.01944
spring 0 1 0.3 2.26
spring 0 2 0.3 1.9
spring 0 3 0.3 1.9
spring 1 2 0.05 3.1
spring 1 3 0.05 3.1
spring 2 3 0.05 3.1
pull 0 1 0.3 2.26
bend 0 2 3 -0.08 0 0.05",
};

/// A bent molecule of three atoms whose other vibrations are far from harmonic.
const BENT: Molecule = Molecule {
    name: "bent",
    masses: &[NITROGEN, HYDROGEN, HYDROGEN],
    temperature: 1000.0,
    minimum: "N 0 0 0
H 0.793765816355 0 0.617121372123
H -0.793765816355 0 0.617121372123",
    crossing: "N 0 0 0
H 0.785996152043 0 0.575832993978
H -0.785996152043 0 0.575832993978",
    reactant: "spring 0 1 0.3 1.9
spring 0 2 0.3 1.9
spring 1 2 0.12 3.0",
    product: "energy -0.02
spring 0 1 0.3 2.1
spring 0 2 0.3 2.1
spring 1 2 0.12 3.1
bend 0 1 2 -0.1 0 0.08",
};

/// A soft one of heavier atoms, where every part of the error of the later passes is small.
const SOFT: Molecule = Molecule {
    name: "soft",
    masses: &[CARBON, DEUTERIUM, DEUTERIUM],
    temperature: 1300.0,
    minimum: "C 0 0 0
D 0.930277433295 0 0.620089680583
D -0.930277433295 0 0.620089680583",
    crossing: "C 0 0 0
D 0.881476939063 0 0.641348139201
D -0.881476939063 0 0.641348139201",
    reactant: "spring 0 1 0.144 2.06
spring 0 2 0.144 2.06
spring 1 2 0.0354 3.3315",
    product: "energy 0.0008
spring 0 1 0.144 2.1364
spring 0 2 0.144 2.1364
spring 1 2 0.0354 3.5988
bend 0 1 2 -0.046 0 0.0781",
};

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("all-passes");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("springs.so");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_springs.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        library
    })
}

/// The row of a molecule at its temperature.
fn row(molecule: &Molecule) -> Value {
    let place = directory().join(molecule.name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let write = |file: &str, text: &str| std::fs::write(place.join(file), text).expect("write");
    let Molecule {
        masses,
        temperature,
        ..
    } = molecule;
    let atoms = masses.len();
    write("minimum.xyz", &format!("{atoms}\n\n{}\n", molecule.minimum));
    write(
        "crossing.xyz",
        &format!("{atoms}\n\n{}\n", molecule.crossing),
    );
    write("reactant.txt", molecule.reactant);
    write("product.txt", molecule.product);
    let engine = engine().display();
    let config = format!(
        r#"
            schema_version = 1
            temperatures = [{temperature:?}]
            [system]
            name = "{}"
            [model]
            kind = "molecule"
            masses_amu = {masses:?}
            coupling_cm1 = 10.0
            [model.surfaces]
            kind = "rgpot"
            minimum = "minimum.xyz"
            crossing = "crossing.xyz"
            reactant = {{ engine = "{engine}", config = "reactant.txt" }}
            product = {{ engine = "{engine}", config = "product.txt" }}
        "#,
        molecule.name
    );
    write("config.toml", &config);
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run the command");
    let report: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|_| {
        panic!("no report: {}", String::from_utf8_lossy(&output.stderr));
    });
    report["results"][0].clone()
}

fn number(row: &Value, field: &str) -> f64 {
    row[field]
        .as_f64()
        .unwrap_or_else(|| panic!("no {field}: {row}"))
}

/// A separate program with the same bends on a grid of its own has 0.906.
#[test]
fn the_factor_of_all_passes_belongs_to_the_rate_of_the_row() {
    let row = row(&PYRAMID);
    let all = &row["all_passes"];
    let factor = number(all, "factor_of_row_rate");
    assert!((factor - 0.906).abs() < 0.02, "{factor}");
    let ratio = number(all, "rate_per_s") / number(&row, "rate_per_s");
    assert!((ratio / factor - 1.0).abs() < 1e-12, "{ratio}");
    assert_eq!(all["settled"], true);
    assert_eq!(row["status"], "approximate");
    assert!(number(&row, "ln_rate_error") > number(all, "ln_error"));
    assert!(row["warning"]
        .as_str()
        .unwrap()
        .contains("not the instanton"));
}

/// The exact rate with all rotational levels is 1.2e9 to 0.6e9 per second between 62 fs and 2 ps.
#[test]
fn later_passes_with_a_large_error_have_a_reason_and_no_number() {
    let row = row(&BENT);
    let all = &row["all_passes"];
    assert_eq!(all["settled"], false);
    assert_eq!(row["status"], "approximate");
    for exact in [1.2e9_f64, 0.6e9] {
        let off = (number(&row, "rate_per_s") / exact).ln().abs();
        assert!(off < number(&row, "ln_rate_error"), "{off}: {row}");
    }
    assert!(number(all, "first_pass_fs") < 5.0);
    for field in ["rate_per_s", "factor_of_row_rate", "ln_error"] {
        assert!(all[field].is_null(), "{field}: {row}");
    }
    let reason = all["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("a factor of 2"), "{reason}");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("why the later ones have no number"),
        "{warning}"
    );
}

/// The exact later passes leave 0.22 to 0.24 of the first one. The grid alone has 0.68 with an error
/// of 0.28 in its logarithm.
#[test]
fn later_passes_of_three_atoms_never_have_a_number() {
    let row = row(&SOFT);
    let all = &row["all_passes"];
    assert!(all["factor_of_row_rate"].is_null(), "{row}");
    let reason = all["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("a factor of 2"), "{reason}");
    for exact in [0.22_f64, 0.24] {
        let off = (exact * 4.43e10 / number(&row, "rate_per_s")).ln().abs();
        assert!(off < number(&row, "ln_rate_error"), "{off}: {row}");
    }
}
