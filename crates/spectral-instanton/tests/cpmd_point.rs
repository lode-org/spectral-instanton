//! `si-cpmd-point` with an engine for the bond of two atoms in place of CPMD.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const HARTREE_EV: f64 = 27.211_386_245_988;
const BOHR: f64 = 0.529_177_210_903;

fn engine(place: &Path) -> PathBuf {
    let library = place.join("bond.so");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_polynomial_bond.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(&source)
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    library
}

/// Runs the program for a bond of 2 bohr. The engine has the polynomial `terms` around 1.5 bohr.
fn point(name: &str, terms: &str) -> (Output, PathBuf) {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cpmd-point-{name}"));
    let _ = std::fs::remove_dir_all(&place);
    std::fs::create_dir_all(&place).expect("a directory for the test");
    let library = engine(&place);
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    write("params", format!("1.5 10 {terms}"));
    write(
        "frame.con",
        format!(
            "bond\nx\n20 20 20\n90 90 90\n\n\n1\n2\n1.00794\nH\nCoordinates of Component 1\n\
             5 5 5 0 0\n5 5 {} 0 1\n",
            5.0 + 2.0 * BOHR
        ),
    );
    let result = place.join("result.txt");
    let output = Command::new(env!("CARGO_BIN_EXE_si-cpmd-point"))
        .arg("--engine")
        .arg(library)
        .arg("--params")
        .arg(place.join("params"))
        .arg("--frame")
        .arg(place.join("frame.con"))
        .arg("--out")
        .arg(&result)
        .output()
        .expect("run si-cpmd-point");
    (output, result)
}

#[test]
fn a_point_has_the_energy_and_the_forces_of_the_engine() {
    let (output, result) = point("finite", "0.1 0 0.4");
    assert!(output.status.success(), "{output:?}");
    let text = std::fs::read_to_string(result).expect("a result file");
    let values: Vec<f64> = text
        .split_whitespace()
        .map(|value| value.parse().expect("a number"))
        .collect();
    let force = 0.4 * HARTREE_EV / BOHR;
    let expected = [0.2 * HARTREE_EV, 0.0, 0.0, force, 0.0, 0.0, -force];
    assert_eq!(values.len(), expected.len());
    for (value, expected) in values.iter().zip(expected) {
        assert!((value - expected).abs() < 1e-10, "{value} and {expected}");
    }
}

#[test]
fn an_energy_that_is_not_a_number_leaves_no_result() {
    let (output, result) = point("nan", "nan");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{errors}");
    assert!(errors.contains("engine call 1"), "{errors}");
    assert!(!result.exists());
}
