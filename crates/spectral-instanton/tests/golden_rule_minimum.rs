//! `golden-rule` with rgpot engines takes the minimum of the reactant from the surface.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use serde_json::Value;

/// Bond of the reactant at its minimum and at the crossing, in angstrom.
const MINIMUM: f64 = 1.83 * 0.529_177_210_903;
const CROSSING: f64 = 2.2 * 0.529_177_210_903;

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-curves");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("two_curves.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_curves.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O1", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        library
    })
}

/// The command for a file whose bond is longer than that of the minimum by `off` angstrom.
/// `wrong` is the call of the reactant from another state.
fn command(name: &str, off: f64, wrong: i64, rows: &str) -> Output {
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    for (file, bond) in [("minimum.xyz", MINIMUM + off), ("crossing.xyz", CROSSING)] {
        let [x, y, z] = [0.48, 0.6, 0.64].map(|part| part * bond);
        write(file, format!("2\n\nO 0 0 0\nH {x} {y} {z}\n"));
    }
    write("reactant.txt", format!("reactant {wrong}"));
    write("product.txt", "product".into());
    let engine = engine().display();
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                {rows}
                [system]
                name = "two curves"
                [model]
                kind = "molecule"
                masses_amu = [15.99491462, 1.00782503]
                coupling_cm1 = 10.0
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#
        ),
    );
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run spectral-instanton")
}

/// The report of [`command`], or what it says instead.
fn run(name: &str, off: f64, wrong: i64, rows: &str) -> Result<Value, String> {
    let output = command(name, off, wrong, rows);
    serde_json::from_slice(&output.stdout)
        .map_err(|_| String::from_utf8_lossy(&output.stderr).into_owned())
}

fn number(value: &Value, field: &str) -> f64 {
    let found = &value[field];
    found
        .as_f64()
        .unwrap_or_else(|| panic!("{field}: {value:#}"))
}

#[test]
fn a_rate_does_not_depend_on_the_distance_of_the_file_from_the_minimum() {
    for (kind, rows, log, error) in [
        (
            "thermal",
            "temperatures = [200.0]",
            "ln_rate",
            "ln_rate_error",
        ),
        (
            "energy",
            "energies_kcal_mol = [5.0]",
            "ln_cumulative_probability",
            "ln_error",
        ),
        (
            "momentum",
            "energies_kcal_mol = [5.0]\nangular_momenta = [5]",
            "ln_cumulative_probability",
            "ln_error",
        ),
    ] {
        let row = |name: &str, off: f64| {
            let report = run(&format!("{kind}-{name}"), off, -1, rows).expect("a report");
            let row = report["results"][0].clone();
            (
                number(&row, log),
                number(&row, "rate_per_s").ln(),
                number(&row, error),
                report,
            )
        };
        let exact = row("exact", 0.0);
        for (name, off) in [("near", 0.001), ("short", -0.003), ("far", 0.1)] {
            let found = row(name, off);
            for (a, b) in [(found.0, exact.0), (found.1, exact.1)] {
                assert!((a - b).abs() < exact.2.min(1e-6), "{kind} {name}: {a} {b}");
            }
            // The centre of mass stays, so the light atom takes most of the way.
            let moved = number(&found.3["molecule"]["minimum"], "moved_angstrom");
            assert!(
                (moved / off.abs() - 0.94).abs() < 0.01,
                "{kind} {name}: {moved}"
            );
        }
    }
}

#[test]
fn the_report_has_every_call_that_the_engines_count() {
    for (name, off) in [("at", 0.0), ("off", 0.02)] {
        let rows = "temperatures = [200.0, 600.0]";
        let output = command(&format!("calls-{name}"), off, -1, rows);
        let counted: u64 = String::from_utf8_lossy(&output.stderr)
            .lines()
            .filter_map(|line| line.strip_prefix("engine calls: ")?.parse::<u64>().ok())
            .sum();
        let report: Value = serde_json::from_slice(&output.stdout).expect("a report");
        let rows = report["results"].as_array().expect("rows");
        let named: u64 = std::iter::once(&report["molecule"])
            .chain(rows)
            .map(|part| part["engine_calls"].as_u64().expect("a count"))
            .sum();
        assert!(counted > 0);
        assert_eq!(named, counted, "{name}: {report:#}");
    }
}

/// One wrong call at every position of the search for the minimum.
#[test]
fn a_call_of_another_state_does_not_move_the_minimum() {
    let rows = "temperatures = [600.0]";
    let clean = run("clean", 0.02, -1, rows).expect("a report");
    let calls = number(&clean["molecule"]["minimum"], "forces") as i64 + 5;
    assert!(calls > 10, "{clean:#}");
    let expected = number(&clean["results"][0], "ln_rate");
    for wrong in 0..calls {
        let report = run(&format!("wrong-{wrong}"), 0.02, wrong, rows).expect("a report");
        let found = number(&report["results"][0], "ln_rate");
        assert!(
            (found - expected).abs() < 1e-5,
            "{wrong}: {found} {expected}"
        );
    }
}

#[test]
fn a_file_without_a_minimum_near_it_is_refused_with_the_reason() {
    let reason = run("no-minimum", 0.4, -1, "temperatures = [600.0]").expect_err("no rate");
    for part in [
        "model.surfaces.minimum is no minimum",
        "angstrom away from it",
    ] {
        assert!(reason.contains(part), "{reason}");
    }
}
