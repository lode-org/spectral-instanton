//! The general method of `golden-rule` on a molecule A-B-A with rgpot engines.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use serde_json::Value;

const BOHR: f64 = 0.529_177_210_903;
const EQUAL: [f64; 3] = [15.994_914_62, 12.0, 15.994_914_62];

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-stretches");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("two_stretches.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_stretches.c");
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

/// Atoms at distances in bohr: of the first and the second bond, and of the ends.
fn structure([first, second, ends]: [f64; 3]) -> String {
    let x = (first * first + ends * ends - second * second) / (2.0 * ends);
    let y = (first * first - x * x).sqrt();
    let [x, y, ends] = [x, y, ends].map(|length| length * BOHR);
    format!("3\n\nO 0 0 0\nC {x} {y} 0\nO {ends} 0 0\n")
}

/// Two states of the engine, and the distances at the minimum and at a crossing.
struct Case {
    states: [&'static str; 2],
    minimum: [f64; 3],
    crossing: [f64; 3],
}

const fn one_well(product: &'static str, crossing: [f64; 3]) -> Case {
    Case {
        states: ["reactant", product],
        minimum: [2.3, 2.3, 3.9],
        crossing,
    }
}

const fn two_wells(product: &'static str, crossing: [f64; 3]) -> Case {
    Case {
        states: ["double", product],
        minimum: [2.166, 2.5534, 3.9],
        crossing,
    }
}

const OPEN: Case = one_well("open", [2.68, 2.24, 3.9]);
const BOUND: Case = one_well("bound", [2.55, 2.05, 3.9]);
const MIDDLE: Case = two_wells("middle", [2.4475, 2.4475, 3.9]);
const OUTER: Case = two_wells("outer", [2.184, 2.9387, 3.9]);

/// The command for the open product and ends that the engine makes a difference of `tilt` between.
fn command(name: &str, masses: [f64; 3], tilt: f64, options: &str, format: &str) -> Output {
    command_for(OPEN, name, masses, tilt, options, format)
}

fn command_for(
    case: Case,
    name: &str,
    masses: [f64; 3],
    tilt: f64,
    options: &str,
    format: &str,
) -> Output {
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    write("minimum.xyz", structure(case.minimum));
    write("crossing.xyz", structure(case.crossing));
    let [reactant, product] = case.states;
    write("reactant.txt", format!("{reactant} {tilt}"));
    write("product.txt", format!("{product} {tilt}"));
    let engine = engine().display();
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                {options}
                [system]
                name = "two stretches"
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
                [output]
                format = "{format}"
            "#
        ),
    );
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run spectral-instanton")
}

fn rows(output: &Output) -> Vec<Value> {
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|_| panic!("{}", String::from_utf8_lossy(&output.stderr)));
    report["results"].as_array().expect("rows").clone()
}

fn number(row: &Value, field: &str) -> f64 {
    let found = row[field].as_f64();
    found.unwrap_or_else(|| panic!("{field}: {row:#}"))
}

const GENERAL: &str = "general_method = {}\ntemperatures = [500.0, 400.0]";

/// The molecule has two equal crossings, and the walkers of one can reach the other, so the rate must
/// not count them twice. The exact values are from waves of the product in the three inner
/// directions, with the same window of energies and a classical rotation.
#[test]
fn it_has_the_exact_rate_over_two_crossings_for_few_calls() {
    let found = rows(&command("rate", EQUAL, 0.0, GENERAL, "json"));
    assert_eq!(found.len(), 2);
    for (row, exact) in found.iter().zip([15.43, 14.73]) {
        assert_eq!(row["status"], "approximate", "{row:#}");
        let away = number(row, "ln_rate") - exact;
        let error = number(row, "ln_rate_error");
        assert!(away.abs() < error, "{away} and {error}");
        assert!(away.abs() < 0.3, "{away}");
        assert!(error < 1.0, "{row:#}");
        assert!(number(row, "noise") <= row["errors"]["paths"].as_f64().unwrap() + 1e-12);
        let parts = row["errors"].as_object().unwrap().values();
        let sum: f64 = parts.map(|part| part.as_f64().unwrap()).sum();
        assert!((sum - error).abs() < 1e-12);
        assert_eq!(number(row, "equivalent_crossings"), 2.0);
        assert!(number(row, "engine_calls") < 300.0, "{row:#}");
    }
    assert!(number(&found[1], "engine_calls") < number(&found[0], "engine_calls"));
}

/// The molecule comes back to its crossings again and again, and the method does not know with
/// which phase. Its error is wide here, and it has to be. The exact values are from all levels of
/// both states in the three inner directions with the same window of energies and a classical
/// rotation. Two grids agree on them to 0.02.
#[test]
fn the_error_holds_the_rate_of_a_molecule_that_comes_back() {
    let output = command_for(BOUND, "bound", EQUAL, 0.0, GENERAL, "json");
    let found = rows(&output);
    assert_eq!(found.len(), 2);
    for (row, exact) in found.iter().zip([14.06, 12.82]) {
        assert_eq!(row["status"], "approximate", "{row:#}");
        let away = number(row, "ln_rate") - exact;
        let error = number(row, "ln_rate_error");
        assert!(away.abs() < error, "{away} and {error}");
        assert!(!row["warning"].is_null(), "{row:#}");
    }
}

/// The reactant has two equal wells with a low hill between them, and the walkers of one reach the
/// other. Both wells share a crossing, or each has its own. The exact values are like those of the
/// two equal crossings above.
#[test]
fn it_has_the_exact_rate_out_of_two_equal_wells() {
    let options = "general_method = {}\ntemperatures = [500.0]";
    for (case, exact, ways) in [(MIDDLE, 18.145, 0.5), (OUTER, 17.503, 1.0)] {
        let name = case.states[1];
        let found = rows(&command_for(case, name, EQUAL, 0.0, options, "json"));
        let row = &found[0];
        let away = number(row, "ln_rate") - exact;
        let error = number(row, "ln_rate_error");
        assert!(away.abs() < error.min(0.3), "{name}: {away} and {error}");
        assert_eq!(number(row, "equivalent_crossings"), ways);
    }
}

#[test]
fn ends_that_the_engine_tells_apart_have_one_crossing() {
    let options = "general_method = {}\ntemperatures = [500.0]";
    let found = rows(&command("tilted", EQUAL, 0.002, options, "json"));
    assert_eq!(number(&found[0], "equivalent_crossings"), 1.0);
}

#[test]
fn it_refuses_in_words() {
    let isotopes = [EQUAL[0], EQUAL[1], 17.999_159_61];
    let one = "temperatures = [500.0]\ngeneral_method = {}";
    let few = "temperatures = [500.0]\ngeneral_method = { engine_calls = 60 }";
    for (name, masses, options, words) in [
        ("isotopes", isotopes, one, "isotopes of one element"),
        ("few", EQUAL, few, "after 60 calls"),
    ] {
        let output = command(name, masses, 0.0, options, "json");
        assert_eq!(output.status.code(), Some(3));
        let row = &rows(&output)[0];
        assert_eq!(row["status"], "refused");
        assert!(row["ln_rate"].is_null());
        assert_eq!(row["refusal"]["kind"], "numerical-refusal");
        let reason = row["refusal"]["reason"].as_str().unwrap();
        assert!(reason.contains(words), "{reason}");
    }
    let energies = "energies_kcal_mol = [15.0]\ngeneral_method = {}";
    let output = command("energies", EQUAL, 0.0, energies, "json");
    assert_eq!(output.status.code(), Some(2));
    let reason = String::from_utf8_lossy(&output.stderr);
    assert!(reason.contains("rates at temperatures only"), "{reason}");
}

#[test]
fn a_table_has_its_columns() {
    let options = "temperatures = [500.0]\ngeneral_method = { engine_calls = 60, seed = 3 }";
    let output = command("table", EQUAL, 0.0, options, "csv");
    let text = String::from_utf8(output.stdout).unwrap();
    let mut lines = text.lines();
    assert_eq!(
        lines.next().unwrap(),
        "system,command,model,modes,temperature_k,status,rate_per_s,ln_rate,ln_rate_error,\
         product_time_fraction,refusal_kind,refusal_reason,warning,engine_calls,git_sha"
    );
    let row = lines.next().unwrap();
    assert!(
        row.starts_with("two stretches,golden-rule,molecule,3,500,refused,"),
        "{row}"
    );
}
