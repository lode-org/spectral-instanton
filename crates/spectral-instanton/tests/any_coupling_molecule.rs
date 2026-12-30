//! The `any-coupling` command for a molecule with energies and forces from an engine.

use std::f64::consts::LN_10;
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
        assert!((rate - exact).abs() < error && error < 0.31, "{row}");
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

    // The golden rule of two atoms is the mean over their levels, with the instanton beside it.
    let weak = number(&found[0], "rate_per_s") / FACTORS[0].powi(2);
    let mean = number(golden, "ln_rate");
    assert!((weak.ln() - mean).abs() < 1e-4, "{weak} {golden}");
    let instanton = number(&golden["level_mean"], "ln_instanton_rate");
    assert!((mean - instanton - 0.087).abs() < 0.002, "{golden}");
    assert_eq!(found[0]["golden_rule_method"], "levels");
    let ratio = number(&found[0], "log10_error") * LN_10 / number(golden, "ln_rate_error");
    assert!((ratio - 1.0).abs() < 0.02, "{} {golden}", found[0]);
    // The mean of the widths of all levels over that at a vanishing coupling, from the poles of
    // the two coupled curves with every angular momentum.
    let exact = [1.0, 1.0013, 1.0210, 1.2796, 1.6260];
    for (row, exact) in found.iter().zip(exact) {
        let parts = row["errors"].as_object().unwrap().values();
        let squares: f64 = parts.map(|part| part.as_f64().unwrap().powi(2)).sum();
        let ratio = squares.sqrt() / number(row, "log10_error");
        assert!((ratio - 1.0).abs() < 1e-9, "{row}");
        let growth = number(row, "log10_reduced_rate") - number(row, "log10_golden_rule");
        let off = (growth - f64::log10(exact)).abs();
        assert!(off < number(row, "log10_error").min(0.02), "{exact} {row}");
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
        let row = &rows("golden-rule", &golden)[0];
        let golden = number(row, "rate_per_s");
        // The correlation function of this molecule comes back, so its golden rule has no error.
        assert_eq!(row["status"], "approximate", "{row}");
        assert!(row["ln_rate_error"].is_null(), "{row}");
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
            assert_eq!(row["status"], "approximate", "{name} {row}");
            assert!(row["log10_error"].is_null(), "{name} {row}");
            assert!(row["errors"]["golden_rule"].is_null(), "{name} {row}");
            assert!(number(&row["errors"], "reactant") >= 0.0, "{name} {row}");
        }
        // The golden rule of a row without a barrier is still that of all crossings.
        assert_eq!(found[2]["status"], "refused", "{}", found[2]);
        let rise = number(&found[2], "log10_golden_rule") - number(&found[1], "log10_golden_rule");
        assert!((rise - 6.0).abs() < 1e-9, "{name} {rise}");
    }
}

/// A bath of 15 vibrations with a reorganization energy of 40 `k_B T` and a driving force of
/// 5 `k_B T`, as a molecule. Its coupling is `1 - change` times as large at the minimum of the
/// reactant as in the crossing.
fn bath_with_a_changing_coupling(change: f64, command: &str) -> Vec<Value> {
    let folder = folder(&format!("changing-coupling-{change}"));
    let data = |name: &str| own_file(&format!("testdata/biased_bath_molecule_{name}"));
    let thermal = 300.0 * 3.166_811_563_455_6e-6_f64;
    let library = folder.join("states.so");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(format!("-DREACTANT={:?}", data("reactant.txt")))
        .arg(format!("-DPRODUCT={:?}", data("product.txt")))
        .arg(format!("-DDELTA={thermal:e}"))
        .arg(format!("-DCHANGE={change}"))
        .arg(format!("-DRISE={:e}", 35.0 * thermal))
        .arg(own_file("tests/fixtures/potlibc_turning_bath.c"))
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    let factors = match command {
        "any-coupling" => "coupling_factors = [0.001, 1.0, 2.0, 3.0]",
        _ => "",
    };
    let path = folder.join(format!("{command}.toml"));
    let text = format!(
        r#"
            schema_version = 1
            temperatures = [300.0]
            {factors}
            [system]
            name = "bath as a molecule with a changing coupling"
            [model]
            kind = "diabatic"
            masses_amu = [200.0, 200.0, 200.0, 200.0, 200.0, 200.0, 200.0]
            [model.states]
            kind = "potlibc"
            surface = "bath"
            library = {library:?}
            reactant = 1
            product = 2
            minimum = {:?}
            crossing = {:?}
        "#,
        data("minimum.xyz"),
        data("crossing.xyz"),
    );
    std::fs::write(&path, text).unwrap();
    rows(command, &path)
}

/// The exact rates are from hierarchical equations of motion whose bath moves the coupling too.
#[test]
fn a_coupling_that_changes_with_the_geometry_has_its_exact_rates() {
    let strongest = [
        (0.0, [-3.624, -3.029, -2.639]),
        (1.0, [-3.616, -3.000, -2.578]),
    ]
    .map(|(change, exact)| {
        let golden = &bath_with_a_changing_coupling(change, "golden-rule")[0];
        let found = bath_with_a_changing_coupling(change, "any-coupling");
        let weak = number(&found[0], "rate_per_s") * 1e6 / number(golden, "rate_per_s");
        assert!((weak - 1.0).abs() < 1e-4, "{change} {weak}");
        for (row, exact) in found[1..].iter().zip(exact) {
            let off = number(row, "log10_reduced_rate") - exact;
            let error = number(row, "log10_error");
            assert!(off.abs() < error && error < 0.31, "{change} {exact} {row}");
            // This coupling moves only along the gap, which has no width in the crossing.
            let spread = number(&row["errors"], "coupling_change");
            assert!(spread < 1e-6, "{change} {row}");
        }
        number(&found[3], "log10_reduced_rate")
    });
    let gain = strongest[1] - strongest[0];
    assert!((gain - 0.061).abs() < 0.02, "{gain}");
}
