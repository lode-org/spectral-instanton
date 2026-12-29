//! `golden-rule` for a crossing between two engines in a well that is far from harmonic. An inverted
//! one has an integral over real time on surfaces that are fitted around the minimum of the
//! reactant, and a normal one an instanton that is checked on the line to the hop.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

const BOHR: f64 = 0.529_177_210_903;
/// Mass of the bond in daltons.
const MASS: f64 = 1.007_192_7;
/// The bond is long, so that the turning of the two atoms hardly changes with it.
const REST: f64 = 60.0;
/// A well that gets wider towards the crossing, from the second power of the elongation on. An
/// instanton between real geometries has 0.21 times the exact rate at 526 K.
const WELL: [f64; 5] = [
    0.041_179_654_363_346_97,
    0.041_862_750_486_760_83,
    0.024_091_675_561_117_003,
    0.013_779_330_315_952_2,
    0.004_679_950_509_346_295,
];
const LINE: [f64; 2] = [-0.006_247_765_947_821_499, -0.020_129_786_225_802_78];
const CROSSING: f64 = -1.052_306_537_629_97;
/// A bond with a normal crossing above a shoulder of the well.
struct Curves {
    well: &'static [f64],
    line: [f64; 2],
    crossing: f64,
}

const INVERTED: Curves = Curves {
    well: &WELL,
    line: LINE,
    crossing: CROSSING,
};
/// At 221 K a second path has most of the rate, and the instanton 0.11 times the exact one.
const SHOULDER: Curves = Curves {
    well: &[
        0.040_864_931_262_869_84,
        -0.034_971_236_469_380_364,
        0.008_534_325_683_105_594,
    ],
    line: [0.258_955_159_735_352_16, -0.131_361_209_521_450_72],
    crossing: 1.832_295_936_397_658_8,
};
/// Below 100 K the exact rate of the bond is lost in rounding errors.
const DEEP: Curves = Curves {
    well: &[
        0.038_424_934_510_315_645,
        -0.053_421_619_626_620_204,
        0.022_522_546_966_546_902,
    ],
    line: [0.069_663_900_585_817_58, 0.045_221_288_516_002_24],
    crossing: -0.677_656_410_400_206_6,
};
/// Hartree.
const COUPLING: f64 = 4e-4;
const HARTREE_CM1: f64 = 219_474.631_363_2;

fn directory(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("inverted-{name}"));
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn golden_rule(config: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

/// The two atoms on engines. The product has no result for bonds that are longer by `largest`.
fn molecule(name: &str, curves: &Curves, largest: f64, temperatures: &[f64]) -> Value {
    let place = directory(name);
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
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    for (file, bond) in [
        ("minimum.xyz", REST),
        ("crossing.xyz", REST + curves.crossing),
    ] {
        write(file, format!("2\n\nH 0 0 0\nD 0 0 {}\n", bond * BOHR));
    }
    let text = |terms: &[f64]| {
        terms
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    };
    write(
        "reactant.txt",
        format!("{REST} 100 0 0 {}", text(curves.well)),
    );
    write(
        "product.txt",
        format!("{REST} {largest} {}", text(&curves.line)),
    );
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                temperatures = {temperatures:?}
                [system]
                name = "two atoms"
                [model]
                kind = "molecule"
                masses_amu = [{mass}, {mass}]
                coupling_cm1 = {coupling}
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#,
            mass = 2.0 * MASS,
            coupling = COUPLING * HARTREE_CM1,
            engine = library.display(),
        ),
    );
    golden_rule(&place.join("config.toml"))
}

/// The same bond as two states with one coordinate, which has an exact rate.
fn one_coordinate(name: &str, curves: &Curves, coupling: &[f64], temperatures: &[f64]) -> Value {
    let place = directory(name);
    let terms = |first: i32, values: &[f64]| -> Vec<Value> {
        let of = |(power, value): (i32, &f64)| match power {
            0 => json!({ "coefficient": value }),
            _ => json!({ "coefficient": value, "powers": { "x": power } }),
        };
        (first..).zip(values).map(of).collect()
    };
    let states = json!({
        "coordinates": ["x"],
        "states": [
            { "name": "well", "energy_hartree": terms(2, curves.well), "minima_bohr": [[0.0]] },
            { "name": "line", "energy_hartree": terms(0, &curves.line) },
        ],
        "couplings": [{
            "between": ["well", "line"],
            "energy_hartree": terms(0, coupling),
            "crossings_bohr": [[curves.crossing]],
        }],
    });
    std::fs::write(place.join("states.json"), states.to_string()).expect("write");
    let config = place.join("config.toml");
    let text = format!(
        "schema_version = 1\ntemperatures = {temperatures:?}\n[system]\nname = \"one coordinate\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [{MASS}]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"well\"\nproduct = \"line\"\n"
    );
    std::fs::write(&config, text).expect("write");
    golden_rule(&config)
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key}: {row:#}"))
}

#[test]
fn an_inverted_crossing_between_engines_has_a_rate_close_to_the_exact_one() {
    let temperatures = [1000.0, 526.0, 300.0];
    let (found, exact) = (
        molecule("rate", &INVERTED, 100.0, &temperatures),
        one_coordinate("exact", &INVERTED, &[COUPLING], &temperatures),
    );
    for (k, row) in found["results"].as_array().unwrap().iter().enumerate() {
        let without_fit = &exact["results"][k];
        let exact = number(without_fit, "exact_rate_per_s");
        assert_eq!(row["status"], "ok", "{row:#}");
        let off = (number(row, "rate_per_s") / exact).ln().abs();
        assert!(
            off < 0.18 && off < number(row, "ln_rate_error"),
            "{off}: {row:#}"
        );
        // Two for the Hessian of the product, and then one for each geometry of the fit.
        assert!(number(row, "engine_calls") < 30.0, "{row:#}");
        let time = &row["time_integral"];
        let fit = &time["surface_fit"];
        assert_eq!(row["target_met"], true, "{row:#}");
        assert!(number(fit, "gradients") >= 4.0, "{row:#}");
        assert!(number(fit, "ln_error") + number(time, "ln_error") <= number(row, "ln_rate_error"));
        let hop = time["hop_bohr"].as_array().unwrap();
        assert!(hop.len() == 6, "{row:#}");
        // The same method on the surfaces themselves, which know no rotation of the bond.
        let bond = hop[5].as_f64().unwrap() - hop[2].as_f64().unwrap();
        let rotation = 2.0 * (bond / REST).ln();
        let apart = number(row, "ln_rate") - number(without_fit, "ln_rate") - rotation;
        let left = number(fit, "ln_error");
        assert!(apart.abs() < left && left < 0.15, "{apart}: {row:#}");
        let wider = number(row, "ln_rate_error") - number(without_fit, "ln_rate_error");
        assert!(wider < left + 0.03, "{wider}: {row:#}");
    }
}

/// The path of the instanton stays where the product has a result, and the fit needs it at the
/// minimum of the reactant too.
#[test]
fn a_product_without_a_result_at_the_reactant_leaves_an_approximate_instanton() {
    let report = molecule("failing", &INVERTED, -0.3, &[526.0]);
    let row = &report["results"][0];
    assert_eq!(row["status"], "approximate", "{row:#}");
    assert!(number(row, "rate_per_s") > 0.0);
    assert!(number(row, "ln_rate_error") > 1.6, "{row:#}");
    assert_eq!(row["target_met"], false, "{row:#}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("the crossing is inverted"), "{warning}");
    assert!(
        row["time_integral"]["refusal"]["reason"].is_string(),
        "{row:#}"
    );
}

#[test]
fn a_bond_whose_second_path_has_the_rate_gets_the_exact_one() {
    let temperatures = [393.0, 221.0];
    let found = molecule("shoulder", &SHOULDER, 100.0, &temperatures);
    let exact = one_coordinate("shoulder-exact", &SHOULDER, &[COUPLING], &temperatures);
    let row = |k: usize| (&found["results"][k], &exact["results"][k]);
    // The bond turns with the length that it has at the hop.
    let rotation = 2.0 * (1.0 + SHOULDER.crossing / REST).ln();
    let on_line = |row: &Value| number(&row["channels"][0], "instanton_over_exact_on_line");
    let away = |(row, exact): (&Value, &Value)| {
        (number(row, "rate_per_s") / number(exact, "exact_rate_per_s")).ln() - rotation
    };
    let warm = row(0);
    assert_eq!(warm.0["status"], "ok", "{:#}", warm.0);
    // A line that finds nothing leaves the instanton as it is.
    assert!(
        (away(warm) - on_line(warm.0).ln()).abs() < 0.01,
        "{:#}",
        warm.0
    );
    let cold = row(1);
    assert_eq!(cold.0["status"], "approximate", "{:#}", cold.0);
    assert!((on_line(cold.0) - 0.109).abs() < 0.005, "{:#}", cold.0);
    assert!(away(cold).abs() < 0.02, "{}: {:#}", away(cold), cold.0);
    assert!(number(cold.0, "ln_rate_error") > away(cold).abs() + rotation - 0.02);
    let warning = cold.0["warning"].as_str().unwrap();
    assert!(warning.contains("the rate is the exact one"), "{warning}");
    // The second temperature has the line of the first.
    let calls = |row: &Value| number(row, "engine_calls");
    assert!(calls(cold.0) < 460.0, "{:#}", cold.0);
}

/// The same bond with a coupling that depends on it, from a stand-in for potlibc.
fn with_a_coupling(name: &str, curves: &Curves, coupling: &[f64], temperatures: &[f64]) -> Value {
    let place = directory(name);
    let library = place.join("states.so");
    let list = |terms: &[f64]| {
        let terms: Vec<String> = terms.iter().map(|term| format!("{term:e}")).collect();
        terms.join(",")
    };
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/potlibc_bond.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(format!("-DREST={REST:e}"))
        .arg(format!("-DREACTANT=0.0,0.0,{}", list(curves.well)))
        .arg(format!("-DPRODUCT={}", list(&curves.line)))
        .arg(format!("-DCOUPLING={}", list(coupling)))
        .arg(source)
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    for (file, bond) in [
        ("minimum.xyz", REST),
        ("crossing.xyz", REST + curves.crossing),
    ] {
        let text = format!("2\n\nH 0 0 0\nH 0 0 {}\n", bond * BOHR);
        std::fs::write(place.join(file), text).expect("write");
    }
    let config = place.join("config.toml");
    let text = format!(
        r#"
            schema_version = 1
            temperatures = {temperatures:?}
            [system]
            name = "two atoms"
            [model]
            kind = "diabatic"
            masses_amu = [{mass}, {mass}]
            [model.states]
            kind = "potlibc"
            surface = "bond"
            library = {library:?}
            reactant = 1
            product = 2
            minimum = "minimum.xyz"
            crossing = "crossing.xyz"
        "#,
        mass = 2.0 * MASS,
    );
    std::fs::write(&config, text).expect("write");
    golden_rule(&config)
}

/// The coupling at the minimum is 245 times that at the hop, and the second path has more of it than
/// the instanton. A line with one coupling would give 0.13 times the exact rate.
#[test]
fn a_bond_with_a_coupling_that_changes_along_it_gets_its_exact_rate() {
    const GROWTH: f64 = -8.0;
    let at_minimum = 1.0 - GROWTH * SHOULDER.crossing;
    let coupling = [
        COUPLING * at_minimum * at_minimum,
        COUPLING * 2.0 * at_minimum * GROWTH,
        COUPLING * GROWTH * GROWTH,
    ];
    let found = with_a_coupling("changing", &SHOULDER, &coupling, &[221.0]);
    let exact = one_coordinate("changing-exact", &SHOULDER, &coupling, &[221.0]);
    let (row, exact) = (&found["results"][0], &exact["results"][0]);
    assert_eq!(row["status"], "approximate", "{row:#}");
    let on_line = number(&row["channels"][0], "instanton_over_exact_on_line");
    assert!((on_line - 0.0139).abs() < 5e-4, "{row:#}");
    let rotation = 2.0 * (1.0 + SHOULDER.crossing / REST).ln();
    let away = (number(row, "rate_per_s") / number(exact, "exact_rate_per_s")).ln() - rotation;
    assert!(away.abs() < 0.02, "{away}: {row:#}");
}

/// The instanton is 1.33 times the exact rate at 100 K, and in the cold this hardly changes.
#[test]
fn a_bond_in_the_cold_has_the_ratio_of_warmer_temperatures() {
    let found = molecule("deep", &DEEP, 100.0, &[100.0, 80.0]);
    for row in found["results"].as_array().unwrap() {
        let on_line = number(&row["channels"][0], "instanton_over_exact_on_line");
        assert!((on_line - 1.33).abs() < 0.005, "{on_line}: {row:#}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("1.33 times the exact rate"), "{warning}");
    }
}
