//! `golden-rule` for a crossing between two engines in a well that is far from harmonic. An inverted
//! one has an integral over real time on surfaces that are fitted around the minimum of the
//! reactant, and a normal one an instanton that is checked on the line to the hop.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

const BOHR: f64 = 0.529_177_210_903;
/// Mass of the bond in daltons.
const MASS: f64 = 1.007_192_7;
/// The bond is long, so that the turning of the two atoms changes the rate by its first order only.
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
    /// Length of the bond at the minimum, in bohr.
    rest: f64,
    well: &'static [f64],
    line: [f64; 2],
    crossing: f64,
}

const INVERTED: Curves = Curves {
    rest: REST,
    well: &WELL,
    line: LINE,
    crossing: CROSSING,
};
/// At 221 K a second path has most of the rate, and the instanton 0.11 times the exact one.
const SHOULDER: Curves = Curves {
    rest: REST,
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
    rest: REST,
    well: &[
        0.038_424_934_510_315_645,
        -0.053_421_619_626_620_204,
        0.022_522_546_966_546_902,
    ],
    line: [0.069_663_900_585_817_58, 0.045_221_288_516_002_24],
    crossing: -0.677_656_410_400_206_6,
};
/// The rotation changes the rate of this bond by a factor of 1.6, and the instanton has 1.8.
const SHORT: Curves = Curves {
    rest: 2.708_297_687_325_451_6,
    well: &[
        0.031_872_072_675_655_56,
        -0.040_797_583_261_755_71,
        0.019_039_507_876_165_398,
    ],
    line: [0.122_880_539_387_573_46, -0.109_893_156_377_140_34],
    crossing: 1.022_456_533_338_239_2,
};
/// A bond with a second well between this minimum and the crossing, 0.0171 hartree below.
const TWO_WELLS: Curves = Curves {
    rest: 2.5,
    well: &[0.24, -2.2 / 3.0, 0.5],
    line: [0.17 / 3.0, -0.05],
    crossing: 1.0,
};
/// The same bond from its lower minimum.
const FROM_THE_LOWER: Curves = Curves {
    rest: 3.3,
    well: &[0.4, 2.6 / 3.0, 0.5],
    line: [0.1012 / 3.0, -0.05],
    crossing: 0.2,
};
/// Hartree.
const COUPLING: f64 = 4e-4;
const HARTREE_CM1: f64 = 219_474.631_363_2;
/// Hartree per kelvin.
const BOLTZMANN: f64 = 3.166_811_563e-6;

fn directory(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("inverted-{name}"));
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn golden_rule(config: &Path) -> Value {
    run("golden-rule", config)
}

fn run(command: &str, config: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(command)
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
        ("minimum.xyz", curves.rest),
        ("crossing.xyz", curves.rest + curves.crossing),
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
        format!("{} 100 0 0 {}", curves.rest, text(curves.well)),
    );
    write(
        "product.txt",
        format!("{} {largest} {}", curves.rest, text(&curves.line)),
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

/// The row of the same bond as two states with one coordinate, which has an exact rate.
///
/// A rotation about two axes has the mean energy `kT` at the length `REST`, and `kT (REST / r)^2` at
/// another one. In first order the rate of the bond that turns is that with the change of this energy
/// in both states.
fn one_coordinate(name: &str, curves: &Curves, coupling: &[f64], temperature: f64) -> Value {
    let place = directory(&format!("{name}-exact-{temperature}"));
    let turning = [1, 2, 3].map(|power: i32| {
        BOLTZMANN * temperature * f64::from(power + 1) * (-1.0 / REST).powi(power)
    });
    let mut well = [&[0.0][..], curves.well].concat();
    let mut line = [&curves.line[..], &[0.0; 2]].concat();
    for (k, by) in turning.iter().enumerate() {
        well[k] += by;
        line[k + 1] += by;
    }
    let minimum = (0..20).fold(0.0, |x: f64, _| {
        let derivative = |order: i32| -> f64 {
            (1..)
                .zip(&well)
                .filter(|(power, _)| *power >= order)
                .map(|(power, value)| {
                    let factor: i32 = (0..order).map(|k| power - k).product();
                    value * f64::from(factor) * x.powi(power - order)
                })
                .sum()
        };
        x - derivative(1) / derivative(2)
    });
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
            { "name": "well", "energy_hartree": terms(1, &well), "minima_bohr": [[minimum]] },
            { "name": "line", "energy_hartree": terms(0, &line) },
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
        "schema_version = 1\ntemperatures = [{temperature:?}]\n[system]\nname = \"one coordinate\"\n\
         [model]\nkind = \"diabatic\"\nmasses_amu = [{MASS}]\n\
         [model.states]\nkind = \"polynomial\"\nfile = \"states.json\"\n\
         reactant = \"well\"\nproduct = \"line\"\n"
    );
    std::fs::write(&config, text).expect("write");
    golden_rule(&config)["results"][0].clone()
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key}: {row:#}"))
}

#[test]
fn an_inverted_crossing_between_engines_has_a_rate_close_to_the_exact_one() {
    let temperatures = [1000.0, 526.0, 300.0];
    let found = molecule("rate", &INVERTED, 100.0, &temperatures);
    let rows = found["results"].as_array().unwrap();
    for (row, temperature) in rows.iter().zip(temperatures) {
        let without_fit = &one_coordinate("rate", &INVERTED, &[COUPLING], temperature);
        let exact = number(without_fit, "exact_rate_per_s");
        assert_eq!(row["status"], "ok", "{row:#}");
        let off = (number(row, "rate_per_s") / exact).ln().abs();
        // The one coordinate has the rotation in first order only.
        assert!(off < 0.01, "{off}: {row:#}");
        assert!(number(row, "engine_calls") < 600.0, "{row:#}");
        let integral = &row["level_mean"];
        assert_eq!(integral["instanton_status"], "ok", "{row:#}");
        let bar = number(integral, "ln_instanton_rate_error");
        let left = (number(integral, "ln_instanton_rate") - exact.ln()).abs();
        assert!(left < 0.18 && left < bar, "{left}: {row:#}");
        let time = &row["time_integral"];
        let fit = &time["surface_fit"];
        assert_eq!(row["target_met"], true, "{row:#}");
        assert!(number(fit, "gradients") >= 4.0, "{row:#}");
        assert!(number(fit, "ln_error") + number(time, "ln_error") <= bar);
        let hop = time["hop_bohr"].as_array().unwrap();
        assert!(hop.len() == 6, "{row:#}");
        // The same method on the surfaces themselves, which have the rotation of the bond.
        let apart = number(integral, "ln_instanton_rate") - number(without_fit, "ln_rate");
        let left = number(fit, "ln_error");
        assert!(apart.abs() < left && left < 0.15, "{apart}: {row:#}");
        let wider = bar - number(without_fit, "ln_rate_error");
        assert!(wider < left + 0.03, "{wider}: {row:#}");
    }
}

/// A coupling changes the rate along the path of an instanton, and here there is none.
#[test]
fn an_inverted_crossing_is_refused_at_any_coupling_with_its_golden_rule() {
    let golden = &molecule("any", &INVERTED, 100.0, &[526.0])["results"][0];
    let row = &run("any-coupling", &directory("any").join("config.toml"))["results"][0];
    assert_eq!(row["status"], "refused", "{row:#}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(reason.contains("integral over real time"), "{reason}");
    let reduced = number(golden, "ln_rate") - (BOLTZMANN * 526.0 / 2.418_884_326_586e-17).ln();
    let left = number(row, "log10_golden_rule") * std::f64::consts::LN_10 - reduced;
    assert!(left.abs() < 1e-6, "{left}: {row:#}");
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
    // The line has no rate either, so nothing knows the wells of the engines.
    assert!(
        warning.contains("was not checked with the engine"),
        "{warning}"
    );
    assert!(
        row["time_integral"]["refusal"]["reason"].is_string(),
        "{row:#}"
    );
}

/// `ln` of the rate over that of the same bond in one coordinate.
fn away(row: &Value, exact: &Value) -> f64 {
    (number(row, "rate_per_s") / number(exact, "exact_rate_per_s")).ln()
}

/// The sum over the vibrations and rotations of the bond, with the energy of the rotation in both
/// states.
const EXACT_OF_SHORT: f64 = 7.427_534_98e9;

#[test]
fn a_short_bond_has_the_rate_with_its_rotation() {
    let found = molecule("short", &SHORT, 1000.0, &[569.652_593_686_728_8]);
    let row = &found["results"][0];
    assert_eq!(row["status"], "ok", "{row:#}");
    let off = (number(row, "rate_per_s") / EXACT_OF_SHORT).ln();
    assert!(off.abs() < 1e-3, "{off}: {row:#}");
}

#[test]
fn a_bond_whose_second_path_has_the_rate_gets_the_exact_one() {
    let temperatures = [393.0, 221.0];
    let found = molecule("shoulder", &SHOULDER, 100.0, &temperatures);
    let [warm, cold] = [0, 1].map(|k| &found["results"][k]);
    for (row, temperature) in [(warm, 393.0), (cold, 221.0)] {
        let exact = one_coordinate("shoulder", &SHOULDER, &[COUPLING], temperature);
        assert_eq!(row["status"], "ok", "{row:#}");
        // The one coordinate has the rotation in first order only.
        let off = away(row, &exact);
        assert!(off.abs() < 0.03, "{off}: {row:#}");
    }
    let instanton = number(&cold["level_mean"], "ln_instanton_rate");
    let ratio = (instanton - number(cold, "ln_rate")).exp();
    assert!((ratio - 0.109).abs() < 0.005, "{ratio}: {cold:#}");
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
/// the instanton. The levels with one coupling would give 0.13 times the exact rate.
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
    let exact = one_coordinate("changing", &SHOULDER, &coupling, 221.0);
    let row = &found["results"][0];
    assert_eq!(row["status"], "ok", "{row:#}");
    // The one coordinate has the rotation in first order only.
    assert!(away(row, &exact).abs() < 0.05, "{exact:#}: {row:#}");
    let instanton = number(&row["level_mean"], "ln_instanton_rate");
    let ratio = (instanton - number(row, "ln_rate")).exp();
    assert!((ratio - 0.0139).abs() < 1e-3, "{ratio}: {row:#}");
}

/// The instanton is 1.33 times the exact rate at 100 K, and in the cold this hardly changes.
#[test]
fn a_bond_in_the_cold_has_the_ratio_of_warmer_temperatures() {
    let found = with_a_coupling("deep", &DEEP, &[COUPLING], &[100.0, 80.0]);
    for row in found["results"].as_array().unwrap() {
        let on_line = number(&row["channels"][0], "instanton_over_exact_on_line");
        assert!((on_line - 1.33).abs() < 0.005, "{on_line}: {row:#}");
        let warning = row["warning"].as_str().unwrap();
        assert!(warning.contains("1.33 times the exact rate"), "{warning}");
        // The product rises as the bond gets longer, so it has levels only.
        assert_eq!(row["status"], "approximate", "{row:#}");
        assert!(row["ln_rate_error"].is_null(), "{row:#}");
        assert!(warning.contains("the product holds the bond"), "{warning}");
    }
}

/// Springs between all atoms of a methyl group on an oxygen, which are the same in both states and
/// for all hydrogens. The bond to the oxygen breaks in the product.
const METHYL: &str = "spring 0 2 0.35 2.071834935510070\n\
    spring 0 3 0.35 2.071834935510070\n\
    spring 0 4 0.35 2.071834935510070\n\
    spring 1 2 0.004 3.747332384510350\n\
    spring 1 3 0.004 3.747332384510350\n\
    spring 1 4 0.004 3.747332384510350\n\
    spring 2 3 0.05 3.377499074759310\n\
    spring 2 4 0.05 3.377499074759310\n\
    spring 3 4 0.05 3.377499074759310\n";

/// The rows of a methyl group whose minimum has its hydrogens in this order.
fn methyl(name: &str, order: [usize; 3]) -> Value {
    let place = directory(name);
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    let library = place.join("springs.so");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_springs.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(&source)
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    let atoms = |oxygen: f64, hydrogens: [f64; 2], order: [usize; 3]| {
        let mut text = format!("5\n\nC 0 0 0\nO 0 0 {oxygen}\n");
        for k in order {
            let angle = std::f64::consts::TAU * k as f64 / 3.0;
            let [radius, height] = hydrogens;
            let (x, y) = (radius * angle.cos(), radius * angle.sin());
            text += &format!("H {x:.10} {y:.10} {height}\n");
        }
        text
    };
    let minimum = [1.031_895_561_3, -0.370_424_047_6];
    write("minimum.xyz", atoms(1.322_943_027_3, minimum, order));
    let crossing = [1.039_968_594_2, -0.332_825_034_8];
    write("crossing.xyz", atoms(1.513_136_942_2, crossing, [0, 1, 2]));
    write("reactant.txt", format!("{METHYL}morse 0 1 0.05 2.6 2.5\n"));
    write(
        "product.txt",
        format!("{METHYL}pull 0 1 -0.06 2.5\nenergy 0.04\n"),
    );
    write(
        "config.toml",
        r#"
            schema_version = 1
            temperatures = [120.0, 200.0]
            [system]
            name = "methyl group"
            [model]
            kind = "molecule"
            masses_amu = [12.0, 15.9949146, 1.00782503, 1.00782503, 1.00782503]
            coupling_cm1 = 50.0
            [model.surfaces]
            kind = "rgpot"
            minimum = "minimum.xyz"
            crossing = "crossing.xyz"
            reactant = { engine = "./springs.so", config = "reactant.txt" }
            product = { engine = "./springs.so", config = "product.txt" }
        "#
        .to_string(),
    );
    golden_rule(&place.join("config.toml"))["results"].clone()
}

/// The mean has the levels of both wells, so the rate is the same from either minimum. The
/// instanton counts from the given one, 3.6 k_BT above the other at 1500 K.
#[test]
fn two_atoms_have_the_levels_of_a_lower_well_in_their_rate() {
    let temperatures = [600.0, 1500.0];
    let [upper, lower] = [("upper-well", TWO_WELLS), ("lower-well", FROM_THE_LOWER)]
        .map(|(name, curves)| molecule(name, &curves, 100.0, &temperatures)["results"].clone());
    for place in [0, 1] {
        let [upper, lower] = [&upper[place], &lower[place]];
        for row in [upper, lower] {
            assert_eq!(row["status"], "ok", "{row:#}");
            assert!(row["warning"].is_null(), "{row:#}");
        }
        let apart = number(upper, "ln_rate") - number(lower, "ln_rate");
        assert!(apart.abs() < 1e-4, "{apart}");
        assert!(apart.abs() < number(upper, "ln_rate_error"), "{apart}");
    }
    let instanton = &upper[1]["level_mean"];
    assert_eq!(instanton["instanton_status"], "approximate");
    assert!(instanton["ln_instanton_rate_error"].is_null());
    let warning = instanton["instanton_warning"].as_str().unwrap();
    assert!(
        warning.contains("the reactant has a lower well"),
        "{warning}"
    );
}

/// The hydrogens of a methyl group have their numbers by chance. In the other order two of them
/// would go through each other on the way from the minimum to the hop. Only the harmonic surfaces
/// have a second crossing here, far behind the end of the line, so the rows have no error.
#[test]
fn the_order_of_equal_atoms_does_not_change_the_check_on_the_line() {
    let [same, other] = [("methyl", [0, 1, 2]), ("methyl-exchanged", [0, 2, 1])]
        .map(|(name, order)| methyl(name, order));
    let ratio = |row: &Value| number(&row["channels"][0], "instanton_over_exact_on_line");
    for (place, expected) in [(0, 1.47), (1, 1.32)] {
        let [same, other] = [&same[place], &other[place]];
        assert!((ratio(same) - expected).abs() < 0.02, "{same}");
        assert!((ratio(other) / ratio(same) - 1.0).abs() < 1e-6, "{other}");
        for row in [same, other] {
            assert_eq!(row["status"], "approximate", "{row}");
            assert!(row["ln_rate_error"].is_null(), "{row}");
            let warning = row["warning"].as_str().unwrap();
            assert!(warning.contains("have a second crossing"), "{warning}");
            let on_line = format!("the instanton is {expected} times the exact rate");
            assert!(warning.contains(&on_line), "{warning}");
        }
    }
}
