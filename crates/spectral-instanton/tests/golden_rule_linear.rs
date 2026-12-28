//! The `golden-rule` command for a linear molecule with atoms next to its line.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

/// Stretches and the bend of O-C-S in hartree per square bohr, and per square radian.
const STRETCHES: [f64; 2] = [1.0, 0.45];
const BEND: f64 = 0.11;
/// Bonds in bohr.
const BONDS: [f64; 2] = [2.19, 2.95];
/// The product pushes the second bond apart with this slope from this energy.
const SLOPE: f64 = 0.12;
const HEIGHT: f64 = 0.11;

/// The product along the second bond: its energy and slope at the bond of the reactant, and its
/// force constant.
#[derive(Clone, Copy)]
struct Product {
    height: f64,
    slope: f64,
    constant: f64,
}

const STRAIGHT: Product = Product {
    height: HEIGHT,
    slope: SLOPE,
    constant: 0.0,
};

/// One state in a harmonic surface, with the second bond longer by `stretch`.
fn state(
    stretch: f64,
    product: Option<Product>,
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Value {
    let [first, second] = [BONDS[0], BONDS[1] + stretch];
    let [k1, k2] = [
        STRETCHES[0],
        product.map_or(STRETCHES[1], |product| product.constant),
    ];
    let slope = k2 * stretch - product.map_or(0.0, |product| product.slope);
    let along = [[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]];
    let across = [1.0 / first, -1.0 / first - 1.0 / second, 1.0 / second];
    let mut hessian = vec![0.0; 81];
    for i in 0..3 {
        for j in 0..3 {
            let mut set =
                |axis: usize, value: f64| hessian[9 * (3 * i + axis) + 3 * j + axis] = value;
            set(
                2,
                k1 * along[0][i] * along[0][j] + k2 * along[1][i] * along[1][j],
            );
            // A stretched bond also holds its atoms on the line.
            let pull = slope / second * along[1][i] * along[1][j];
            set(0, BEND * across[i] * across[j] + pull);
            set(1, BEND * across[i] * across[j] + pull);
        }
    }
    let mut gradient = [0.0; 9];
    gradient[5] = -slope;
    gradient[8] = slope;
    let energy = product.map_or(0.0, |product| product.height - product.slope * stretch)
        + 0.5 * k2 * stretch * stretch;
    let coordinates: Vec<f64> = [0.0, first, first + second]
        .iter()
        .enumerate()
        .flat_map(|(atom, z)| place(atom, [0.0, 0.0, *z]))
        .collect();
    json!({
        "elements": ["O", "C", "S"],
        "coordinates_bohr": coordinates,
        "energy_hartree": energy,
        "gradient_hartree_bohr": gradient,
        "hessian_hartree_bohr2": hessian,
    })
}

fn run(name: &str, rows: &str, place: &dyn Fn(usize, [f64; 3]) -> [f64; 3]) -> Value {
    run_with(name, rows, STRAIGHT, place)
}

fn run_with(
    name: &str,
    rows: &str,
    product: Product,
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Value {
    let folder: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("linear-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    let Product {
        height,
        slope,
        constant,
    } = product;
    let bend = STRETCHES[1] - constant;
    let crossing = (-slope + (slope * slope + 2.0 * bend * height).sqrt()) / bend;
    for (file, stretch, product) in [
        ("minimum", 0.0, None),
        ("reactant", crossing, None),
        ("product", crossing, Some(product)),
    ] {
        let text = state(stretch, product, place).to_string();
        std::fs::write(folder.join(format!("{file}.json")), text).unwrap();
    }
    let config = folder.join("linear.toml");
    let text = format!(
        "schema_version = 1\n{rows}\n[system]\nname = \"OCS\"\n[model]\nkind = \"molecule\"\n\
         masses_amu = [15.9949, 12.0, 31.97207]\ncoupling_cm1 = 50.0\n[model.surfaces]\n\
         kind = \"quadratic\"\nminimum = \"minimum.json\"\nreactant = \"reactant.json\"\n\
         product = \"product.json\"\n"
    );
    std::fs::write(&config, text).unwrap();
    report(&config)
}

fn report(config: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

fn first(report: &Value) -> &Value {
    &report["results"][0]
}

/// What every row from files says about a linear structure.
const NOT_KNOWN: &str = "the fourth order of the bends of a linear structure is not known, so the \
                         error of the rate can miss its part";
const THERMAL: &str = "temperatures = [1000.0]";

#[test]
fn an_atom_next_to_the_line_changes_no_rate() {
    for rows in [
        THERMAL,
        "energies_kcal_mol = [40.0]\nangular_momenta = [20]",
    ] {
        let rotation = |report: &Value| report["modes"].as_u64();
        let straight = run("straight", rows, &|_, x| x);
        assert_eq!(rotation(&straight), Some(4));
        let rate = first(&straight)["rate_per_s"].as_f64().unwrap();
        for moved in 0..3 {
            for far in [0.0, 100.0] {
                let place = |atom: usize, [x, y, z]: [f64; 3]| {
                    let off = if atom == moved { 1e-6 } else { 0.0 };
                    [x + far + off, y + far, z]
                };
                let found = run("near", rows, &place);
                assert_eq!(rotation(&found), Some(4), "{moved} {far}");
                let row = first(&found);
                assert_eq!(row["status"], first(&straight)["status"], "{row}");
                assert_eq!(row["warning"].as_str(), Some(NOT_KNOWN), "{row}");
                let near = row["rate_per_s"].as_f64().unwrap();
                assert!((near / rate - 1.0).abs() < 1e-5, "{near} {rate}");
            }
        }
    }
}

/// `found` has the rates of `straight` within its errors, and says which structures were moved.
fn has_the_rates_of_the_line(found: &Value, straight: &Value, moved: [Option<f64>; 2]) {
    assert_eq!(found["modes"], 4);
    let rows = |report: &Value| report["results"].as_array().unwrap().clone();
    let rate = |row: &Value| {
        row["rate_per_s"]
            .as_f64()
            .unwrap_or_else(|| panic!("{row}"))
    };
    for (row, expected) in rows(found).iter().zip(&rows(straight)) {
        let off = (rate(row) / rate(expected)).ln().abs();
        let error = row["ln_rate_error"].as_f64().unwrap();
        assert!(off < error && off < 1e-3, "{off} {error}");
        assert_eq!(row["status"], expected["status"], "{row}");
        // The product is flat along its bond, and 1e-3 bohr off the line give it 0.01 per cm there,
        // which is too slow to follow until it comes back.
        let said = row["warning"].as_str();
        let said = said.map(|text| {
            text.split_once("; the integral over the time on the harmonic")
                .map_or(text, |(rest, _)| rest)
        });
        assert_eq!(said, expected["warning"].as_str());
        assert!(expected["channels"][0]["moved_onto_line"].is_null());
        for (name, distance) in ["reactant", "crossing"].into_iter().zip(moved) {
            let place = &row["channels"][0]["moved_onto_line"][name];
            let said = place["distance_bohr"].as_f64();
            match (said, distance) {
                (Some(said), Some(distance)) => {
                    assert!(said > 0.3 * distance && said < distance, "{said}");
                    assert!(place["ln_error"].as_f64().unwrap() <= error, "{place}");
                }
                (said, distance) => assert_eq!(said, distance),
            }
        }
    }
}

const DOWN_TO_THE_COLD: &str = "temperatures = [1000.0, 300.0, 150.0]";

/// The bends of the two states differ, so a bend that is counted as a turn shows in the cold.
#[test]
fn an_almost_linear_molecule_is_put_onto_its_line() {
    let straight = run("cold", DOWN_TO_THE_COLD, &|_, x| x);
    let place = |atom: usize, [x, y, z]: [f64; 3]| [x + if atom == 1 { 1e-4 } else { 0.0 }, y, z];
    let found = run("almost", DOWN_TO_THE_COLD, &place);
    has_the_rates_of_the_line(&found, &straight, [Some(1e-4); 2]);
}

/// The minimum has more decimals than the crossing point.
#[test]
fn a_crossing_point_off_the_line_of_a_linear_minimum_is_put_onto_it() {
    let straight = run("cold-too", DOWN_TO_THE_COLD, &|_, x| x);
    let place = |atom: usize, [x, y, z]: [f64; 3]| {
        [x + if atom == 1 && z > 0.0 { 1e-3 } else { 0.0 }, y, z]
    };
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-mixed");
    run("mixed", DOWN_TO_THE_COLD, &place);
    let minimum = state(0.0, None, &|_, x| x).to_string();
    std::fs::write(folder.join("minimum.json"), minimum).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(folder.join("linear.toml"))
        .output()
        .unwrap();
    let found: Value = serde_json::from_slice(&output.stdout).unwrap();
    has_the_rates_of_the_line(&found, &straight, [None, Some(1e-3)]);
}

/// The minimum of the product is above that of the reactant, and its lowest level is 1.1 kcal/mol
/// below. The numbers are from steepest descent at the smallest correlation function of these
/// surfaces, computed without the code of this crate.
#[test]
fn the_cold_rate_comes_from_the_state_with_the_higher_lowest_level() {
    let product = Product {
        height: 0.010_720_998_462_330_102,
        slope: 2e-3,
        constant: 2e-4,
    };
    let rows = |name: &str, rows: &str| {
        let report = run_with(name, rows, product, &|_, x| x);
        report["results"].as_array().unwrap().clone()
    };
    let expected = [-131.396, -126.484, -122.974, -107.581];
    for (row, expected) in rows("higher", "temperatures = [5.0, 7.0, 10.0, 14.0]")
        .iter()
        .zip(expected)
    {
        let found = row["ln_rate"].as_f64().unwrap_or_else(|| panic!("{row}"));
        assert!((found - expected).abs() < 0.3, "{found} {expected}");
    }
    let row = &rows("higher-energy", "energies_kcal_mol = [60.0]")[0];
    let level = row["lowest_levels"][0]["energy_kcal_mol"].as_f64().unwrap();
    assert!((level - 0.1710).abs() < 1e-3, "{level}");
}

/// Just next to the line, bends that differ by 2 % have a very large fourth order or noise.
#[test]
fn a_difference_of_the_bends_in_a_file_is_noise_and_the_row_says_so() {
    let place = |atom: usize, [x, y, z]: [f64; 3]| [x + if atom == 1 { 1e-3 } else { 0.0 }, y, z];
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-unequal");
    run("unequal", THERMAL, &place);
    for file in ["reactant.json", "product.json"] {
        let path = folder.join(file);
        let mut point: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let value = &mut point["hessian_hartree_bohr2"][9 * (3 * i + 1) + 3 * j + 1];
                *value = json!(0.98 * value.as_f64().unwrap());
            }
        }
        std::fs::write(path, point.to_string()).unwrap();
    }
    let row = first(&report(&folder.join("linear.toml"))).clone();
    assert_eq!(row["status"], "approximate", "{row}");
    assert!(row["rate_per_s"].as_f64().unwrap() > 0.0);
    assert!(row["warning"].as_str().unwrap().contains("taken for noise"));
}

/// The bonds of the crossing point and the terms of the two states below.
const SPRINGS_CROSSING: [f64; 2] = [2.251_020_403_429_506_7, 4.475_510_188_828_411];
const SPRINGS_STATES: [&str; 2] = [
    "spring 0 1 0.5 2.08\nspring 1 2 0.45 2.2777777777777777\npull 0 2 -0.01 0.0\n",
    "energy -0.01\nspring 0 1 0.5 2.48\nspring 1 2 0.45 2.077777777777778\npull 0 2 -0.01 0.0\n",
];

/// Three heavy atoms on springs. The product has one between its outer atoms that is as long as
/// they are apart at the crossing, so it changes the fourth order of the bend and no force there.
/// The classical integral over the bonds and the angle has the rate `exp(change)` times the
/// harmonic one.
#[test]
fn engines_have_the_fourth_order_of_the_bends_in_the_error() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-engines");
    std::fs::create_dir_all(&folder).unwrap();
    let library = folder.join("springs.so");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_springs.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .args([&library, &source])
        .arg("-lm")
        .status()
        .unwrap();
    assert!(built.success());
    let write = |name: &str, text: String| std::fs::write(folder.join(name), text).unwrap();
    let states = SPRINGS_STATES;
    write("reactant.txt", states[0].into());
    let angstrom = |bohr: f64| 0.529_177_210_903 * bohr;
    let shape = |first: f64, both: f64| {
        let [first, both] = [first, both].map(angstrom);
        format!("3\n\nO 0 0 0\nC 0 0 {first:.12}\nS 0 0 {both:.12}\n")
    };
    write("minimum.xyz", shape(2.1, 4.4));
    write(
        "crossing.xyz",
        shape(SPRINGS_CROSSING[0], SPRINGS_CROSSING[1]),
    );
    write(
        "engines.toml",
        format!(
            "schema_version = 1\ntemperatures = [500.0, 300.0]\n[system]\nname = \"springs\"\n\
             [model]\nkind = \"molecule\"\nmasses_amu = [1599.49, 1200.0, 3197.207]\n\
             coupling_cm1 = 10.0\n[model.surfaces]\nkind = \"rgpot\"\nminimum = \"minimum.xyz\"\n\
             crossing = \"crossing.xyz\"\n\
             reactant = {{ engine = {library:?}, config = \"reactant.txt\" }}\n\
             product = {{ engine = {library:?}, config = \"product.txt\" }}\n"
        ),
    );
    for (between, changes) in [(0.1, [-0.277, -0.198]), (0.0, [0.0; 2])] {
        let spring = format!("spring 0 2 {between} {}\n", SPRINGS_CROSSING[1]);
        write("product.txt", format!("{}{spring}", states[1]));
        let report = report(&folder.join("engines.toml"));
        for (row, change) in report["results"].as_array().unwrap().iter().zip(changes) {
            assert_eq!(row["status"], "ok", "{row}");
            let error = row["ln_rate_error"].as_f64().unwrap();
            assert!(
                error >= f64::abs(change) && error < f64::abs(change) + 0.07,
                "{row}"
            );
            let found = &row["channels"][0]["fourth_order_of_bends"];
            let sum = ["reactant", "crossing"].map(|place| found[place].as_f64().unwrap());
            assert!((sum[0] + sum[1] - change).abs() < 0.04, "{change}: {found}");
            let says = row["warning"].as_str().unwrap_or_default();
            assert_eq!(
                says.contains("energies along the bends"),
                change != 0.0,
                "{says}"
            );
        }
    }
}
