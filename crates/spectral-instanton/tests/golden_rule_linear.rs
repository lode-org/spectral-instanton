//! The `golden-rule` command for a linear molecule with atoms next to its line.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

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
    state_with(stretch, product, BEND, place)
}

fn state_with(
    stretch: f64,
    product: Option<Product>,
    bend: f64,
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
            set(0, bend * across[i] * across[j] + pull);
            set(1, bend * across[i] * across[j] + pull);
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
    report(&output_of(name, rows, product, [BEND; 2], place))
}

/// `bends` are those of the reactant and the product.
fn output_of(
    name: &str,
    rows: &str,
    product: Product,
    bends: [f64; 2],
    place: &dyn Fn(usize, [f64; 3]) -> [f64; 3],
) -> Output {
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
        let bend = bends[usize::from(product.is_some())];
        let text = state_with(stretch, product, bend, place).to_string();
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
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(&config)
        .output()
        .unwrap()
}

fn report(output: &Output) -> Value {
    let errors = String::from_utf8_lossy(&output.stderr);
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"))
}

fn first(report: &Value) -> &Value {
    &report["results"][0]
}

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
                assert!(row["warning"].is_null(), "{row}");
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
        assert!(off < error && off < 2e-3, "{off} {error}");
        assert_eq!(row["status"], expected["status"], "{row}");
        // The product is flat along its bond, and 1e-3 bohr off the line give it 0.01 per cm there,
        // which is too slow to follow until it comes back. The rate then has the integral with the
        // later passes and a rotation of its own, 1e-3 from the first pass.
        let said = row["warning"].as_str();
        let said =
            said.filter(|text| !text.starts_with("the integral over the time on the harmonic"));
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
    // The product brings the molecule back in full. The later passes are in the rate where their
    // sum settles, and all that they change is in the error.
    let expected = [-131.396, -126.484, -122.974, -107.581];
    for (row, expected) in rows("higher", "temperatures = [5.0, 7.0, 10.0, 14.0]")
        .iter()
        .zip(expected)
    {
        let found = row["ln_rate"].as_f64().unwrap_or_else(|| panic!("{row}"));
        let error = row["ln_rate_error"].as_f64().unwrap();
        let distance = (found - expected).abs();
        assert!(
            distance < error && error < 4.5,
            "{found} {expected} {error}"
        );
        let warning = row["warning"].as_str().unwrap();
        if warning.contains("does not settle") {
            assert!(distance < 0.7, "{found} {expected}");
        }
    }
    let row = &rows("higher-energy", "energies_kcal_mol = [60.0]")[0];
    let level = row["lowest_levels"][0]["energy_kcal_mol"].as_f64().unwrap();
    assert!((level - 0.1710).abs() < 1e-3, "{level}");
}

/// Boltzmann's constant in hartree per kelvin.
const KB: f64 = 3.166_811_563e-6;

/// `rows` of a molecule whose reactant and product have bends of these force constants, in units
/// of `k_B T` at 1000 K.
fn soft(name: &str, rows: &str, bends: [f64; 2]) -> Output {
    let bends = bends.map(|bend| bend * KB * 1000.0);
    output_of(name, rows, STRAIGHT, bends, &|_, x| x)
}

const STIFF: f64 = 30.0;

/// The curvature is zero, so no temperature has a rate.
#[test]
fn a_reactant_with_a_flat_bend_is_refused_by_name() {
    for bend in [0.0, 1e-6, -1e-6] {
        let output = soft("flat", THERMAL, [bend, STIFF]);
        let errors = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{bend}: {errors}");
        for part in ["minimum of the reactant is straight", "bend O-C-S is flat"] {
            assert!(errors.contains(part), "{bend}: {errors}");
        }
    }
}

/// The harmonic bend is as wide as the sphere at half of `k_B T`. Just inside of it there is a
/// rate whose error is not known, and the same bend is narrow enough in the cold.
#[test]
fn a_bend_wider_than_the_sphere_has_no_rate() {
    let rows = |name: &str, bend: f64| {
        let temperatures = "temperatures = [1000.0, 300.0, 100.0]";
        let found = report(&soft(name, temperatures, [bend, STIFF]));
        found["results"].as_array().unwrap().clone()
    };
    let wide = rows("wider", 0.49);
    assert_eq!(wide[0]["status"], "refused", "{}", wide[0]);
    assert!(wide[0]["rate_per_s"].is_null() && wide[0]["classical_rate_per_s"].is_null());
    let reason = wide[0]["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("bend O-C-S is flat") && reason.contains("sphere"),
        "{reason}"
    );
    for rows in [wide, rows("inside", 0.51)] {
        for row in &rows[..2] {
            if row["status"] == "refused" {
                continue;
            }
            assert_eq!(row["status"], "approximate", "{row}");
            assert!(
                row["rate_per_s"].is_number() && row["ln_rate_error"].is_null(),
                "{row}"
            );
            let warning = row["warning"].as_str().unwrap();
            assert!(warning.contains("harmonic bend O-C-S is"), "{warning}");
        }
        assert_ne!(rows[1]["status"], "refused");
        assert_eq!(rows[2]["status"], "ok", "{}", rows[2]);
        assert!(rows[2]["ln_rate_error"].is_number());
    }
}

/// The density of states at an energy has the same harmonic bend.
#[test]
fn a_flat_bend_has_no_rate_at_an_energy() {
    let status = |name: &str, bend: f64| {
        let found = report(&soft(name, "energies_kcal_mol = [40.0]", [bend, STIFF]));
        first(&found)["status"].as_str().unwrap().to_string()
    };
    assert_eq!(status("flat-energy", 0.01), "refused");
    assert_eq!(status("stiff-energy", STIFF), "ok");
}

/// The product falls along its bend, which leaves the crossing flat while the reactant is held.
#[test]
fn a_flat_bend_in_the_crossing_has_no_rate() {
    let row = |name: &str, bends: [f64; 2]| first(&report(&soft(name, THERMAL, bends))).clone();
    let flat = row("flat-crossing", [3.0, -1.5]);
    assert_eq!(flat["status"], "refused", "{flat}");
    let reason = flat["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("crossing point is straight and its bend O-C-S is flat"),
        "{reason}"
    );
    assert_eq!(row("held-crossing", [STIFF; 2])["status"], "ok");
}
