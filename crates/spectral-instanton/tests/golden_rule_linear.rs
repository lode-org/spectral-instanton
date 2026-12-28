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

/// One state in a harmonic surface, with the second bond longer by `stretch`.
fn state(stretch: f64, product: bool, place: &dyn Fn(usize, [f64; 3]) -> [f64; 3]) -> Value {
    let [first, second] = [BONDS[0], BONDS[1] + stretch];
    let [k1, k2] = [STRETCHES[0], if product { 0.0 } else { STRETCHES[1] }];
    let slope = if product { -SLOPE } else { k2 * stretch };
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
    let energy = if product {
        HEIGHT - SLOPE * stretch
    } else {
        0.5 * k2 * stretch * stretch
    };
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
    let folder: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("linear-{name}"));
    std::fs::create_dir_all(&folder).unwrap();
    let crossing = (-SLOPE + (SLOPE * SLOPE + 2.0 * STRETCHES[1] * HEIGHT).sqrt()) / STRETCHES[1];
    for (file, stretch, product) in [
        ("minimum", 0.0, false),
        ("reactant", crossing, false),
        ("product", crossing, true),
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
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(&config)
        .output()
        .unwrap();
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

#[test]
fn an_almost_linear_molecule_says_how_it_was_counted() {
    let place = |atom: usize, [x, y, z]: [f64; 3]| [x + if atom == 1 { 1e-4 } else { 0.0 }, y, z];
    let found = run("almost", THERMAL, &place);
    assert_eq!(found["modes"], 3);
    let warning = first(&found)["warning"].as_str().unwrap();
    for part in [
        "e-5 bohr in the reactant minimum and",
        "e-5 bohr in the crossing point",
        "almost linear",
    ] {
        assert!(warning.contains(part), "{warning}");
    }
    assert!(
        warning.contains("counted as bent, with 3 rotations"),
        "{warning}"
    );
}

/// The minimum has more decimals than the crossing point.
#[test]
fn a_linear_minimum_with_a_bent_crossing_point_is_refused_with_the_reason() {
    let place = |atom: usize, [x, y, z]: [f64; 3]| {
        [x + if atom == 1 && z > 0.0 { 1e-3 } else { 0.0 }, y, z]
    };
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("linear-mixed");
    run("mixed", THERMAL, &place);
    let straight = state(0.0, false, &|_, x| x).to_string();
    std::fs::write(folder.join("minimum.json"), straight).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(folder.join("linear.toml"))
        .output()
        .unwrap();
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let row = first(&report);
    assert_eq!(row["status"], "refused");
    let warning = row["warning"].as_str().unwrap();
    assert!(
        warning.contains("bohr in the crossing point. This is almost linear"),
        "{warning}"
    );
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("give its coordinates with six decimals"),
        "{reason}"
    );
}
