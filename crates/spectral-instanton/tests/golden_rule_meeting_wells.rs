//! `golden-rule` for three atoms in files whose minimum is symmetric only by its energy. Equal
//! atoms make wells of it that run into each other, and the rate has the partition function of one.

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

const WAVENUMBER: f64 = 219_474.631_363_2;
const COUPLING: f64 = 1e-4;
const PAIRS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];

/// Harmonic springs between the atoms.
struct Springs {
    energy: f64,
    constants: [f64; 3],
    lengths: [f64; 3],
}

impl Springs {
    fn forces(&self, distances: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|k| self.constants[k] * (distances[k] - self.lengths[k]))
    }

    fn energy(&self, distances: [f64; 3]) -> f64 {
        let forces = self.forces(distances);
        let parts = (0..3).map(|k| 0.5 * forces[k] * (distances[k] - self.lengths[k]));
        self.energy + parts.sum::<f64>()
    }

    /// The file of the surface at the structure with these distances.
    fn file(&self, elements: [&str; 3], distances: [f64; 3]) -> Value {
        let [a, b, c] = distances;
        let cosine = (a * a + b * b - c * c) / (2.0 * a * b);
        let sine = (1.0 - cosine * cosine).sqrt();
        let x = [0.0, 0.0, 0.0, a, 0.0, 0.0, b * cosine, b * sine, 0.0];
        let forces = self.forces(distances);
        let (mut gradient, mut hessian) = ([0.0; 9], [0.0; 81]);
        for (k, [i, j]) in PAIRS.into_iter().enumerate() {
            let way: [f64; 3] =
                std::array::from_fn(|n| (x[3 * j + n] - x[3 * i + n]) / distances[k]);
            for n in 0..3 {
                gradient[3 * j + n] += forces[k] * way[n];
                gradient[3 * i + n] -= forces[k] * way[n];
                for m in 0..3 {
                    let across = f64::from(u8::from(n == m)) - way[n] * way[m];
                    let second =
                        self.constants[k] * way[n] * way[m] + forces[k] / distances[k] * across;
                    for (p, q, sign) in [(i, i, 1.0), (j, j, 1.0), (i, j, -1.0), (j, i, -1.0)] {
                        hessian[9 * (3 * p + n) + 3 * q + m] += sign * second;
                    }
                }
            }
        }
        json!({
            "elements": elements,
            "coordinates_bohr": x.to_vec(),
            "energy_hartree": self.energy(distances),
            "gradient_hartree_bohr": gradient.to_vec(),
            "hessian_hartree_bohr2": hessian.to_vec(),
        })
    }
}

/// Temperature, exact rate per second and status of a row.
type Expected = (f64, f64, &'static str);

struct Case {
    name: &'static str,
    elements: [&'static str; 3],
    masses: [f64; 3],
    minimum: [f64; 3],
    crossing: [f64; 3],
    constants: [[f64; 3]; 2],
    crossings: u64,
    rows: &'static [Expected],
}

fn check(case: &Case) {
    let name = case.name;
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("meeting-wells-{name}"));
    std::fs::create_dir_all(&place).expect("create the directory");
    let [constants, others] = case.constants;
    let reactant = Springs {
        energy: 0.0,
        constants,
        lengths: case.minimum,
    };
    // The forces of the two states are opposite, so this is their lowest crossing.
    let forces = reactant.forces(case.crossing);
    let mut product = Springs {
        energy: 0.0,
        constants: others,
        lengths: std::array::from_fn(|k| case.crossing[k] + forces[k] / others[k]),
    };
    product.energy = reactant.energy(case.crossing) - product.energy(case.crossing);
    for (file, surface, distances) in [
        ("minimum.json", &reactant, case.minimum),
        ("reactant.json", &reactant, case.crossing),
        ("product.json", &product, case.crossing),
    ] {
        let text = surface.file(case.elements, distances).to_string();
        std::fs::write(place.join(file), text).expect("write the file");
    }
    let temperatures: Vec<f64> = case.rows.iter().map(|row| row.0).collect();
    let config = format!(
        r#"
            schema_version = 1
            temperatures = {temperatures:?}
            [system]
            name = "{name}"
            [model]
            kind = "molecule"
            masses_amu = {masses:?}
            coupling_cm1 = {coupling}
            [model.surfaces]
            kind = "quadratic"
            minimum = "minimum.json"
            reactant = "reactant.json"
            product = "product.json"
        "#,
        masses = case.masses,
        coupling = COUPLING * WAVENUMBER,
    );
    std::fs::write(place.join("config.toml"), config).expect("write the configuration");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["golden-rule", "config.toml"])
        .current_dir(&place)
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{name}: {error}: {errors}"));
    let rows = report["results"].as_array().expect("the rows");
    assert_eq!(rows.len(), case.rows.len());
    for (row, (temperature, exact, status)) in rows.iter().zip(case.rows) {
        let number = |key: &str| {
            row[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{key}: {row:#}"))
        };
        let off = (number("rate_per_s") / exact).ln();
        let error = number("ln_rate_error");
        let warning = row["warning"].as_str().unwrap_or_default();
        let all = format!("{name}, {temperature} K: {off} {error} {warning}");
        assert_eq!(
            row["channels"][0]["equivalent_crossings"], case.crossings,
            "{all}"
        );
        assert!(off > -0.05 && off < error, "{all}");
        assert_eq!(row["status"], *status, "{all}");
        let says_so = warning.contains("the minimum may not be symmetric");
        assert_eq!(says_so, !case.name.starts_with("equal"), "{all}");
    }
}

/// The exact rates are the classical integral over the three distances on the lower one of the
/// surface and its image, with 541 points along each distance.
#[test]
fn two_bonds_that_are_almost_equal_have_an_error_for_their_other_well() {
    let case = |name, first, rows| Case {
        name,
        elements: ["S", "O", "O"],
        masses: [3.2e4, 1.6e4, 1.6e4],
        minimum: [first, 3.05, 3.1],
        crossing: [3.5, 3.1, 3.2],
        constants: [[0.12, 0.12, 0.2], [0.3, 0.45, 0.3]],
        crossings: 2,
        rows,
    };
    check(&case(
        "equal",
        3.05,
        &[(300.0, 1.185e5, "ok"), (1000.0, 1.172e9, "ok")],
    ));
    // 0.09, 0.3 and 0.75 kcal/mol.
    let rows = &[
        (100.0, 3.210e-5, "approximate"),
        (300.0, 6.849e5, "ok"),
        (1000.0, 1.962e9, "ok"),
    ];
    check(&case("near", 3.0846, rows));
    let rows = &[
        (100.0, 2.210e-3, "approximate"),
        (300.0, 2.702e6, "approximate"),
    ];
    check(&case("apart", 3.1132, rows));
    let rows = &[
        (100.0, 3.567e-1, "approximate"),
        (300.0, 1.417e7, "approximate"),
    ];
    check(&case("far", 3.15, rows));
}

/// The two bonds are equal at the crossing point, so both wells have the same one. The springs make
/// the forces equal there too.
#[test]
fn two_wells_with_one_crossing_have_the_same_error() {
    let case = |name, first: f64, rows| Case {
        name,
        elements: ["S", "O", "O"],
        masses: [1.6e5; 3],
        minimum: [first, 3.05, 3.1],
        crossing: [3.4, 3.4, 3.2],
        constants: [[0.12 * (3.4 - 3.05) / (3.4 - first), 0.12, 0.2], [0.3; 3]],
        crossings: 1,
        rows,
    };
    let rows = &[(100.0, 4.149e-11, "ok"), (300.0, 5.423e3, "ok")];
    check(&case("equal-shared", 3.05, rows));
    // 0.33 kcal/mol.
    let rows = &[
        (100.0, 1.797e-9, "approximate"),
        (300.0, 1.681e4, "approximate"),
    ];
    check(&case("shared", 3.1132, rows));
}

/// The same with the lowest one of the six surfaces that three equal atoms make.
#[test]
fn three_equal_atoms_have_an_error_for_all_their_wells() {
    let case = |name, minimum, crossing, second, crossings, rows| Case {
        name,
        elements: ["O"; 3],
        masses: [1.6e5; 3],
        minimum,
        crossing,
        constants: [[0.12; 3], [0.3, second, second]],
        crossings,
        rows,
    };
    let crossing = [3.5, 3.1, 3.1];
    let rows = &[
        (100.0, 2.641, "approximate"),
        (300.0, 3.845e7, "approximate"),
        (1000.0, 8.765e9, "ok"),
    ];
    check(&case("three", [3.1346, 3.1, 3.1], crossing, 0.33, 3, rows));
    let rows = &[
        (100.0, 9.587e1, "approximate"),
        (300.0, 1.257e8, "approximate"),
        (1000.0, 1.261e10, "approximate"),
    ];
    check(&case(
        "three-steps",
        [3.1632, 3.1, 3.1316],
        crossing,
        0.33,
        3,
        rows,
    ));
}
