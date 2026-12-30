//! `golden-rule` for H-Hg-H in files whose antisymmetric stretch gets steeper or softer from the
//! minimum to the crossing point. The exact rates are sums over the levels of the stretch on a
//! grid, with Airy functions for the product, from a script that has no formula of the program.

use std::path::Path;
use std::process::Command;

use serde_json::{json, Value};

const AMU: f64 = 1822.888_486_209;
const WAVENUMBER: f64 = 4.556_335_252_912e-6;
const COUPLING: f64 = 1e-4;
const MASSES: [f64; 3] = [1.008, 200.6, 1.008];
const BOND: f64 = 3.6;
const COSINE: f64 = -0.2;

/// Energy and slope along the mass-weighted stretch.
type Curve<'a> = &'a dyn Fn(f64) -> (f64, f64);

fn stretch_mass() -> f64 {
    1.0 / (1.0 / (MASSES[0] * AMU) + (1.0 - COSINE) / (MASSES[1] * AMU))
}

fn length(x: [f64; 3]) -> f64 {
    x.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Energy and gradient with harmonic springs along the sum of the bonds and the cosine.
fn surface(curve: Curve, x: &[f64]) -> (f64, Vec<f64>) {
    let [light, heavy] = [MASSES[0], MASSES[1]].map(|mass| 1.0 / (mass * AMU));
    let sum_spring = (700.0 * WAVENUMBER).powi(2) / (light + heavy * (1.0 + COSINE));
    let sine2 = 1.0 - COSINE * COSINE;
    let of_bonds = 2.0 * (light + heavy) - 2.0 * heavy * COSINE;
    let cosine_spring = (450.0 * WAVENUMBER).powi(2) * BOND * BOND / (sine2 * of_bonds);

    let bond = |atom: usize| -> [f64; 3] { std::array::from_fn(|k| x[3 * atom + k] - x[3 + k]) };
    let bonds = [bond(0), bond(2)];
    let lengths = bonds.map(length);
    let units: [[f64; 3]; 2] =
        std::array::from_fn(|n| std::array::from_fn(|k| bonds[n][k] / lengths[n]));
    let cosine: f64 = (0..3).map(|k| units[0][k] * units[1][k]).sum();
    let root = (stretch_mass() / 2.0).sqrt();
    let (energy, slope) = curve(root * (lengths[0] - lengths[1]));
    let sum = (lengths[0] + lengths[1] - 2.0 * BOND) / 2.0_f64.sqrt();
    let by_sum = sum_spring * sum / 2.0_f64.sqrt();
    let by_length = [slope * root + by_sum, by_sum - slope * root];
    let by_cosine = cosine_spring * (cosine - COSINE);

    let mut gradient = vec![0.0; 9];
    for n in 0..2 {
        for k in 0..3 {
            let turned = (units[1 - n][k] - cosine * units[n][k]) / lengths[n];
            let force = by_length[n] * units[n][k] + by_cosine * turned;
            gradient[6 * n + k] += force;
            gradient[3 + k] -= force;
        }
    }
    let springs = sum_spring * sum * sum + cosine_spring * (cosine - COSINE).powi(2);
    (energy + 0.5 * springs, gradient)
}

/// The structure with this stretch.
fn structure(stretch: f64) -> Vec<f64> {
    let half = stretch / (2.0 * stretch_mass()).sqrt();
    let [a, b] = [BOND + half, BOND - half];
    let sine = (1.0 - COSINE * COSINE).sqrt();
    vec![a * sine, 0.0, a * COSINE, 0.0, 0.0, 0.0, 0.0, 0.0, b]
}

fn file(curve: Curve, x: &[f64]) -> Value {
    let step = 2e-4;
    let mut hessian = Vec::new();
    for i in 0..9 {
        let at = |steps: f64| {
            let mut x = x.to_vec();
            x[i] += steps * step;
            surface(curve, &x).1
        };
        let [one, back, two, far] = [1.0, -1.0, 2.0, -2.0].map(at);
        hessian.extend((0..9).map(|j| {
            (8.0 * (one[j] - back[j]) - (two[j] - far[j])) / (12.0 * step)
        }));
    }
    let (energy, gradient) = surface(curve, x);
    json!({
        "elements": ["H", "Hg", "H"],
        "coordinates_bohr": x,
        "energy_hartree": energy,
        "gradient_hartree_bohr": gradient,
        "hessian_hartree_bohr2": hessian,
    })
}

/// The row at 300 K. The product is a line through the crossing point with a slope opposite to
/// that of the reactant and `steeper` times as large.
fn row(name: &str, curve: Curve, minimum: Vec<f64>, crossing: f64, steeper: f64) -> Value {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("both-files-{name}"));
    std::fs::create_dir_all(&place).unwrap();
    let (height, slope) = curve(crossing);
    let line = |q: f64| (height - steeper * slope * (q - crossing), -steeper * slope);
    let hop = structure(crossing);
    for (file_name, content) in [
        ("minimum", file(curve, &minimum)),
        ("reactant", file(curve, &hop)),
        ("product", file(&line, &hop)),
    ] {
        let path = place.join(format!("{file_name}.json"));
        std::fs::write(path, content.to_string()).unwrap();
    }
    let coupling = COUPLING / WAVENUMBER;
    let config = format!(
        "schema_version = 1\ntemperatures = [300.0]\n[system]\nname = \"{name}\"\n[model]\n\
         kind = \"molecule\"\nmasses_amu = {MASSES:?}\ncoupling_cm1 = {coupling}\n\
         [model.surfaces]\nkind = \"quadratic\"\nminimum = \"minimum.json\"\n\
         reactant = \"reactant.json\"\nproduct = \"product.json\"\n"
    );
    std::fs::write(place.join("config.toml"), config).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args(["golden-rule", "config.toml"])
        .current_dir(&place)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout).expect(&text);
    report["results"][0].clone()
}

fn number(row: &Value, key: &str) -> f64 {
    row[key].as_f64().unwrap_or_else(|| panic!("{key}: {row}"))
}

/// `k q^2 / 2 + c q^4` with six times the second derivative at the crossing point. With the
/// quadratic surfaces alone the rate was 3.45 too low in the logarithm.
#[test]
fn a_well_that_gets_steeper_has_the_rate_of_a_surface_through_both_files() {
    let (k, c) = (1.038_009_546_846_432_7e-5, 3.445_923_380_586_32e-8);
    let curve = |q: f64| (0.5 * k * q * q + c * q.powi(4), k * q + 4.0 * c * q.powi(3));
    let row = row("steeper", &curve, structure(0.0), -15.843_723_058_517_938, 2.0);
    let off = number(&row, "ln_rate") - 23.542_06;
    assert!(off.abs() < 0.2, "{off}");
    assert!(number(&row, "ln_rate_error") > off.abs(), "{row}");
    assert_eq!(row["status"], "approximate");
    let both = &row["channels"][0]["anharmonic_reactant"];
    assert_eq!(both["is_through_both_files"], true);
    let quadratic = number(both, "ln_rate_of_quadratic_surfaces");
    assert!(number(both, "ln_rate_through_both_files") - quadratic > 3.0, "{both}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("gets steeper on the way"), "{warning}");
}

/// The files do not say how far the well goes on getting softer, so the row keeps its rate.
#[test]
fn a_well_that_gets_softer_keeps_its_rate_with_a_wide_error() {
    let (k, l) = (1.328_652_219_963_434e-5, 24.157_510_033_906_39);
    let curve = |q: f64| {
        let root = (1.0 + (q / l).powi(2)).sqrt();
        (k * l * l * (root - 1.0), k * q / root)
    };
    let row = row("softer", &curve, structure(0.0), -33.508_632_495_489_64, 4.0);
    let off = number(&row, "ln_rate") - 21.928_70;
    assert!((off - 0.44).abs() < 0.01, "{off}");
    assert!(number(&row, "ln_rate_error") > off, "{row}");
    assert_eq!(row["status"], "approximate");
    let both = &row["channels"][0]["anharmonic_reactant"];
    assert_eq!(both["is_through_both_files"], false);
    let kept = number(both, "ln_rate_of_quadratic_surfaces");
    assert!((number(&row, "ln_rate") - kept - 2.0_f64.ln()).abs() < 1e-9, "{row}");
    let warning = row["warning"].as_str().unwrap();
    assert!(warning.contains("softer, at least in one direction"), "{warning}");
}

/// The other well of the stretch is the same one with its hydrogen atoms swapped.
#[test]
fn the_minimum_can_have_another_order_of_equal_atoms() {
    let (b, own) = (9.960_008_985_253_223e-5, -6.195_254_999_622_319);
    let curve = |q: f64| {
        let part = (q / own).powi(2) - 1.0;
        (b * part * part, 4.0 * b * part * q / (own * own))
    };
    let [near, swapped] = [("near", own), ("swapped", -own)]
        .map(|(name, bottom)| row(name, &curve, structure(bottom), -16.757_737_038_634_28, 2.0));
    for key in ["ln_rate", "ln_rate_error"] {
        let [a, b] = [&near, &swapped].map(|row| number(row, key));
        assert!((a - b).abs() < 1e-5, "{key}: {a} {b}");
    }
    assert_eq!(near["channels"][0]["anharmonic_reactant"]["is_through_both_files"], true);
}
