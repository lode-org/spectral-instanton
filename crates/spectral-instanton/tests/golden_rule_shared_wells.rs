//! `golden-rule` for a molecule whose crossing point has a symmetry that its minimum does not
//! have, or the other way round, against the classical integral over all wells.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

const HARTREE_PER_KELVIN: f64 = 3.166_811_563e-6;
const ATOMIC_TIME: f64 = 2.418_884_326_585_7e-17;
const WAVENUMBER: f64 = 219_474.631_363_2;
/// Coupling in hartree.
const COUPLING: f64 = 1e-4;
const TEMPERATURES: [f64; 3] = [300.0, 600.0, 1000.0];

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = Path::new(env!("CARGO_TARGET_TMPDIR")).join("shared-wells.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_shared_wells.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        library
    })
}

/// The text of a structure has its elements and its coordinates in angstrom.
struct Molecule<'a> {
    name: &'a str,
    masses: &'a str,
    minimum: &'a str,
    crossing: &'a str,
    reactant: &'a str,
    product: &'a str,
}

fn rows(molecule: &Molecule) -> Vec<Value> {
    let name = molecule.name;
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("shared-wells-{name}"));
    std::fs::create_dir_all(&place).expect("create the directory");
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    for (file, atoms) in [
        ("minimum.xyz", molecule.minimum),
        ("crossing.xyz", molecule.crossing),
    ] {
        write(file, format!("{}\n\n{atoms}\n", atoms.lines().count()));
    }
    write("reactant.txt", molecule.reactant.to_string());
    write("product.txt", molecule.product.to_string());
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                temperatures = {TEMPERATURES:?}
                [system]
                name = "{name}"
                [model]
                kind = "molecule"
                masses_amu = {masses}
                coupling_cm1 = {coupling}
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#,
            masses = molecule.masses,
            coupling = COUPLING * WAVENUMBER,
            engine = engine().display(),
        ),
    );
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{name}: {error}: {errors}"));
    report["results"].as_array().expect("the rows").clone()
}

/// Sum of a function over the middles of `points` parts of a range, times their length.
fn integral([from, to]: [f64; 2], points: u32, value: impl Fn(f64) -> f64) -> f64 {
    let step = (to - from) / f64::from(points);
    (0..points)
        .map(|k| step * value(from + (f64::from(k) + 0.5) * step))
        .sum()
}

/// `k = 2 pi coupling^2 <delta(gap)>` over all wells in one length and one other coordinate, with
/// the volume element and the energy of the reactant. The gap grows with `slope` along the length
/// and is zero at `seam`.
fn classical(
    temperature: f64,
    [lengths, others]: [[f64; 2]; 2],
    (slope, seam): (f64, &dyn Fn(f64) -> f64),
    weight: &dyn Fn(f64, f64) -> f64,
    reactant: &dyn Fn(f64, f64) -> f64,
) -> f64 {
    let beta = 1.0 / (HARTREE_PER_KELVIN * temperature);
    let density = |r: f64, q: f64| weight(r, q) * (-beta * reactant(r, q)).exp();
    let wells = integral(others, 1000, |q| integral(lengths, 1000, |r| density(r, q)));
    let crossing = integral(others, 1000, |q| density(seam(q), q)) / slope;
    2.0 * std::f64::consts::PI * COUPLING * COUPLING * crossing / wells / ATOMIC_TIME
}

/// Both rates belong to the integral, and the error holds the classical one.
fn assert_rates(
    molecule: &Molecule,
    (crossings, wells): (u64, u64),
    reference: impl Fn(f64) -> f64,
) {
    let name = molecule.name;
    for (row, temperature) in rows(molecule).iter().zip(TEMPERATURES) {
        let number = |key: &str| {
            row[key]
                .as_f64()
                .unwrap_or_else(|| panic!("{name}, {temperature} K, {key}: {row:#}"))
        };
        let channel = &row["channels"][0];
        assert_eq!(channel["equivalent_crossings"], crossings, "{name}");
        assert_eq!(channel["wells_at_a_crossing"], wells, "{name}");
        let of = |key: &str| (number(key) / reference(temperature)).ln();
        let [rate, classical, error] = [
            of("rate_per_s"),
            of("classical_rate_per_s"),
            number("ln_rate_error"),
        ];
        let all = format!("{name}, {temperature} K: {rate} {classical} {error}");
        assert!(classical.abs() < error + 0.03, "{all}");
        assert!((rate - classical).abs() < 0.05, "{all}");
        // The first order takes the top between two wells into the rate, which is 0.2 too high without.
        assert!(classical.abs() < 0.05, "{all}");
        assert!(error < 0.75, "{all}");
        // The wells decide, and the error has the parts of the path and of the vibrations beside
        // theirs, up to 0.13 here.
        let warning = row["warning"].as_str().unwrap_or_default();
        let is_wide = warning.contains("share each crossing point");
        let limit = 1.2_f64.ln();
        assert!(!is_wide || wells > 1 && error > limit, "{all}");
        assert!(is_wide || wells == 1 || error < limit + 0.13, "{all}");
        // Between two wells the reactant curves down on a straight line, and not along the crossing.
        assert!(!warning.contains("the reactant curves down"), "{warning}");
        let status = ["ok", "approximate"][usize::from(is_wide)];
        assert_eq!(row["status"], status, "{all}: {warning}");
    }
}

/// A chain of four different atoms. The torsion has the energy `p1 cos + p2 cos^2`, and the
/// middle bond has other lengths in the two states.
fn chain(temperature: f64, energies: [f64; 2], [reactant, product]: [[f64; 2]; 2]) -> f64 {
    const SPRING: f64 = 0.4;
    const BONDS: [f64; 2] = [2.6, 3.2];
    let turned =
        |[first, second]: [f64; 2], angle: f64| first * angle.cos() + second * angle.cos().powi(2);
    let energy = |r: f64, angle: f64| {
        energies[0] + 0.5 * SPRING * (r - BONDS[0]).powi(2) + turned(reactant, angle)
    };
    let slope = SPRING * (BONDS[1] - BONDS[0]);
    let seam = |angle: f64| {
        let apart = energies[1] - energies[0] + turned(product, angle) - turned(reactant, angle);
        0.5 * (BONDS[0] + BONDS[1]) + apart / slope
    };
    let ranges = [[1.6, 3.6], [0.0, 2.0 * std::f64::consts::PI]];
    classical(temperature, ranges, (slope, &seam), &|r, _| r * r, &energy)
}

const PLANAR: &str = "F 0.0 0.0 0.0\nO 0.179920252 1.042949081 0.0\n";

#[test]
fn a_chiral_reactant_has_half_of_a_planar_crossing() {
    let molecule = Molecule {
        name: "chiral-reactant",
        masses: "[400.0, 4800.0, 6400.0, 500.0]",
        minimum: &format!(
            "{PLANAR}S 1.555781 1.042949081 0.0\nCl 1.735701252 1.564423621 0.903220399"
        ),
        crossing: &format!("{PLANAR}S 1.714534163 1.042949081 0.0\nCl 1.894454415 2.085898162 0.0"),
        reactant: "0.01 0.4 2.0 0.4 2.6 0.4 2.0 0.3 0.17 0.3 0.17 0.04 0.04",
        product: "0.21 0.4 2.0 0.4 3.2 0.4 2.0 0.3 0.17 0.3 0.17 0.2 0.0",
    };
    assert_rates(&molecule, (1, 2), |temperature| {
        chain(temperature, [0.01, 0.21], [[0.04, 0.04], [0.2, 0.0]])
    });
}

#[test]
fn a_planar_reactant_has_both_hands_of_a_chiral_crossing() {
    let molecule = Molecule {
        name: "chiral-crossing",
        masses: "[400.0, 4800.0, 6400.0, 500.0]",
        minimum: &format!("{PLANAR}S 1.555781 1.042949081 0.0\nCl 1.735701252 2.085898162 0.0"),
        crossing: &format!(
            "{PLANAR}S 1.714534163 1.042949081 0.0\nCl 1.894454415 1.703483499 0.807116515"
        ),
        reactant: "0.04 0.4 2.0 0.4 2.6 0.4 2.0 0.3 0.17 0.3 0.17 0.04 0.0",
        product: "0.0495 0.4 2.0 0.4 3.2 0.4 2.0 0.3 0.17 0.3 0.17 0.15 0.15",
    };
    assert_rates(&molecule, (2, 1), |temperature| {
        chain(temperature, [0.04, 0.0495], [[0.04, 0.0], [0.15, 0.15]])
    });
}

#[test]
fn two_unequal_bonds_have_half_of_the_crossing_where_they_are_equal() {
    let molecule = Molecule {
        name: "unequal-bonds",
        masses: "[4800.0, 6400.0, 4800.0]",
        minimum: "O 0.0 0.0 0.0\nS 1.508155051 0.0 0.0\nO 1.719561347 1.22546517 0.0",
        crossing: "O 0.0 0.0 0.0\nS 1.481696191 0.0 0.0\nO 1.733584543 1.460128713 0.0",
        reactant: "0.0046875 0.8 2.6 -0.15 1.2 0.3 0.17",
        product: "0.0046875 0.8 3.0 0.6 0.0 0.3 0.17",
    };
    let slope = 0.8 * (3.0 - 2.6);
    let seam = |d: f64| 2.8 + (0.75 * d * d - 1.2 * d.powi(4)) / slope;
    let energy =
        |s: f64, d: f64| 0.004_687_5 + 0.4 * (s - 2.6_f64).powi(2) - 0.15 * d * d + 1.2 * d.powi(4);
    let weight = |s: f64, d: f64| (s * s - d * d).powi(2);
    assert_rates(&molecule, (1, 2), |temperature| {
        classical(
            temperature,
            [[1.6, 3.6], [-1.0, 1.0]],
            (slope, &seam),
            &weight,
            &energy,
        )
    });
}

/// Two equal atoms on surfaces that are not equal in them, as in a model or in a force field with a
/// type for each atom. The crossing point is 0.05 bohr from its image, but the forces are not those
/// of the image, so no second well shares it.
#[test]
fn unequal_forces_at_two_almost_equal_bonds_make_no_second_well() {
    let molecule = Molecule {
        name: "unequal-forces",
        masses: "[4800.0, 6400.0, 4800.0]",
        minimum: "O 0.0 0.0 0.0\nS 1.252386066 0.0 0.0\nO 1.507273089 1.477511198 0.0",
        crossing: "O 0.0 0.0 0.0\nS 1.473705615 0.0 0.0\nO 1.728589639 1.477493815 0.0",
        reactant: "0.0081666666666666676 0.8 2.6 0.15 0.0 0.3 0.17 0.07",
        product: "0.0081666666666666676 0.8 3.0 0.15 0.0 0.3 0.17 -0.05",
    };
    let bottom = 0.07 * 0.07 / 0.6;
    let slope = 0.8 * (3.0 - 2.6);
    let seam = |d: f64| 2.8 - 0.12 * d / slope;
    let energy = |s: f64, d: f64| bottom + 0.4 * (s - 2.6_f64).powi(2) + 0.15 * d * d + 0.07 * d;
    let weight = |s: f64, d: f64| (s * s - d * d).powi(2);
    assert_rates(&molecule, (1, 1), |temperature| {
        classical(
            temperature,
            [[1.6, 3.6], [-1.2, 1.0]],
            (slope, &seam),
            &weight,
            &energy,
        )
    });
}
