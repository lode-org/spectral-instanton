//! `golden-rule` for a molecule whose stretch has a flat part next to its minimum, against the
//! exact rate.

use std::path::Path;
use std::process::Command;

use serde_json::Value;

const ELECTRON_MASSES: f64 = 1_822.888_486_209;
const WAVENUMBER: f64 = 4.556_335_252_912e-6;
const BOHR: f64 = 0.529_177_210_903;
const MASSES: [f64; 3] = [16.0, 200.6, 16.0];
const LENGTH: f64 = 3.6;
const COSINE: f64 = -0.2;

/// The energy of the reactant is `w q^2 / 2` in the difference of the two bonds. In their sum its
/// slope is `w x (1 + 0.3 x)^2`, which is zero at `x = -10/3` without a second well. The product
/// is a line in the difference and a parabola in the sum. The bend is the same in both.
///
/// The exact `ln k` is that of the levels of both stretches: the reactant on a grid, the product as
/// Airy functions times oscillators. Rotation and bend are a weight `(a b)^2 u / sinh u` of the
/// bond lengths `a` and `b`, with `u` half of the quantum of the bend at these lengths over `k T`.
/// Without them it is 16.1307. It is the same to 1e-9 on grids of 5720 and 10384 points, and was
/// computed without the code of this crate.
#[test]
fn a_flat_stretch_is_in_the_error() {
    let exact = 16.173_164_2;
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("flat-well");
    std::fs::create_dir_all(&folder).expect("create the directory");
    let library = folder.join("two-stretches.so");
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_stretches.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O2", "-o"])
        .arg(&library)
        .arg(&source)
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());

    let [end, middle] = [MASSES[0], MASSES[1]].map(|mass| 1.0 / (mass * ELECTRON_MASSES));
    let along = (end + middle * (1.0 - COSINE)).sqrt().recip();
    let both = (end + middle * (1.0 + COSINE)).sqrt().recip();
    let bend = (450.0 * WAVENUMBER).powi(2) * LENGTH * LENGTH
        / (2.0 * (1.0 - COSINE * COSINE) * (end + middle - middle * COSINE));
    let [slow, fast] = [300.0, 640.0].map(|w| w * WAVENUMBER);
    let seam = -3.0 / slow.sqrt();
    let steep = -0.7 * slow * slow * seam;

    let mut reactant = [0.0; 25];
    reactant[10] = 0.5 * slow * slow;
    reactant[2] = 0.5 * fast * fast;
    reactant[3] = 0.2 * fast.powf(2.5);
    reactant[4] = 0.0225 * fast.powi(3);
    let mut product = [0.0; 25];
    product[0] = 0.5 * (slow * seam).powi(2) - steep * seam;
    product[5] = steep;
    product[2] = 0.5 * fast * fast;

    let write = |file: &str, text: String| std::fs::write(folder.join(file), text).expect("write");
    for (file, numbers) in [("reactant.txt", reactant), ("product.txt", product)] {
        let start = both * LENGTH * std::f64::consts::SQRT_2;
        let others = [along, both, start, bend, COSINE];
        let all = numbers.iter().chain(&others);
        write(file, all.map(|v| format!("{v:.17e} ")).collect());
    }
    for (file, change) in [("minimum.xyz", 0.0), ("crossing.xyz", seam)] {
        let half = change / along * std::f64::consts::FRAC_1_SQRT_2;
        let [a, b] = [LENGTH + half, LENGTH - half].map(|length| length * BOHR);
        let (x, z) = (a * (1.0 - COSINE * COSINE).sqrt(), a * COSINE);
        write(
            file,
            format!("3\n\nO {x:.14} 0 {z:.14}\nHg 0 0 0\nF 0 0 {b:.14}\n"),
        );
    }
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                temperatures = [400.0]
                [system]
                name = "flat stretch"
                [model]
                kind = "molecule"
                masses_amu = {MASSES:?}
                coupling_cm1 = {coupling}
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#,
            coupling = 1e-5 / WAVENUMBER,
            engine = library.display(),
        ),
    );
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(folder.join("config.toml"))
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"));
    let row = &report["results"][0];
    let number = |key: &str| {
        row[key]
            .as_f64()
            .unwrap_or_else(|| panic!("{key}: {row:#}"))
    };
    let [off, error] = [number("ln_rate") - exact, number("ln_rate_error")];
    assert_eq!(row["status"], "ok", "{row:#}");
    assert!((off - 0.227).abs() < 0.01, "{off}");
    assert!(off < error && error < 0.4, "{off} {error}");
}
