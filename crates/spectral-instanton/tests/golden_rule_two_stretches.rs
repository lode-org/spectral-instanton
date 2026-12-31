//! `golden-rule` for a molecule of three atoms with two stretches that are not harmonic, against
//! the exact rate.

use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

const ELECTRON_MASSES: f64 = 1_822.888_486_209;
const WAVENUMBER: f64 = 4.556_335_252_912e-6;
const HARTREE_PER_KELVIN: f64 = 3.166_811_563e-6;
const BOHR: f64 = 0.529_177_210_903;
const MASSES: [f64; 3] = [16.0, 200.6, 16.0];
const LENGTH: f64 = 3.6;
const COSINE: f64 = -0.2;
const KELVIN: f64 = 400.0;

/// The energy of a state is `sum c_ij q^i s^j` with `q` in the difference of the two bonds and `s`
/// in their sum, both weighted with the mass. The bend is the same in both states.
struct Molecule<'a> {
    name: &'a str,
    ends: [&'a str; 2],
    reactant: [f64; 25],
    product: [f64; 25],
    minimum: [f64; 2],
    crossing: [f64; 2],
    /// In 1/cm.
    bend: f64,
}

fn engine() -> &'static str {
    static BUILT: OnceLock<String> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = Path::new(env!("CARGO_TARGET_TMPDIR")).join("two-stretches.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_stretches.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        library.display().to_string()
    })
}

fn row(molecule: &Molecule) -> Value {
    let name = molecule.name;
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("two-stretches-{name}"));
    std::fs::create_dir_all(&folder).expect("create the directory");
    let write = |file: &str, text: String| std::fs::write(folder.join(file), text).expect("write");

    let [end, middle] = [MASSES[0], MASSES[1]].map(|mass| 1.0 / (mass * ELECTRON_MASSES));
    let along = (end + middle * (1.0 - COSINE)).sqrt().recip();
    let both = (end + middle * (1.0 + COSINE)).sqrt().recip();
    let bend = (molecule.bend * WAVENUMBER).powi(2) * LENGTH * LENGTH
        / (2.0 * (1.0 - COSINE * COSINE) * (end + middle - middle * COSINE));
    let start = both * LENGTH * std::f64::consts::SQRT_2;
    for (file, numbers) in [
        ("reactant.txt", &molecule.reactant),
        ("product.txt", &molecule.product),
    ] {
        let others = [along, both, start, bend, COSINE];
        let all = numbers.iter().chain(&others);
        write(file, all.map(|v| format!("{v:.17e} ")).collect());
    }
    let [first, last] = molecule.ends;
    for (file, [q, s]) in [
        ("minimum.xyz", molecule.minimum),
        ("crossing.xyz", molecule.crossing),
    ] {
        let [q, s] = [q / along, s / both].map(|way| way * std::f64::consts::FRAC_1_SQRT_2);
        let [a, b] = [LENGTH + s + q, LENGTH + s - q].map(|length| length * BOHR);
        let (x, z) = (a * (1.0 - COSINE * COSINE).sqrt(), a * COSINE);
        write(
            file,
            format!("3\n\n{first} {x:.14} 0 {z:.14}\nHg 0 0 0\n{last} 0 0 {b:.14}\n"),
        );
    }
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                temperatures = [{KELVIN:?}]
                [system]
                name = "{name}"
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
            engine = engine(),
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
    report["results"][0].clone()
}

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key}: {row:#}"))
}

/// The energy of the reactant is `w q^2 / 2` in the difference of the two bonds. In their sum its
/// slope is `w x (1 + 0.3 x)^2`, which is zero at `x = -10/3` without a second well. The product
/// is a line in the difference and a parabola in the sum.
///
/// The exact `ln k` is that of the levels of both stretches: the reactant on a grid, the product as
/// Airy functions times oscillators. Rotation and bend are a weight `(a b)^2 u / sinh u` of the
/// bond lengths `a` and `b`, with `u` half of the quantum of the bend at these lengths over `k T`.
/// Without them it is 16.1307. It is the same to 1e-9 on grids of 5720 and 10384 points, and was
/// computed without the code of this crate.
#[test]
fn a_flat_stretch_is_in_the_error() {
    let exact = 16.173_164_2;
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

    let row = row(&Molecule {
        name: "flat",
        ends: ["O", "F"],
        reactant,
        product,
        minimum: [0.0; 2],
        crossing: [seam, 0.0],
        bend: 450.0,
    });
    let [off, error] = [
        number(&row, "ln_rate") - exact,
        number(&row, "ln_rate_error"),
    ];
    assert_eq!(row["status"], "ok", "{row:#}");
    assert!((off - 0.227).abs() < 0.01, "{off}");
    assert!(off < error && error < 0.4, "{off} {error}");
}

/// Two wells in the difference of the bonds with a top of `4 k_B T` between them, and a crossing
/// where the bonds are equal. The product is a line in the sum and a parabola in the difference,
/// and `along` is the wavenumber along the crossing. A soft vibration there is not harmonic by far.
///
/// The exact `ln k` is that of the levels, as above, with the mean of `(r1 r2)^2` over them for the
/// rotation and the bend.
#[test]
fn two_wells_with_one_crossing_have_the_first_order_in_the_rate() {
    for (along, exact, harmonic, expected, tunnelling) in [
        (280.0, 13.869_563_2, 0.612, -0.079, 2.058),
        (200.0, 14.063_553_4, 1.429, 1.429, 3.959),
    ] {
        let thermal = HARTREE_PER_KELVIN * KELVIN;
        let [side, sum, along] = [600.0, 500.0, along].map(|w| w * WAVENUMBER);
        let (top, share) = (4.0 * thermal, 0.35);
        let apart = 8.0 * top / (side * side);
        let seam = 2.0 / sum.sqrt();
        let height = top + 0.5 * (sum * seam).powi(2);
        let steep = -sum * sum * seam * (1.0 - share) / share;

        let mut reactant = [0.0; 25];
        reactant[0] = top;
        reactant[10] = -2.0 * top / apart;
        reactant[20] = top / (apart * apart);
        reactant[2] = 0.5 * sum * sum;
        let mut product = [0.0; 25];
        product[0] = height - steep * seam;
        product[1] = steep;
        product[10] = 0.5 * (along * along + (1.0 - share) * 0.5 * side * side) / share;

        let row = row(&Molecule {
            name: "shared",
            ends: ["O", "O"],
            reactant,
            product,
            minimum: [apart.sqrt(), 0.0],
            crossing: [0.0, seam],
            bend: 450.0,
        });
        assert_eq!(row["channels"][0]["wells_at_a_crossing"], 2, "{row:#}");
        let [off, error] = [
            number(&row, "ln_rate") - exact,
            number(&row, "ln_rate_error"),
        ];
        assert!((off - expected).abs() < 0.01, "{off} {row:#}");
        // The first order is in the error of both. The classical rate moves with the rate, so the
        // ratio is that of harmonic vibrations.
        assert!(error > 0.69 + harmonic, "{error}");
        assert_eq!(row["status"], "approximate", "{row:#}");
        let ratio = number(&row, "rate_per_s") / number(&row, "classical_rate_per_s");
        assert!((ratio - tunnelling).abs() < 0.01, "{ratio}");
    }
}

/// Harmonic stretches and a soft bend, which is the same in both states. In straight steps the
/// bend also has the pull on the bonds. This is far more than its own curvature and another amount
/// in each state, and the instanton of those surfaces is 1.65 times their integral over the time.
///
/// The exact `ln k` is that of the levels of the oscillator and of the Airy functions, with the
/// mean of `(r1 r2)^2` over the levels for the rotation and the bend.
#[test]
fn a_soft_bend_is_compared_without_the_pull_on_its_bonds() {
    let exact = 12.603_1;
    let thermal = HARTREE_PER_KELVIN * KELVIN;
    let [slow, fast] = [400.0, 640.0].map(|w| w * WAVENUMBER);
    let (height, share) = (8.0 * thermal, 0.2);
    let seam = -(2.0 * height).sqrt() / slow;
    let steep = -slow * slow * seam * (1.0 - share) / share;
    let mut reactant = [0.0; 25];
    reactant[10] = 0.5 * slow * slow;
    reactant[2] = 0.5 * fast * fast;
    let mut product = [0.0; 25];
    product[0] = height - steep * seam;
    product[5] = steep;
    product[2] = 0.5 * fast * fast;

    let row = row(&Molecule {
        name: "soft-bend",
        ends: ["O", "F"],
        reactant,
        product,
        minimum: [0.0; 2],
        crossing: [seam, 0.0],
        bend: 25.0,
    });
    assert_eq!(row["status"], "ok", "{row:#}");
    let ratio = number(&row, "harmonic_ratio_to_exact");
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
    let [off, error] = [
        (number(&row, "ln_rate") - exact).abs(),
        number(&row, "ln_rate_error"),
    ];
    assert!(off < 0.06 && off < error && error < 0.35, "{off} {error}");
}
