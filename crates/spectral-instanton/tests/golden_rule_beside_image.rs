//! A crossing point that is close to its own mirror image, against the classical integral over the
//! surface with both.
//!
//! The molecule has three heavy atoms A-B-A with two equal bonds. The crossing point has two bonds
//! that differ a little, so the swap of the two atoms A makes a second one 0.1 bohr away.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::{json, Value};

const HARTREE_PER_KELVIN: f64 = 3.166_811_563e-6;
const ATOMIC_TIME: f64 = 2.418_884_326_585_7e-17;
const WAVENUMBER: f64 = 219_474.631_363_2;
const BOHR: f64 = 0.529_177_210_903;
/// Coupling in hartree.
const COUPLING: f64 = 1e-4;
const TEMPERATURES: [f64; 3] = [300.0, 600.0, 1000.0];
const MASSES: &str = "[4800.0, 6400.0, 4800.0]";

/// The surface `0.4 (s - length)^2 + p2 d^2 + p4 d^4 + 0.15 (cos - 0.17)^2` with the mean `s` and half
/// the difference `d` of the bonds and the turn between them.
#[derive(Clone, Copy)]
struct Surface {
    length: f64,
    p2: f64,
    p4: f64,
}

const REACTANT: Surface = Surface {
    length: 2.6,
    p2: 0.15,
    p4: 0.0,
};
/// Two wells in `d`.
const PRODUCT: Surface = Surface {
    length: 3.0,
    p2: -0.438,
    p4: 40.0,
};

impl Surface {
    fn text(self) -> String {
        let Self { length, p2, p4 } = self;
        format!("0.0 0.8 {length} {p2} {p4} 0.3 0.17")
    }

    fn energy(self, x: &[f64]) -> f64 {
        let bond = |k: usize| [0, 1, 2].map(|axis| x[3 * k + 3 + axis] - x[3 * k + axis]);
        let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        let [a, b] = [bond(0), bond(1)];
        let [first, second] = [dot(a, a).sqrt(), dot(b, b).sqrt()];
        let (mean, d) = (0.5 * (first + second) - self.length, 0.5 * (first - second));
        let turn = dot(a, b) / (first * second) - 0.17;
        0.4 * mean * mean + self.p2 * d * d + self.p4 * d.powi(4) + 0.15 * turn * turn
    }
}

/// The two bonds in bohr make the structure.
fn structure([first, second]: [f64; 2]) -> Vec<f64> {
    let sine = (1.0 - 0.17_f64 * 0.17).sqrt();
    let mut x = vec![0.0; 9];
    x[3] = first;
    x[6] = first + 0.17 * second;
    x[7] = sine * second;
    x
}

/// Half the difference of the bonds in the lowest crossing.
fn crossing() -> [f64; 2] {
    let along_seam = |d: f64| seam(d) - REACTANT.length;
    let energy = |d: f64| 0.4 * along_seam(d).powi(2) + REACTANT.p2 * d * d;
    let places = (1..200_000).map(|k| 1e-6 * f64::from(k));
    let d = places.min_by(|a, b| energy(*a).total_cmp(&energy(*b)));
    let d = d.unwrap();
    [seam(d) + d, seam(d) - d]
}

/// The mean bond where both states have the same energy.
fn seam(d: f64) -> f64 {
    let slope = 0.8 * (PRODUCT.length - REACTANT.length);
    let middle = 0.5 * (PRODUCT.length + REACTANT.length);
    middle + ((PRODUCT.p2 - REACTANT.p2) * d * d + PRODUCT.p4 * d.powi(4)) / slope
}

/// `k = 2 pi coupling^2 <delta(gap)>` on the surfaces of the engine.
fn classical(temperature: f64) -> f64 {
    let beta = 1.0 / (HARTREE_PER_KELVIN * temperature);
    let density = |s: f64, d: f64| {
        let energy = 0.4 * (s - REACTANT.length).powi(2) + REACTANT.p2 * d * d;
        (s * s - d * d).powi(2) * (-beta * energy).exp()
    };
    let sum = |[from, to]: [f64; 2], value: &dyn Fn(f64) -> f64| -> f64 {
        let step = (to - from) / 1000.0;
        (0..1000)
            .map(|k| step * value(from + (f64::from(k) + 0.5) * step))
            .sum()
    };
    let wells = sum([-1.0, 1.0], &|d| sum([1.6, 3.6], &|s| density(s, d)));
    let crossing = sum([-0.3, 0.3], &|d| density(seam(d), d));
    let slope = 0.8 * (PRODUCT.length - REACTANT.length);
    let unit = 2.0 * std::f64::consts::PI * COUPLING * COUPLING / ATOMIC_TIME;
    unit * crossing / slope / wells
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = Path::new(env!("CARGO_TARGET_TMPDIR")).join("beside-image.so");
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

fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("beside-image-{name}"));
    std::fs::create_dir_all(&folder).expect("create the directory");
    folder
}

/// Energy, slope and Hessian of a state in a file, `up` above the surface.
fn write_point(path: &Path, x: &[f64], surface: Surface, up: f64) {
    const STEP: f64 = 1e-3;
    let energy = |steps: &[(usize, f64)]| {
        let mut moved = x.to_vec();
        for (k, step) in steps {
            moved[*k] += step * STEP;
        }
        surface.energy(&moved)
    };
    let gradient: Vec<f64> = (0..9)
        .map(|k| (energy(&[(k, 1.0)]) - energy(&[(k, -1.0)])) / (2.0 * STEP))
        .collect();
    let second = |k: usize| {
        let (i, j) = (k / 9, k % 9);
        let corner = |a: f64, b: f64| energy(&[(i, a), (j, b)]);
        (corner(1.0, 1.0) - corner(1.0, -1.0) - corner(-1.0, 1.0) + corner(-1.0, -1.0))
            / (4.0 * STEP * STEP)
    };
    let hessian: Vec<f64> = (0..81).map(second).collect();
    let point = json!({
        "elements": ["O", "S", "O"],
        "coordinates_bohr": x,
        "energy_hartree": energy(&[]) + up,
        "gradient_hartree_bohr": gradient,
        "hessian_hartree_bohr2": hessian,
    });
    std::fs::write(path, point.to_string()).expect("write a point");
}

fn with_engines(name: &str, keys: &str) -> PathBuf {
    let folder = folder(name);
    for (file, bonds) in [("minimum", [2.6; 2]), ("crossing", crossing())] {
        let x = structure(bonds);
        let atoms = ["O", "S", "O"].iter().zip(x.chunks_exact(3));
        let atoms: String = atoms
            .map(|(name, at)| {
                let [x, y, z] = [0, 1, 2].map(|axis| at[axis] * BOHR);
                format!("{name} {x:.10} {y:.10} {z:.10}\n")
            })
            .collect();
        std::fs::write(folder.join(format!("{file}.xyz")), format!("3\n\n{atoms}")).unwrap();
    }
    std::fs::write(folder.join("reactant.txt"), REACTANT.text()).unwrap();
    std::fs::write(folder.join("product.txt"), PRODUCT.text()).unwrap();
    let engine = engine();
    let text = format!(
        r#"
            schema_version = 1
            temperatures = {TEMPERATURES:?}
            {keys}
            [system]
            name = "{name}"
            [model]
            kind = "molecule"
            masses_amu = {MASSES}
            coupling_cm1 = {coupling}
            [model.surfaces]
            kind = "rgpot"
            minimum = "minimum.xyz"
            crossing = "crossing.xyz"
            reactant = {{ engine = {engine:?}, config = "reactant.txt" }}
            product = {{ engine = {engine:?}, config = "product.txt" }}
        "#,
        coupling = COUPLING * WAVENUMBER,
    );
    let path = folder.join("config.toml");
    std::fs::write(&path, text).unwrap();
    path
}

/// `model` has the keys for the couplings and the bridge.
fn with_files(name: &str, bonds: [f64; 2], model: &str) -> PathBuf {
    let folder = folder(name);
    let (minimum, crossing) = (structure([2.6; 2]), structure(bonds));
    for (file, x, surface, up) in [
        ("minimum", &minimum, REACTANT, 0.0),
        ("reactant", &crossing, REACTANT, 0.0),
        ("product", &crossing, PRODUCT, 0.0),
        ("bridge", &crossing, REACTANT, 0.05),
    ] {
        write_point(&folder.join(format!("{file}.json")), x, surface, up);
    }
    let text = format!(
        r#"
            schema_version = 1
            temperatures = {TEMPERATURES:?}
            [system]
            name = "{name}"
            [model]
            masses_amu = {MASSES}
            {model}
            [model.surfaces]
            kind = "quadratic"
            minimum = "minimum.json"
            reactant = "reactant.json"
            product = "product.json"
        "#
    );
    let path = folder.join("config.toml");
    std::fs::write(&path, text).unwrap();
    path
}

fn rows(command: &str, config: &Path) -> Vec<Value> {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(command)
        .arg(config)
        .output()
        .expect("run spectral-instanton");
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    report["results"].as_array().expect("the rows").clone()
}

fn number(row: &Value, key: &str) -> f64 {
    let value = row[key].as_f64();
    value.unwrap_or_else(|| panic!("{key}: {row:#}"))
}

fn of_molecule() -> String {
    let coupling = COUPLING * WAVENUMBER;
    format!("kind = \"molecule\"\ncoupling_cm1 = {coupling}")
}

/// What the two crossing points count in the rate.
fn count(row: &Value) -> f64 {
    let channel = &row["channels"][0];
    assert_eq!(channel["equivalent_crossings"], 2, "{row:#}");
    number(channel, "crossings_in_rate")
}

/// The swap takes one crossing point to the other, and the atoms move by a tenth of a bohr.
#[test]
fn an_error_holds_the_rate_of_two_crossings_that_run_together() {
    let engines = rows("golden-rule", &with_engines("engines", ""));
    let files = rows(
        "golden-rule",
        &with_files("files", crossing(), &of_molecule()),
    );
    for (own, temperature) in [&engines, &files]
        .iter()
        .flat_map(|rows| rows.iter().zip(TEMPERATURES))
    {
        let counted = count(own);
        assert!(counted > 1.02 && counted < 1.9, "{own:#}");
        let away = number(own, "ln_rate") - classical(temperature).ln();
        assert!(away.abs() < number(own, "ln_rate_error"), "{away} {own:#}");
        let warning = own["warning"].as_str().unwrap_or_default();
        assert!(warning.contains("the vibrations reach both"), "{warning}");
    }
    for (one, other) in engines.iter().zip(&files) {
        assert!(
            (count(one) - count(other)).abs() < 0.01,
            "{one:#} {other:#}"
        );
    }
}

#[test]
fn a_symmetric_crossing_has_no_count_of_its_own() {
    let bonds = [seam(0.0); 2];
    // A structure that is not optimized to the end, 0.002 bohr from its image.
    let loose = [bonds[0] + 0.001, bonds[1] - 0.001];
    for (name, bonds) in [("symmetric", bonds), ("loose", loose)] {
        for row in rows("golden-rule", &with_files(name, bonds, &of_molecule())) {
            let channel = &row["channels"][0];
            assert_eq!(channel["equivalent_crossings"], 1, "{name}");
            assert!(channel["crossings_in_rate"].is_null(), "{name}");
        }
    }
}

/// The golden rule is the weak limit of a rate at any coupling.
#[test]
fn a_rate_at_any_coupling_has_the_count_too() {
    let config = with_engines("any-coupling", "coupling_factors = [0.01]");
    let golden = rows("golden-rule", &with_engines("weak-limit", ""));
    for (row, weak) in rows("any-coupling", &config).iter().zip(&golden) {
        let beta = 1.0 / (HARTREE_PER_KELVIN * number(weak, "temperature_k"));
        let known = (number(weak, "rate_per_s") * ATOMIC_TIME * beta).log10() - 4.0;
        assert!(
            (number(row, "log10_golden_rule") - known).abs() < 1e-6,
            "{row:#}"
        );
        assert!(
            (number(row, "log10_reduced_rate") - known).abs() < 0.01,
            "{row:#}"
        );
        assert_eq!(row["status"], weak["status"], "{row:#}");
        let error = number(weak, "ln_rate_error") / std::f64::consts::LN_10;
        assert!(number(row, "log10_error") > 0.99 * error, "{row:#}");
        assert_eq!(row["warning"], weak["warning"]);
    }
}

/// A bridge far above the crossing acts as a direct coupling.
#[test]
fn a_rate_through_a_bridge_has_the_count_too() {
    let first = (COUPLING * 0.05_f64).sqrt() * WAVENUMBER;
    let bridge = format!(
        "kind = \"bridge\"\nreactant_bridge_coupling_cm1 = {first}\n\
         bridge_product_coupling_cm1 = {first}\nbridge = {{ file = \"bridge.json\" }}"
    );
    // At 1500 K the count is open by more than a factor of 1.35, and few molecules sit on the bridge yet.
    let [direct, through] =
        [("direct", &of_molecule()), ("bridge", &bridge)].map(|(name, model)| {
            let config = with_files(name, crossing(), model);
            let text = std::fs::read_to_string(&config).unwrap();
            std::fs::write(&config, text.replace("1000.0]", "1000.0, 1500.0]")).unwrap();
            rows("golden-rule", &config)
        });
    for (row, direct) in through.iter().zip(&direct) {
        let away = number(row, "through_bridge_per_s").ln() - number(direct, "ln_rate");
        assert!(away.abs() < 0.1, "{away} {row:#}");
        let numerical = number(&row["error_parts"], "numerical");
        let error = number(direct, "ln_rate_error");
        assert!((numerical - error).abs() < 1e-9, "{row:#}");
    }
    let [row, direct] = [&through, &direct].map(|rows| rows.last().unwrap());
    assert_eq!(direct["status"], "approximate", "{direct:#}");
    assert_eq!(row["status"], "approximate", "{row:#}");
    let warning = row["warning"].as_str().unwrap_or_default();
    assert!(warning.contains("the vibrations reach both"), "{warning}");
}
