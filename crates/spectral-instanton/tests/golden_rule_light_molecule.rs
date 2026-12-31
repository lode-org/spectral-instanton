//! `golden-rule` for molecules of three light atoms on engines, whose rate is that of the levels of
//! their bonds and bends.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// The numbers of the engine for both states. The first bond breaks, and the masses are those of
/// D-N-H. The files name three elements, because the engine tells the outer atoms apart.
const REACTANT: &str = "0.0 0.12199766755625768 1.0514658341468124 2.009261742340172 \
    0.021379974199973548 1.4182960841172174 2.382868016306091 0.012277375952946062 \
    0.4914411828036841 1.97562418011982 0.15784276535599695 0.10746162276570678 \
    -0.0387256637317131";
const PRODUCT: &str = "1.0 0.12199766755625768 1.0514658341468124 2.009261742340172 \
    0.021379974199973548 1.4182960841172174 2.382868016306091 0.012277375952946062 \
    0.8093721272261013 2.0566172849878237 0.10397748766623602 0.030191903763554236 \
    0.030833221098601264";
/// Places of the first and the last atom across and along the last bond, in Angstrom. The middle one
/// is at zero.
const MINIMUM: [[f64; 2]; 2] = [[0.0, -1.063255524785674], [0.0, 1.045455293428332]];
const CROSSING: [[f64; 2]; 2] = [[0.0, -1.252857706284374], [0.0, 1.077427227048777]];
/// `ln k` at 200 K from the levels of both states, by a separate program that takes the energies
/// from the formula of the engine, with more places and higher levels than `golden-rule` has.
const EXACT: f64 = 12.790;

/// A bend of 101 degrees and a light atom at each end, and `ln k` at 200 K as above.
const SMALL: [&str; 2] = [
    "0 0.17289553669002286 1.0998531806757212 1.964087988019132 0.024749122599926808 \
     1.5080599339034746 2.399273902042615 0.07288791106719897 0.8278767709677421 \
     2.078510714992434 -0.1354537775295531 0.0838510952336722 0",
    "1 0.17289553669002286 1.0998531806757212 1.964087988019132 0.024749122599926808 \
     1.5080599339034746 2.399273902042615 0.07288791106719897 0.4885034317337501 \
     2.093397224483804 -0.25905683602309365 0.12972652615679928 0",
];
const SMALL_MINIMUM: [[f64; 2]; 2] = [
    [1.0199532294754754, -0.19986266938061772],
    [0.0, 1.0999005029916964],
];
const SMALL_CROSSING: [[f64; 2]; 2] = [
    [1.1487508343700896, -0.07874401565252818],
    [0.0, 1.1031627730284606],
];
const SMALL_EXACT: f64 = 17.444;

/// The bond that breaks of the straight molecule beside a bend of 139 degrees, which both states
/// have.
const BENT: [&str; 2] = [
    "0 0.12 1.05 2.0 0.06 1.42 2.38 0.0123 0.49 2.0 -0.1 0.2 0",
    "1 0.12 1.05 2.0 0.06 1.42 2.38 0.0123 0.49 2.0 -0.1 0.2 0",
];
const BENT_MINIMUM: [[f64; 2]; 2] = [
    [0.7000356497660578, -0.7937658163544999],
    [0.0, 1.058354421806],
];
const BENT_CROSSING: [[f64; 2]; 2] = [
    [0.8313301722609886, -0.9426398113658838],
    [0.0, 1.058354421806],
];

/// A product that holds the molecule, with a Morse curve of the first bond for both states, and one
/// that comes apart above the minimum of the reactant.
const BOUND: [&str; 2] = [
    "0 0.12 1.05 2.0 0.06 1.42 2.45 0.0123 0.49 2.0 0.12 0.05 0",
    "0 0.0118579138972267 1.05 3.2 0.06 1.42 2.45 0.0123 0.49 2.0 0.12 0.05 0",
];
const UPHILL: [&str; 2] = [
    BOUND[0],
    "1 0.12 1.05 2.0 0.01 1.42 2.45 0.0170155371200130 0.49 2.0 0.12 0.05 0",
];
const BOUND_MINIMUM: [[f64; 2]; 2] = [[0.0, -1.058354421806], [0.0, 1.058354421806]];
const BOUND_CROSSING: [[f64; 2]; 2] = [[0.0, -1.296484166712], [0.0, 1.058354421806]];

fn number(row: &Value, key: &str) -> f64 {
    row[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key}: {row:#}"))
}

fn row(name: &str, masses: [f64; 3], states: [&str; 2], places: [[[f64; 2]; 2]; 2]) -> Value {
    let folder: PathBuf = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&folder).unwrap();
    let library = folder.join("light.so");
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_light_molecule.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&library)
        .arg(&source)
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    let write = |file: &str, text: &str| std::fs::write(folder.join(file), text).unwrap();
    for (file, [[x, z], [across, along]]) in ["minimum.xyz", "crossing.xyz"].iter().zip(places) {
        let atoms = format!("3\n\nH {x} 0 {z}\nC 0 0 0\nO {across} 0 {along}\n");
        write(file, &atoms);
    }
    write("reactant.txt", states[0]);
    write("product.txt", states[1]);
    let engine = library.display();
    let config = format!(
        "schema_version = 1\ntemperatures = [200.0]\n[system]\nname = \"light\"\n[model]\n\
         kind = \"molecule\"\nmasses_amu = {masses:?}\ncoupling_cm1 = 1.0\n\
         [model.surfaces]\nkind = \"rgpot\"\nminimum = \"minimum.xyz\"\n\
         crossing = \"crossing.xyz\"\n\
         reactant = {{ engine = \"{engine}\", config = \"reactant.txt\" }}\n\
         product = {{ engine = \"{engine}\", config = \"product.txt\" }}\n"
    );
    write("in.toml", &config);
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .args([
            "golden-rule",
            "in.toml",
            "--format",
            "json",
            "--output",
            "-",
        ])
        .current_dir(&folder)
        .output()
        .unwrap();
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"));
    report["results"][0].clone()
}

/// The instanton of this molecule is 1.7 times the exact rate.
#[test]
fn a_straight_molecule_of_light_atoms_has_the_rate_of_its_levels() {
    let row = row(
        "light-molecule",
        [2.014, 14.003, 1.008],
        [REACTANT, PRODUCT],
        [MINIMUM, CROSSING],
    );
    assert_eq!(row["status"], "ok", "{row:#}");
    let [log, error] = ["ln_rate", "ln_rate_error"].map(|key| number(&row, key));
    assert!((log - EXACT).abs() < error && error < 0.15, "{row:#}");
    let levels = &row["straight_levels"];
    assert!(number(levels, "ln_instanton_rate") > EXACT + 0.4, "{row:#}");
}

/// The row keeps the instanton with its warning.
#[test]
fn a_straight_molecule_that_the_product_does_not_set_free_has_no_rate_of_its_levels() {
    let cases = [
        ("held", BOUND, "comes back", "holds the molecule"),
        (
            "uphill",
            UPHILL,
            "falls apart at an energy of",
            "comes apart above",
        ),
    ];
    for (name, states, of_instanton, of_levels) in cases {
        let row = row(
            &format!("light-molecule-{name}"),
            [1.008, 12.0, 15.995],
            states,
            [BOUND_MINIMUM, BOUND_CROSSING],
        );
        assert_eq!(row["status"], "approximate", "{row:#}");
        let warning = row["warning"].as_str().unwrap_or_default();
        assert!(warning.contains(of_instanton), "{row:#}");
        let refusal = row["straight_levels"]["refusal"]["reason"].as_str();
        assert!(refusal.unwrap_or_default().contains(of_levels), "{row:#}");
    }
}

/// The instanton of this molecule is 1.9 times the exact rate.
#[test]
fn a_bent_molecule_of_light_atoms_has_the_rate_of_its_levels() {
    let row = row(
        "bent-small-molecule",
        [2.014, 12.0, 1.008],
        SMALL,
        [SMALL_MINIMUM, SMALL_CROSSING],
    );
    assert_eq!(row["status"], "ok", "{row:#}");
    let [log, error] = ["ln_rate", "ln_rate_error"].map(|key| number(&row, key));
    assert!((log - SMALL_EXACT).abs() < 0.01 && error < 0.15, "{row:#}");
    let levels = &row["bent_levels"];
    assert!(
        number(levels, "ln_instanton_rate") > SMALL_EXACT + 0.5,
        "{row:#}"
    );
    assert!(row["straight_levels"].is_null(), "{row:#}");
}

/// The first molecule has too many levels, and in the second one the light atom stays.
#[test]
fn a_bent_molecule_without_levels_is_approximate_with_a_light_atom_only() {
    let row = |name, masses| row(name, masses, BENT, [BENT_MINIMUM, BENT_CROSSING]);
    let is_marked = |row: &Value| {
        let warning = row["warning"].as_str().unwrap_or_default();
        warning.contains("the molecule is bent and has three atoms")
    };
    let light = row("bent-light-molecule", [2.014, 15.995, 15.995]);
    let refusal = light["bent_levels"]["refusal"]["reason"].as_str();
    assert!(
        refusal.unwrap_or_default().contains("functions"),
        "{light:#}"
    );
    let stays = row("bent-light-molecule-stays", [15.995, 12.0, 2.014]);
    assert!(stays["bent_levels"].is_null(), "{stays:#}");
    for row in [&light, &stays] {
        assert_eq!(row["status"], "approximate", "{row:#}");
        assert!(is_marked(row), "{row:#}");
    }
    assert!(
        number(&light, "ln_rate_error") < std::f64::consts::LN_2,
        "{light:#}"
    );
    let heavy = row("bent-heavy-molecule", [12.0, 12.0, 15.995]);
    assert_eq!(heavy["status"], "ok", "{heavy:#}");
    assert!(!is_marked(&heavy), "{heavy:#}");
}
