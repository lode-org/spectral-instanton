//! `golden-rule` for bent molecules whose path can have an unstable fluctuation. Such a path is
//! refused, and the search has to go on to other paths without coming back to it. Most of these
//! molecules are on engines, and the last one is from files.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

/// One heavy atom with two bonds of the same kind.
#[derive(Clone, Copy)]
struct Bent {
    name: &'static str,
    /// In daltons, and the symbols of the heavy atom and the two light ones.
    masses: [f64; 3],
    symbols: [&'static str; 2],
    /// Both light atoms at `(+-x, 0, z)` from the heavy one, in angstrom.
    minimum: [f64; 2],
    crossing: [f64; 2],
    reactant: Terms,
    product: Terms,
    /// Of the difference of the two bonds in the product, to the second and fourth power.
    bend: [f64; 2],
}

/// A state in hartree and bohr. The bonds are springs without a depth.
#[derive(Clone, Copy)]
struct Terms {
    energy: f64,
    depth: Option<f64>,
    bond: f64,
    between: [f64; 2],
}

const fn terms(energy: f64, depth: f64, bond: f64, between: [f64; 2]) -> Terms {
    Terms {
        energy,
        depth: Some(depth),
        bond,
        between,
    }
}

const H: f64 = 1.007_825_03;
const D: f64 = 2.014_101_78;
const NITROGEN: Terms = terms(0.0, 0.158_790_170_132_325_16, 1.94, [0.0, 0.0]);
const OXYGEN: Terms = terms(0.0, 0.189_035_916_824_196_63, 1.82, [0.0, 0.0]);
const SULFUR: Terms = terms(0.0, 0.105_860_113_421_550_12, 2.53, [0.0, 0.0]);

const M05: Bent = Bent {
    name: "M05",
    masses: [14.003_074, D, D],
    symbols: ["N", "D"],
    minimum: [0.812_842_654_808, 0.627_058_337_338],
    crossing: [0.736_629_317_751, 0.681_608_789_624],
    reactant: Terms {
        between: [0.0929, 3.0721],
        ..NITROGEN
    },
    product: terms(-0.0103, 0.153_043_478_260_869_6, 1.975, [0.0998, 3.2797]),
    bend: [-0.1414, 0.094],
};
const M06: Bent = Bent {
    name: "M06",
    masses: [14.003_074, H, H],
    symbols: ["N", "H"],
    minimum: [0.780_589_303_802, 0.666_780_082_702],
    crossing: [0.802_706_343_111, 0.668_634_227_655],
    reactant: Terms {
        between: [0.0983, 2.9502],
        ..NITROGEN
    },
    product: terms(0.0002, 0.124_612_476_370_510_41, 2.0074, [0.1035, 3.1017]),
    bend: [-0.1333, 0.1337],
};
const M09: Bent = Bent {
    name: "M09",
    masses: [31.972_071_17, H, H],
    symbols: ["S", "H"],
    minimum: [1.023_084_760_697, 0.863_557_832_198],
    crossing: [0.937_440_884_896, 0.941_623_005_111],
    reactant: Terms {
        between: [0.0605, 3.8667],
        ..SULFUR
    },
    product: terms(-0.0104, 0.109_413_988_657_845, 2.5451, [0.0519, 4.2595]),
    bend: [-0.0965, 0.1908],
};
const M10: Bent = Bent {
    name: "M10",
    masses: [15.994_914_62, H, H],
    symbols: ["O", "H"],
    minimum: [0.788_844_468_291, 0.552_531_335_112],
    crossing: [0.763_555_440_698, 0.599_437_191_030],
    reactant: Terms {
        between: [0.1361, 2.9814],
        ..OXYGEN
    },
    product: terms(-0.0033, 0.163_024_574_669_187_18, 1.7906, [0.162, 3.0857]),
    bend: [-0.1226, 0.1822],
};
const M11: Bent = Bent {
    name: "M11",
    masses: [14.003_074, H, H],
    symbols: ["N", "H"],
    minimum: [0.824_299_341_424, 0.611_919_876_806],
    crossing: [0.755_316_876_856, 0.718_614_604_922],
    reactant: Terms {
        between: [0.094, 3.1154],
        ..NITROGEN
    },
    product: terms(-0.0132, 0.141_058_601_134_215_5, 1.8905, [0.0956, 3.4074]),
    bend: [-0.1244, 0.132],
};
const M12: Bent = Bent {
    name: "M12",
    masses: [31.972_071_17, H, H],
    symbols: ["S", "H"],
    minimum: [1.061_635_320_514, 0.815_699_088_733],
    crossing: [1.022_080_899_923, 0.881_642_311_945],
    reactant: Terms {
        between: [0.0946, 4.0124],
        ..SULFUR
    },
    product: terms(-0.0133, 0.086_465_028_355_387_54, 2.4566, [0.0844, 4.4105]),
    bend: [-0.0641, 0.0575],
};
const M13: Bent = Bent {
    name: "M13",
    masses: [15.994_914_62, D, D],
    symbols: ["O", "D"],
    minimum: [0.761_486_006_490, 0.589_665_611_473],
    crossing: [0.724_296_465_675, 0.665_101_828_135],
    reactant: Terms {
        between: [0.1202, 2.878],
        ..OXYGEN
    },
    product: terms(-0.0124, 0.180_378_071_833_648_43, 1.7306, [0.1408, 3.0652]),
    bend: [-0.145, 0.2179],
};
/// Only springs, and a product that takes its rate from the integral over the time.
const SPRINGS: Bent = Bent {
    name: "c",
    masses: [14.003_074, H, H],
    symbols: ["N", "H"],
    minimum: [0.793_765_816_353, 0.617_121_372_125],
    crossing: [0.780_724_038_610, 0.569_409_894_711],
    reactant: Terms {
        energy: 0.0,
        depth: None,
        bond: 1.9,
        between: [0.06, 3.0],
    },
    product: Terms {
        energy: -0.014,
        depth: None,
        bond: 2.05,
        between: [0.06, 3.1],
    },
    bend: [-0.08, 0.08],
};

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = Path::new(env!("CARGO_TARGET_TMPDIR")).join("refused-path-springs.so");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_springs.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O1", "-o"])
            .arg(&library)
            .arg(&source)
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        library
    })
}

/// The row of a molecule at `temperature`, in kelvin.
fn row(molecule: &Bent, temperature: f64) -> Value {
    let [heavy, first, second] = molecule.masses;
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "refused-path-{}-{second}-{temperature}",
        molecule.name
    ));
    std::fs::create_dir_all(&place).expect("create the directory");
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    let [center, light] = molecule.symbols;
    for (file, [x, z]) in [
        ("minimum.xyz", molecule.minimum),
        ("crossing.xyz", molecule.crossing),
    ] {
        write(
            file,
            format!("3\n\n{center} 0 0 0\n{light} {x} 0 {z}\n{light} -{x} 0 {z}\n"),
        );
    }
    let state = |terms: &Terms| {
        let bond = terms.bond;
        let bonds = [1, 2].map(|light| match terms.depth {
            Some(depth) => format!("morse 0 {light} {depth} 1.15 {bond}\n"),
            None => format!("spring 0 {light} 0.3 {bond}\n"),
        });
        let [constant, rest] = terms.between;
        format!(
            "energy {}\n{}spring 1 2 {constant} {rest}\n",
            terms.energy,
            bonds.concat()
        )
    };
    let [second_power, fourth] = molecule.bend;
    write("reactant.txt", state(&molecule.reactant));
    write(
        "product.txt",
        format!(
            "{}bend 0 1 2 {second_power} 0 {fourth}\n",
            state(&molecule.product)
        ),
    );
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                temperatures = [{temperature:?}]
                [system]
                name = "bent molecule"
                [model]
                kind = "molecule"
                masses_amu = [{heavy}, {first}, {second}]
                coupling_cm1 = 10.0
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#,
            engine = engine().display(),
        ),
    );
    row_of(&place.join("config.toml"))
}

fn row_of(config: &Path) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(config)
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{}: {error}: {errors}", config.display()));
    report["results"][0].clone()
}

/// `ln_rate` stays, and the row takes at most `calls` calls of the engines.
fn assert_rate(molecule: &Bent, temperature: f64, ln_rate: f64, calls: u64) {
    assert_rate_within(molecule, temperature, ln_rate, 1e-5, calls);
}

fn assert_rate_within(molecule: &Bent, temperature: f64, ln_rate: f64, within: f64, calls: u64) {
    let row = row(molecule, temperature);
    let name = molecule.name;
    let found = row["ln_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("{name}: {row:#}"));
    assert!((found - ln_rate).abs() < within, "{name}: {found}");
    let engine_calls = row["engine_calls"].as_u64().unwrap();
    assert!(engine_calls <= calls, "{name}: {engine_calls}");
}

/// Every search for M11 at 1000 K ends on one path. With all starts on all meshes the refusal
/// takes 490 000 calls.
#[test]
fn a_path_that_is_refused_twice_ends_the_row_after_few_calls() {
    let row = row(&M11, 1000.0);
    assert_eq!(row["status"], "refused", "{row:#}");
    assert_eq!(row["refusal"]["kind"], "numerical-refusal", "{row:#}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.contains("no rate on 8 elements, and more of them give the same path"),
        "{reason}"
    );
    assert!(
        reason.contains("golden_rule_refusal:orbit_index:even=0:odd=1"),
        "{reason}"
    );
    let calls = row["engine_calls"].as_u64().unwrap();
    assert!(calls <= 15_000, "{calls}");
}

/// A search from the crossing point ends at a path of these that is refused. Next to the path of the
/// harmonic surfaces is the one of the rate.
#[test]
fn another_path_still_gives_the_rate_after_a_refused_one() {
    let light = |mass: f64| Bent {
        masses: [M06.masses[0], H, mass],
        ..M06
    };
    // It took 5 623 calls from the crossing point. The product has a shallow well there, and up to
    // 400 calls show whether it falls apart behind it. About 240 look for other places where the
    // states cross, and find none.
    assert_rate(&light(1.1), 600.0, 26.494_973_11, 1_820);
    // It took 5 793 calls from the crossing point, and has the same shallow well.
    assert_rate(&light(1.01), 900.0, 26.598_748_50, 1_920);
}

/// The calls include 300 to 550 for the exact rate on the line to the hop.
#[test]
fn a_first_path_that_counts_keeps_its_rate_and_its_calls() {
    // Up to 24 of the calls look for a narrow feature next to the minimum.
    // 120 to 330 try an integral over the bend. These rows have none, because along the bend of the
    // crossing two unequal bonds get a lower energy than two equal ones. 170 to 250 look for other
    // places where the states cross, and find none.
    for (molecule, temperature, ln_rate, calls) in [
        (M05, 1300.0, 22.869_332_10, 1_280),
        (M09, 1000.0, 23.207_994_73, 1_240),
        (M10, 1000.0, 24.613_266_61, 1_310),
        (M11, 1520.0, 24.673_846_97, 1_150),
        (M12, 1300.0, 23.417_442_07, 1_410),
        (M13, 1000.0, 23.670_178_02, 1_440),
    ] {
        assert_rate(&molecule, temperature, ln_rate, calls);
    }
    // Rounding on the processor decides which geometries this fit of the surfaces takes, and that
    // moves the rate. A much tighter fit gives 22.866. It takes up to 80 calls, and 216 look for other
    // places.
    assert_rate_within(&SPRINGS, 1000.0, 22.866, 0.03, 310);
}

/// The hydrogen atoms of H-Hg-H in a well with a second one behind a low barrier, from files. The
/// search next to the harmonic path finds nothing on any mesh, and the one from the crossing point
/// always ends on the same path. Up to 16 elements that takes eight times as long.
#[test]
fn files_end_at_a_path_that_a_finer_mesh_refuses_again() {
    let place = Path::new(env!("CARGO_TARGET_TMPDIR")).join("refused-path-light-well");
    std::fs::create_dir_all(&place).expect("create the directory");
    let file = |state: &str| {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("testdata/light_well_{state}.json"))
    };
    let config = place.join("config.toml");
    let text = format!(
        r#"
            schema_version = 1
            temperatures = [1000.0]
            [system]
            name = "light well"
            [model]
            kind = "molecule"
            masses_amu = [1.008, 200.6, 1.008]
            coupling_cm1 = 22.0
            [model.surfaces]
            kind = "quadratic"
            minimum = {:?}
            reactant = {:?}
            product = {:?}
        "#,
        file("minimum"),
        file("reactant"),
        file("product"),
    );
    std::fs::write(&config, text).expect("write");
    let row = row_of(&config);
    assert_eq!(row["status"], "refused", "{row:#}");
    let reason = row["refusal"]["reason"].as_str().unwrap();
    assert!(
        reason.starts_with("no rate on 8 elements, and more of them give the same path: "),
        "{reason}"
    );
    assert!(
        reason.contains("golden_rule_refusal:orbit_index:even=1:odd=0"),
        "{reason}"
    );
}
