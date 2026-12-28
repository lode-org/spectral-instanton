//! `golden-rule` for bent molecules on engines whose path can have an unstable fluctuation. Such
//! a path is refused, and the search has to go on to other paths without coming back to it.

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
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{}: {error}: {errors}", molecule.name));
    report["results"][0].clone()
}

/// The instanton has this `ln_instanton`, and the row takes at most `calls` calls of the engines.
fn assert_rate(molecule: &Bent, temperature: f64, ln_rate: f64, calls: u64) {
    let row = row(molecule, temperature);
    let name = molecule.name;
    let found = row["ln_rate"]
        .as_f64()
        .unwrap_or_else(|| panic!("{name}: {row:#}"));
    assert!((found - ln_rate).abs() < 1e-5, "{name}: {found}");
    let engine_calls = row["engine_calls"].as_u64().unwrap();
    assert!(engine_calls <= calls, "{name}: {engine_calls}");
}

/// The path of the action alone is refused for M11 at 1000 K, and a refusal of the row took
/// 490 000 calls. The paths at other energies of the product are stable and give the rate. The
/// exact first pass is between 5.2e9 and 5.5e9 per second.
#[test]
fn a_refused_path_does_not_end_the_search_at_other_energies() {
    let row = row(&M11, 1000.0);
    assert_eq!(row["status"], "approximate", "{row:#}");
    let [ln_rate, error] = ["ln_rate", "ln_rate_error"].map(|key| row[key].as_f64().unwrap());
    assert!((ln_rate - 22.515_345_43).abs() < 1e-5, "{ln_rate}");
    for exact in [5.2e9_f64, 5.5e9] {
        assert!((ln_rate - exact.ln()).abs() < error, "{ln_rate} {error}");
    }
    let calls = row["engine_calls"].as_u64().unwrap();
    assert!(calls <= 1_100, "{calls}");
}

#[test]
fn rows_that_need_no_refused_path_take_few_calls() {
    for (molecule, temperature, ln_rate, calls) in [
        (M05, 1300.0, 22.541_021_11, 1_600),
        (M09, 1000.0, 22.652_843_06, 1_700),
        (M10, 1000.0, 23.137_478_85, 1_400),
        (M11, 1520.0, 22.469_965_11, 1_100),
        (M12, 1300.0, 22.992_413_16, 1_400),
        (M13, 1000.0, 22.970_003_40, 1_500),
        (SPRINGS, 1000.0, 22.851_266_39, 63),
    ] {
        assert_rate(&molecule, temperature, ln_rate, calls);
    }
}
