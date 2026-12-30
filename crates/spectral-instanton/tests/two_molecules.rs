//! `rate` on surfaces of an engine with two molecules on one side of the barrier, against levels
//! and frequencies from a separate program that relaxes each molecule alone.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-molecules");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("wells.so");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_wells.c");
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

/// The report at `temperature` for atoms on the z axis at `places`, in angstrom.
fn rate(
    name: &str,
    surface: &str,
    places: &[(&str, f64)],
    temperature: f64,
    tables: &str,
) -> Value {
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let mass = |symbol: &str| match symbol {
        "H" => 1.007_825_032_07,
        "C" => 12.0,
        "N" => 14.003_074_004_8,
        "O" => 15.994_914_619_56,
        _ => panic!("no mass of {symbol}"),
    };
    let masses: Vec<f64> = places.iter().map(|(symbol, _)| mass(symbol)).collect();
    let atoms: String = (places.iter())
        .map(|(symbol, z)| format!("{symbol} 0 0 {z}\n"))
        .collect();
    let geometry = format!("{}\n\n{atoms}", places.len());
    std::fs::write(place.join("saddle.xyz"), geometry).expect("geometry");
    let surface: String = (surface.lines())
        .map(|line| format!("{}\n", line.trim()))
        .collect();
    std::fs::write(place.join("surface.txt"), surface).expect("surface");
    let config = place.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                schema_version = 1
                temperatures = [{temperature:?}]
                bend_integral = true
                [system]
                name = "{name}"
                geometry = "saddle.xyz"
                masses_amu = {masses:?}
                molecule = true
                [pes]
                kind = "rgpot"
                engine = "{}"
                config = "surface.txt"
                {tables}
            "#,
            engine().display()
        ),
    )
    .expect("write config");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("rate")
        .arg(&config)
        .output()
        .expect("run spectral-instanton");
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)))
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or_else(|| panic!("{value}"))
}

const BARRIER: &str = "leps 0 1 2 0.17 1.2 1.8 0.1 0.17 1.2 1.8 0.1 0.07 1.0 2.7 0.1
    well 1 2 0.001366901 0.5 4.6
    well 0 1 0.001366901 0.5 4.6
";

/// The bend is unstable in the well, and the two separate molecules lie 437 cm⁻¹ above it.
#[test]
fn a_well_before_the_barrier_leaves_the_level_of_the_separate_reactants() {
    let surface = format!("{BARRIER}well 0 2 0.001822534 0.3 6.0\n");
    let oxygen = 1.114_680_442_162_5;
    let places = [("O", -oxygen), ("H", 0.0), ("O", oxygen)];
    let report = rate("well", &surface, &places, 240.0, "");
    let row = &report["results"][0];
    let level = &row["reactant_level"];
    let off = (number(&level["level_hartree"]) + 0.161_615_44).abs();
    let bar = number(&level["level_bar_hartree"]);
    assert!(off < bar && bar < 1.0e-5, "{off:e} {bar:e}");
    assert_eq!(level["choice"]["taken"], "separate reactants");
    let text = level["choice"]["text"].as_str().expect("text");
    assert!(text.contains("[rate_constant]"), "{text}");
    assert_eq!(row["status"], "ok", "{row}");
}

/// The two molecules lie 5000 cm⁻¹ above the barrier between the two forms of their complex.
#[test]
fn a_complex_with_a_low_barrier_inside_keeps_its_own_level() {
    let surface = format!("{BARRIER}well 0 2 0.041007017 0.03 6.9\n");
    let oxygen = 1.126_189_651_638;
    let places = [("O", -oxygen), ("H", 0.0), ("O", oxygen)];
    let report = rate("dimer", &surface, &places, 260.0, "");
    let row = &report["results"][0];
    let level = &row["reactant_level"];
    assert_eq!(level["choice"]["taken"], "complex");
    assert_eq!(
        level["level_hartree"],
        level["choice"]["complex_level_hartree"]
    );
    let free = number(&level["choice"]["separate_level_hartree"]);
    assert!((free + 0.161_615_44).abs() < 1.0e-6, "{free}");
    assert_eq!(row["status"], "ok", "{row}");
}
