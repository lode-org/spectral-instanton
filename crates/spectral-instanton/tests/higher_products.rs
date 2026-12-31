//! `rate` without a word on the reactants, on barriers whose other side lies higher. The exact
//! rate is the integral over the known transmission of the barrier.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

const MASS: f64 = 1_822.888_486_209;
const BOLTZMANN: f64 = 3.166_811_563e-6;
const WAVENUMBER: f64 = 1.0 / 219_474.631_363_2;
/// Of each of the two vibrations across the way.
const ACROSS: f64 = 900.0 * WAVENUMBER;
const BOHR: f64 = 0.529_177_210_903;

/// `V = A s + B s (1 - s)` with `s = 1 / (1 + exp(-x / L))`.
#[derive(Clone, Copy)]
struct Barrier {
    a: f64,
    b: f64,
    l: f64,
}

impl Barrier {
    fn top(self) -> f64 {
        (self.a + self.b).powi(2) / (4.0 * self.b)
    }

    /// `ln κ` against the classical rate over the top.
    fn exact(self, kelvin: f64) -> f64 {
        let Self { a, b, l } = self;
        let beta = 1.0 / (BOLTZMANN * kelvin);
        let turns = |energy: f64| 2.0 * PI * l * (2.0 * MASS * energy).sqrt();
        let shape = PI * (8.0 * MASS * b * l * l - 1.0).sqrt();
        let ln_cosh = |x: f64| x + (-2.0 * x).exp().ln_1p();
        let ln_sinh = |x: f64| x + (-(-2.0 * x).exp()).ln_1p();
        let ln_open = |energy: f64| {
            let (one, other) = (turns(energy), turns(energy - a));
            let (over, under) = (ln_cosh(one + other), ln_cosh(shape));
            // Twice the product of both is the difference of the two hyperbolic cosines.
            let sum = over.max(under) + (-(over - under).abs()).exp().ln_1p();
            ln_sinh(one) + ln_sinh(other) - sum
        };
        let steps = 200_000;
        let h = (self.top() - a + 40.0 / beta) / f64::from(steps);
        let sum: f64 = (0..steps)
            .map(|k| a + (f64::from(k) + 0.5) * h)
            .map(|energy| (ln_open(energy) - beta * (energy - self.top())).exp())
            .sum();
        (sum * h * beta).ln()
    }

    fn rows(self, name: &str, temperatures: &[f64]) -> Vec<Value> {
        let place = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("higher-{name}"));
        std::fs::create_dir_all(&place).expect("create the directory of the case");
        let library = place.join("step.so");
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_step.c");
        let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args(["-shared", "-fPIC", "-O1", "-o"])
            .args([&library, &source])
            .arg("-lm")
            .status()
            .expect("run the C compiler");
        assert!(built.success());
        let Self { a, b, l } = self;
        let share = (a + b) / (2.0 * b);
        let saddle = l * (share / (1.0 - share)).ln() * BOHR;
        let spring = MASS * ACROSS * ACROSS;
        std::fs::write(place.join("saddle.xyz"), format!("1\n\nH {saddle} 0 0\n")).expect("xyz");
        std::fs::write(
            place.join("surface.txt"),
            format!("{a} {b} {l} {spring:e}\n"),
        )
        .expect("surface");
        let config = place.join("config.toml");
        std::fs::write(
            &config,
            format!(
                r#"
                    schema_version = 1
                    temperatures = {temperatures:?}
                    [system]
                    name = "{name}"
                    geometry = "saddle.xyz"
                    masses_amu = [1.0]
                    [pes]
                    kind = "rgpot"
                    engine = "{}"
                    config = "surface.txt"
                "#,
                library.display()
            ),
        )
        .expect("write config");
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg("rate")
            .arg(&config)
            .output()
            .expect("run spectral-instanton");
        let report: Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
            panic!("{error}: {}", String::from_utf8_lossy(&output.stderr));
        });
        report["results"].as_array().expect("rows").clone()
    }
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or_else(|| panic!("{value}"))
}

#[test]
fn the_products_are_the_level_where_they_lie_higher() {
    // Far below the saddle, just below it, and above most energies at which the orbit tunnels.
    for (name, barrier, temperatures) in [
        ("deep", [0.004, 0.05, 0.35], [80.0, 130.0, 210.0]),
        ("near", [0.0125, 0.022, 0.40], [35.0, 60.0, 90.0]),
        ("above", [0.010, 0.032, 0.35], [60.0, 100.0, 150.0]),
    ] {
        let [a, b, l] = barrier;
        let barrier = Barrier { a, b, l };
        let mut calls = 0;
        for (row, kelvin) in barrier.rows(name, &temperatures).iter().zip(temperatures) {
            let level = &row["reactant_level"];
            let off = (number(&level["level_hartree"]) - a - ACROSS).abs();
            assert!(off < number(&level["level_bar_hartree"]), "{name}: {off:e}");
            assert_eq!(level["from_path"], true);
            let of = &row["recommended"];
            let (value, bar) = (number(&of["ln_kappa"]), number(&of["bar"]));
            let exact = barrier.exact(kelvin);
            assert!(
                (value - exact).abs() < bar && bar < 1.0,
                "{name} at {kelvin} K: {value} +- {bar}, exact {exact}"
            );
            assert_eq!(row["status"], "ok", "{name} at {kelvin} K: {row}");
            calls += u32::from(number(&row["resonance"]["evaluations"]["forces"]) > 0.0);
        }
        assert_eq!(calls, 1, "{name}: the path is followed once");
    }
}
