//! `golden-rule` with rgpot engines takes the minimum of the reactant from the surface, and the
//! noise of their forces into the error.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use serde_json::Value;

/// Bond of the reactant at its minimum and at the crossing, in angstrom.
const MINIMUM: f64 = 1.83 * 0.529_177_210_903;
const CROSSING: f64 = 2.2 * 0.529_177_210_903;
/// Masses of the two hydrogen isotopes in amu.
const LIGHT: f64 = 1.007_825_03;
const HEAVY: f64 = 2.014_101_78;

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-curves");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("two_curves.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_curves.c");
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

/// The command for a file whose bond is longer than that of the minimum by `off` angstrom.
/// `wrong` is the call of the reactant from another state.
fn command(name: &str, off: f64, wrong: i64, rows: &str) -> Output {
    command_engines(name, off, [format!("{wrong}"), String::new()], rows)
}

/// The command with the two engines set by the numbers of their configuration.
fn command_engines(name: &str, off: f64, engines: [String; 2], rows: &str) -> Output {
    command_masses(name, off, engines, LIGHT, rows)
}

fn command_masses(
    name: &str,
    off: f64,
    [reactant, product]: [String; 2],
    hydrogen: f64,
    rows: &str,
) -> Output {
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let write = |file: &str, text: String| std::fs::write(place.join(file), text).expect("write");
    for (file, bond) in [("minimum.xyz", MINIMUM + off), ("crossing.xyz", CROSSING)] {
        let [x, y, z] = [0.48, 0.6, 0.64].map(|part| part * bond);
        write(file, format!("2\n\nO 0 0 0\nH {x} {y} {z}\n"));
    }
    write("reactant.txt", format!("reactant {reactant}"));
    write("product.txt", format!("product {product}"));
    let engine = engine().display();
    write(
        "config.toml",
        format!(
            r#"
                schema_version = 1
                {rows}
                [system]
                name = "two curves"
                [model]
                kind = "molecule"
                masses_amu = [15.99491462, {hydrogen}]
                coupling_cm1 = 10.0
                [model.surfaces]
                kind = "rgpot"
                minimum = "minimum.xyz"
                crossing = "crossing.xyz"
                reactant = {{ engine = "{engine}", config = "reactant.txt" }}
                product = {{ engine = "{engine}", config = "product.txt" }}
            "#
        ),
    );
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("golden-rule")
        .arg(place.join("config.toml"))
        .output()
        .expect("run spectral-instanton")
}

/// The report of [`command`], or what it says instead.
fn run(name: &str, off: f64, wrong: i64, rows: &str) -> Result<Value, String> {
    report(command(name, off, wrong, rows))
}

/// The report with the two engines set by the numbers of their configuration.
fn run_engines(name: &str, off: f64, engines: [String; 2], rows: &str) -> Result<Value, String> {
    report(command_engines(name, off, engines, rows))
}

fn report(output: Output) -> Result<Value, String> {
    serde_json::from_slice(&output.stdout)
        .map_err(|_| String::from_utf8_lossy(&output.stderr).into_owned())
}

fn number(value: &Value, field: &str) -> f64 {
    let found = &value[field];
    found
        .as_f64()
        .unwrap_or_else(|| panic!("{field}: {value:#}"))
}

#[test]
fn a_rate_does_not_depend_on_the_distance_of_the_file_from_the_minimum() {
    for (kind, rows, log, error) in [
        (
            "thermal",
            "temperatures = [200.0]",
            "ln_rate",
            "ln_rate_error",
        ),
        (
            "energy",
            "energies_kcal_mol = [5.0]",
            "ln_cumulative_probability",
            "ln_error",
        ),
        (
            "momentum",
            "energies_kcal_mol = [5.0]\nangular_momenta = [5]",
            "ln_cumulative_probability",
            "ln_error",
        ),
    ] {
        let row = |name: &str, off: f64| {
            let report = run(&format!("{kind}-{name}"), off, -1, rows).expect("a report");
            let row = report["results"][0].clone();
            (
                number(&row, log),
                number(&row, "rate_per_s").ln(),
                number(&row, error),
                report,
            )
        };
        let exact = row("exact", 0.0);
        for (name, off) in [("near", 0.001), ("short", -0.003), ("far", 0.1)] {
            let found = row(name, off);
            for (a, b) in [(found.0, exact.0), (found.1, exact.1)] {
                assert!((a - b).abs() < exact.2.min(1e-6), "{kind} {name}: {a} {b}");
            }
            // The centre of mass stays, so the light atom takes most of the way.
            let moved = number(&found.3["molecule"]["minimum"], "moved_angstrom");
            assert!(
                (moved / off.abs() - 0.94).abs() < 0.01,
                "{kind} {name}: {moved}"
            );
        }
    }
}

#[test]
fn the_report_has_every_call_that_the_engines_count() {
    for (name, off) in [("at", 0.0), ("off", 0.02)] {
        let rows = "temperatures = [200.0, 600.0]";
        let output = command(&format!("calls-{name}"), off, -1, rows);
        let counted: u64 = String::from_utf8_lossy(&output.stderr)
            .lines()
            .filter_map(|line| line.strip_prefix("engine calls: ")?.parse::<u64>().ok())
            .sum();
        let report: Value = serde_json::from_slice(&output.stdout).expect("a report");
        let rows = report["results"].as_array().expect("rows");
        let named: u64 = std::iter::once(&report["molecule"])
            .chain(rows)
            .map(|part| part["engine_calls"].as_u64().expect("a count"))
            .sum();
        assert!(counted > 0);
        assert_eq!(named, counted, "{name}: {report:#}");
    }
}

/// One wrong call at every position of the search for the minimum.
#[test]
fn a_call_of_another_state_does_not_move_the_minimum() {
    let rows = "temperatures = [600.0]";
    let clean = run("clean", 0.02, -1, rows).expect("a report");
    let calls = number(&clean["molecule"]["minimum"], "forces") as i64 + 5;
    assert!(calls > 10, "{clean:#}");
    let expected = number(&clean["results"][0], "ln_rate");
    for wrong in 0..calls {
        let report = run(&format!("wrong-{wrong}"), 0.02, wrong, rows).expect("a report");
        let found = number(&report["results"][0], "ln_rate");
        assert!(
            (found - expected).abs() < 1e-5,
            "{wrong}: {found} {expected}"
        );
    }
}

#[test]
fn a_file_without_a_minimum_near_it_is_refused_with_the_reason() {
    let reason = run("no-minimum", 0.4, -1, "temperatures = [600.0]").expect_err("no rate");
    for part in [
        "model.surfaces.minimum is no minimum",
        "angstrom away from it",
    ] {
        assert!(reason.contains(part), "{reason}");
    }
}

/// The lowest level has nearly the whole rate of a single bond at these temperatures.
///
/// It must not be asked for more than about 0.75 of the thermal rate. The rows have the energy of
/// the vibration only, and the level has one weight from the coldest paths. The thermal rate also
/// has the rotation of the path, whose bond is longer than the one of the minimum, and it rises with
/// the temperature for that reason. This rise is missing in the sum, although no level is lost.
#[test]
fn the_lowest_level_of_a_single_bond_has_most_of_the_thermal_rate() {
    const LARGEST_DEMAND: f64 = 0.75;
    for (name, hydrogen) in [("light", LIGHT), ("heavy", HEAVY)] {
        let run = |kind: &str, rows: &str| {
            let engines = [String::new(), String::new()];
            let name = format!("level-{name}-{kind}");
            report(command_masses(&name, 0.0, engines, hydrogen, rows)).expect("a report")
        };
        let thermal = run("thermal", "temperatures = [100.0, 200.0]");
        let row = run("energy", "energies_kcal_mol = [5.0]")["results"][0].clone();
        let levels = row["lowest_levels"].as_array().expect("levels");
        assert!(
            number(&levels[0], "energy_kcal_mol").abs() < 0.01,
            "{row:#}"
        );
        for hot in thermal["results"].as_array().expect("rows") {
            let kelvin = number(hot, "temperature_k");
            let per_kcal_mol = 1.0 / (3.166_811_563e-6 * 627.509_474_063_1 * kelvin);
            let of_level = |level: &Value| {
                number(level, "weight_kcal_mol") / 627.509_474_063_1
                    * (-per_kcal_mol * number(level, "energy_kcal_mol")).exp()
            };
            // The vibration has one state at these temperatures.
            let rate = levels.iter().map(of_level).sum::<f64>()
                / (2.0 * std::f64::consts::PI * 2.418_884_326_585_7e-17);
            let part = rate / number(hot, "rate_per_s");
            assert!(
                (LARGEST_DEMAND..1.02).contains(&part),
                "{name} at {kelvin} K: {part}"
            );
        }
    }
}

/// The error holds what the noise of the forces does, and without noise it is as narrow as
/// that of the path. The second energy is next to a zero of the rate, where the noise of the
/// zero-point energy changes the rate most.
#[test]
fn the_error_holds_the_noise_of_the_forces() {
    for (kind, rows, log, error, noise, seeds) in [
        (
            "thermal",
            "temperatures = [200.0]",
            "ln_rate",
            "ln_rate_error",
            1e-5,
            12,
        ),
        (
            "energy",
            "energies_kcal_mol = [10.0, 19.5]",
            "ln_cumulative_probability",
            "ln_error",
            1e-4,
            12,
        ),
        // So much noise takes the wide range of temperatures, which the overlap does not need.
        (
            "energy",
            "energies_kcal_mol = [5.0]",
            "ln_cumulative_probability",
            "ln_error",
            1e-5,
            12,
        ),
    ] {
        let run = |level: f64, seed: u64| -> Vec<[f64; 3]> {
            let name = format!("noise-{kind}-{level:e}-{seed}");
            let engines = [(); 2].map(|()| format!("-1 {level} {seed}"));
            let report = run_engines(&name, 0.0, engines, rows).expect("a report");
            let rows = report["results"].as_array().expect("rows").iter();
            rows.map(|row| [log, error, "noise_bar"].map(|field| number(row, field)))
                .collect()
        };
        let still = run(0.0, 0);
        let noisy: Vec<Vec<[f64; 3]>> = (1..=seeds).map(|seed| run(noise, seed)).collect();
        for (k, [exact, narrow, rounding]) in still.into_iter().enumerate() {
            assert!(
                rounding < 1e-2 * narrow,
                "{kind} {k}: {rounding:e} {narrow:e}"
            );
            let found: Vec<[f64; 3]> = noisy.iter().map(|rows| rows[k]).collect();
            for [log, error, bar] in &found {
                // About one draw in fifty is outside: eight samples of the noise leave the bar
                // itself uncertain by a quarter.
                assert!(
                    (log - exact).abs() <= 2.0 * bar,
                    "{kind} {k}: {log} {bar:e}"
                );
                assert!(bar < error, "{kind} {k}: {bar:e} {error:e}");
            }
            let mean = |values: &dyn Fn(&[f64; 3]) -> f64| {
                (found.iter().map(|row| values(row).powi(2)).sum::<f64>() / seeds as f64).sqrt()
            };
            // The bar is three times the standard deviation.
            let ratio = mean(&|row| row[2]) / mean(&|row| row[0] - exact);
            assert!((1.5..8.0).contains(&ratio), "{kind} {k}: {ratio}");
        }
    }
}
