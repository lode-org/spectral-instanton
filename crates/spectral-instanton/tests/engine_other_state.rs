//! `kind = "rgpot"` with an engine that settles on another electronic state at some calls,
//! or fails at one.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn directory() -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("two-states");
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

fn engine() -> &'static Path {
    static BUILT: OnceLock<PathBuf> = OnceLock::new();
    BUILT.get_or_init(|| {
        let library = directory().join("two_states.so");
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_two_states.c");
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

/// The row of a rate at 250 K. `wrong` says which calls come from the other state.
fn row(name: &str, wrong: &str, route: &str, keys: &str) -> serde_json::Value {
    let report = report(name, [0.0; 3], 250.0, wrong, route, keys);
    report["results"][0].clone()
}

/// The report of a rate at `temperature`, in kelvin, from a file with the atom at
/// `place_of_atom`, in angstrom. The saddle is at the origin.
fn report(
    name: &str,
    place_of_atom: [f64; 3],
    temperature: f64,
    wrong: &str,
    route: &str,
    keys: &str,
) -> serde_json::Value {
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    let [x, y, z] = place_of_atom;
    std::fs::write(place.join("saddle.xyz"), format!("1\n\nH {x} {y} {z}\n")).expect("geometry");
    std::fs::write(place.join("calls.txt"), wrong).expect("calls");
    let config = place.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                schema_version = 1
                temperatures = [{temperature:?}]
                route = "{route}"
                [system]
                name = "two states"
                geometry = "saddle.xyz"
                masses_amu = [1.00782503]
                [pes]
                kind = "rgpot"
                engine = "{}"
                config = "calls.txt"
                {keys}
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

fn number(row: &serde_json::Value, field: &str) -> f64 {
    let value = &row[field];
    value.as_f64().unwrap_or_else(|| panic!("{field}: {row}"))
}

#[test]
fn a_gradient_of_another_state_does_not_reach_the_rate() {
    let two = "hvp = \"two-call\"\nhvp_step_bohr = 1.0e-3";
    // The uniform route ends with energies along its path, and the others with products.
    for (name, engine, route, keys, from_the_end) in [
        ("four", "", "chirped", "", [100, 101]),
        ("two", "", "chirped", two, [100, 101]),
        ("uniform", "", "uniform", "", [150, 200]),
        ("four-batched", "batched", "chirped", "", [100, 101]),
        ("two-batched", "batched", "chirped", two, [100, 101]),
        ("uniform-batched", "batched", "uniform", "", [150, 200]),
    ] {
        let clean = row(&format!("{name}-clean"), engine, route, keys);
        let calls = number(&clean["evaluations"], "forces");
        let rounds = number(&clean["evaluations"], "engine_calls");
        assert!(
            engine.is_empty() || rounds < 0.2 * calls,
            "{rounds} {calls}"
        );
        let last = from_the_end.map(|back| calls as i64 - back);
        // The energy of the saddle, the products there, the first path, and the end.
        for at in [0, 3, 4, 5, 6, 11, 12, 21, 22].into_iter().chain(last) {
            let wrong = format!("{engine} {at} 0");
            let row = row(&format!("{name}-{at}"), &wrong, route, keys);
            let (found, expected) = (number(&row, "ln_kappa"), number(&clean, "ln_kappa"));
            assert!(
                (found - expected).abs() < 1e-5,
                "{name} {at}: {found} {expected}"
            );
        }
    }
}

/// One wrong call at every position of the search for the saddle.
#[test]
fn a_gradient_of_another_state_does_not_move_the_saddle() {
    let at_the_saddle = number(&row("at-the-saddle", "", "chirped", ""), "ln_kappa");
    for (name, away) in [
        ("near", [0.003, 0.001, -0.002]),
        ("off", [0.04, 0.02, -0.02]),
        ("far", [0.13, 0.05, -0.05]),
    ] {
        let distance = away.iter().map(|x| x * x).sum::<f64>().sqrt();
        let clean = report(&format!("{name}-clean"), away, 250.0, "", "chirped", "");
        // The energy at the file and the check of the translation come before the search.
        let calls = number(&clean["saddle"], "forces") as i64 + 5;
        assert!(calls > 10, "{clean}");
        for at in std::iter::once(-1).chain(0..calls) {
            let wrong = format!("{at} 0");
            let report = report(&format!("{name}-{at}"), away, 250.0, &wrong, "chirped", "");
            let found = number(&report["results"][0], "ln_kappa");
            assert!(
                (found - at_the_saddle).abs() < 1e-5,
                "{name} {at}: {found} {at_the_saddle}"
            );
            let moved = number(&report["saddle"], "moved_angstrom");
            assert!((moved - distance).abs() < 1e-6, "{name} {at}: {moved}");
        }
    }
}

#[test]
fn a_state_that_keeps_changing_is_refused_with_the_reason() {
    let row = row("changing", "1000 2", "chirped", "");
    assert_eq!(row["status"], "refused");
    let reason = row["refusal"]["reason"].as_str().expect("reason");
    assert!(reason.contains("another electronic state"), "{reason}");
    assert!(reason.contains("another start of it can help"), "{reason}");
}

/// Steps this short leave mostly rounding in the differences of the forces. The rate mostly has
/// a wide bar then, and is refused where the noise is above what a bar can hold.
#[test]
fn noise_in_the_products_names_the_two_settings_of_an_engine() {
    let steps = ["3.0e-16", "1.5e-17", "1.0e-17", "9.0e-18", "1.0e-19"];
    let refused = steps.iter().find_map(|step| {
        let row = row("noise", "", "chirped", &format!("hvp_step_bohr = {step}"));
        let reasons = ["refusal", "plain_refusal"].map(|field| row[field]["reason"].clone());
        let mut reasons = reasons.iter().filter_map(|reason| reason.as_str());
        reasons
            .find(|reason| reason.contains("product_noise"))
            .map(str::to_string)
    });
    let reason = refused.expect("a refusal for the noise of the products");
    for setting in ["a tighter convergence of it", "A larger hvp_step_bohr"] {
        assert_eq!(reason.matches(setting).count(), 1, "{reason}");
    }
}

/// A longer step leaves less rounding, and the rate has it in its bar.
#[test]
fn less_noise_in_the_products_is_in_the_bar_of_the_rate() {
    let exact = number(&row("no-noise", "", "chirped", ""), "ln_kappa");
    let row = row("less-noise", "", "chirped", "hvp_step_bohr = 5.0e-15");
    let (value, bar) = (
        number(&row, "ln_kappa"),
        number(&row["stopping_bar"], "total"),
    );
    assert!((value - exact).abs() <= bar, "{value} {exact} {bar:e}");
    assert!((1e-3..1.0).contains(&bar), "{bar:e}");
    assert_eq!(row["stopping_bar"]["target_met"], false);
}

/// The second measurement of the products gives only their error. When the engine fails there,
/// the row keeps its rate, is uncertain, says what failed and has no error bar.
#[test]
fn a_failure_while_the_error_is_measured_leaves_the_rate() {
    let row = |name: &str, wrong: &str| {
        report(name, [0.0; 3], 150.0, wrong, "chirped", "")["results"][0].clone()
    };
    let clean = row("measured", "");
    let calls = number(&clean["evaluations"], "forces") as i64;
    assert!(number(&clean["stopping_bar"], "total") > 0.0);
    let mut places = Vec::new();
    for at in (0..calls).rev() {
        let failed = row("fails", &format!("-1 0 {at}"));
        let bar = &failed["stopping_bar"];
        let Some(reason) = bar["products_failure"].as_str() else {
            // A few calls between the two measurements are asked for again.
            if places.len() == 2 {
                break;
            }
            assert_eq!(failed["status"], "ok", "{at}");
            assert!(number(bar, "total") > 0.0, "{at}: {bar}");
            continue;
        };
        assert_eq!(failed["status"], "uncertain", "{at}");
        assert_eq!(failed["ln_kappa"], clean["ln_kappa"], "{at}");
        assert!(bar["total"].is_null() && bar["products"].is_null(), "{bar}");
        assert!(bar["target_met"].is_null(), "{bar}");
        assert_eq!(bar["determinant"], clean["stopping_bar"]["determinant"]);
        assert!(failed["recommended"]["bar"].is_null(), "{failed}");
        assert!(reason.contains("rgpot force"), "{reason}");
        let warning = failed["warning"].as_str().expect("warning");
        assert!(warning.contains(reason), "{warning}");
        let known = ["half the step", "of the saddle"];
        let place = known.iter().position(|place| reason.contains(place));
        if places.last() != Some(&place) {
            places.push(place);
        }
    }
    // From the last call backwards. A failure in the second measurement of the determinant
    // starts the determinant again.
    assert_eq!(places, [Some(0), Some(1)]);
}
