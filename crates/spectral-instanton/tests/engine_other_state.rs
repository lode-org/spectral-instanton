//! `kind = "rgpot"` with an engine that settles on another electronic state at some calls.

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
    let place = directory().join(name);
    std::fs::create_dir_all(&place).expect("create the directory of the case");
    std::fs::write(place.join("saddle.xyz"), "1\n\nH 0.0 0.0 0.0\n").expect("geometry");
    std::fs::write(place.join("calls.txt"), wrong).expect("calls");
    let config = place.join("config.toml");
    std::fs::write(
        &config,
        format!(
            r#"
                schema_version = 1
                temperatures = [250.0]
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
    let report: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{error}: {}", String::from_utf8_lossy(&output.stderr)));
    report["results"][0].clone()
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

#[test]
fn a_state_that_keeps_changing_is_refused_with_the_reason() {
    let row = row("changing", "1000 2", "chirped", "");
    assert_eq!(row["status"], "refused");
    let reason = row["refusal"]["reason"].as_str().expect("reason");
    assert!(reason.contains("another electronic state"), "{reason}");
}
