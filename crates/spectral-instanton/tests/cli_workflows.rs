use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const PROTON_150K_REFEREE: f64 = 1_114.397_094_521_986;
const CBE_300K_REFEREE: f64 = 2.273_406_079_128_106_8;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn run(command: &str, config: &Path, format: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg(command)
        .arg(config)
        .args(["--format", format, "--output", "-"])
        .output()
        .expect("run spectral-instanton")
}

fn temporary_directory(name: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock")
        .as_nanos();
    let path = std::env::temp_dir().join(format!("{name}-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&path).expect("create temporary directory");
    path
}

#[test]
fn explicit_stdout_overrides_configured_output_path() {
    let directory = temporary_directory("spectral-instanton-output");
    let configured_output = directory.join("should-not-be-written.json");
    let config = directory.join("eckart.toml");
    std::fs::write(
        &config,
        r#"
            schema_version = 1
            temperatures = [150.0]
            [system]
            name = "Eckart"
            [pes]
            kind = "eckart"
            opacity = 12.0
            crossover_temperature = 300.0
            [output]
            format = "json"
            path = "should-not-be-written.json"
        "#,
    )
    .expect("write config");

    let output = run("rate", &config, "json");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("report on stdout");
    assert_eq!(report["results"][0]["status"], "ok");
    assert!(!configured_output.exists());

    let dash_path = directory.join("-");
    let text = std::fs::read_to_string(&config)
        .expect("read config")
        .replace("should-not-be-written.json", "-");
    std::fs::write(&config, text).expect("rewrite config");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("rate")
        .arg(&config)
        .output()
        .expect("run spectral-instanton");
    assert!(output.status.success());
    serde_json::from_slice::<serde_json::Value>(&output.stdout).expect("configured stdout report");
    assert!(!dash_path.exists());

    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn a_config_given_by_its_bare_name_finds_the_library_beside_it() {
    let directory = temporary_directory("spectral-instanton-bare-name");
    std::fs::copy(
        manifest().join("examples/geometries/h-ch4-cbe.xyz"),
        directory.join("h-ch4-cbe.xyz"),
    )
    .expect("copy geometry");
    std::fs::write(directory.join("surface.so"), "not a library").expect("write library");
    std::fs::write(
        directory.join("h.toml"),
        r#"
            schema_version = 1
            temperatures = [300.0]
            [system]
            name = "H + CH4"
            geometry = "h-ch4-cbe.xyz"
            masses_amu = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]
            molecule = true
            [pes]
            kind = "cbe"
            library = "surface.so"
        "#,
    )
    .expect("write config");

    let refusal = |config: &str| {
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .current_dir(&directory)
            .args(["rate", config, "--format", "json", "--output", "-"])
            .output()
            .expect("run spectral-instanton");
        assert!(!output.status.success());
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let with_folder = refusal("./h.toml");
    assert!(with_folder.contains("./surface.so"), "{with_folder}");
    assert_eq!(refusal("h.toml"), with_folder);

    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn every_row_refused_exits_three_after_writing_the_report() {
    let directory = temporary_directory("spectral-instanton-refused");
    let config = directory.join("eckart-hot.toml");
    std::fs::write(
        &config,
        r#"
            schema_version = 1
            temperatures = [450.0, 400.0]
            [system]
            name = "Eckart above crossover"
            [pes]
            kind = "eckart"
            opacity = 12.0
            crossover_temperature = 300.0
        "#,
    )
    .expect("write config");
    let output = run("rate", &config, "json");
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("the report is still written");
    let rows = report["results"].as_array().expect("result rows");
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row["status"], "refused");
        assert_eq!(row["refusal"]["kind"], "numerical-refusal");
        assert_eq!(
            row["refusal"]["reason"],
            "the canonical Eckart instanton exists only below crossover"
        );
        assert!(row["ln_kappa"].is_null());
        for key in ["total", "determinant", "orbit", "roundoff", "symmetry"] {
            assert!(row["stopping_bar"][key].is_null(), "{key}");
        }
        for key in [
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "gpridge",
        ] {
            assert!(row["evaluations"][key].is_null(), "{key}");
        }
        for key in [
            "action",
            "log_determinant",
            "phase",
            "rotation",
            "stable_modes",
        ] {
            assert!(row["components"][key].is_null(), "{key}");
        }
        for key in [
            "cosines",
            "rungs",
            "rejected_steps",
            "newton_steps",
            "residual_norm",
            "morse_index",
        ] {
            assert!(row["orbit"][key].is_null(), "{key}");
        }
    }
    assert!(String::from_utf8_lossy(&output.stderr).contains("every configured temperature"));

    let csv = run("rate", &config, "csv");
    assert_eq!(csv.status.code(), Some(3));
    let text = String::from_utf8(csv.stdout).expect("CSV UTF-8");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("header").split(',').collect();
    for line in lines {
        let cells: Vec<&str> = line.split(',').collect();
        assert_eq!(cells.len(), header.len());
        for key in [
            "ln_kappa",
            "bar_total",
            "bar_determinant",
            "bar_orbit",
            "bar_roundoff",
            "bar_symmetry",
            "forces",
            "solver_force_requests",
            "hvps",
            "saddle_hvps",
            "orbit_hvps",
            "determinant_hvps",
            "action",
            "log_determinant",
            "phase",
            "rotation",
            "stable_modes",
            "cosines",
            "gp_true_energy_calls",
            "gp_true_gradient_calls",
            "gp_true_hessian_calls",
            "gp_hessians",
            "gp_predictions",
            "gp_fits",
            "gp_observations",
        ] {
            let index = header.iter().position(|name| *name == key).expect(key);
            assert!(cells[index].is_empty(), "{key} printed {}", cells[index]);
        }
        let kind = header
            .iter()
            .position(|name| *name == "refusal_kind")
            .expect("refusal_kind");
        assert_eq!(cells[kind], "numerical-refusal");
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn eckart_example_runs_all_commands_end_to_end() {
    let config = manifest().join("examples/config/eckart.toml");
    for command in ["rate", "orbit", "scan"] {
        let output = run(command, &config, "json");
        assert!(
            output.status.success(),
            "{command}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("valid JSON report");
        assert_eq!(report["command"], command);
        assert_eq!(report["provenance"]["thread_policy"], "serial");
        let rows = report["results"].as_array().expect("result rows");
        assert_eq!(rows.len(), if command == "orbit" { 1 } else { 2 });
        for row in rows {
            assert_eq!(row["status"], "ok");
            assert!(row["evaluations"]["forces"].as_u64().is_some());
            let hvps = row["evaluations"]["hvps"].as_u64().expect("Eckart hvps");
            let saddle_hvps = row["evaluations"]["saddle_hvps"]
                .as_u64()
                .expect("Eckart saddle hvps");
            let orbit_hvps = row["evaluations"]["orbit_hvps"]
                .as_u64()
                .expect("Eckart orbit hvps");
            let det_hvps = row["evaluations"]["determinant_hvps"]
                .as_u64()
                .expect("Eckart determinant hvps");
            assert!(det_hvps > 0);
            assert_ne!(det_hvps, hvps);
            assert_eq!(hvps, saddle_hvps + orbit_hvps + det_hvps);
        }
    }

    let output = run("rate", &config, "csv");
    assert!(output.status.success());
    let text = String::from_utf8(output.stdout).expect("CSV UTF-8");
    assert!(
        text.starts_with("system,command,strictness,kb_convention,temperature_k,status,ln_kappa")
    );
    assert!(text.contains("symmetric Eckart toy,rate,"));
}

#[test]
fn proton_example_runs_through_generic_cold_rate() {
    let output = run(
        "rate",
        &manifest().join("examples/config/proton.toml"),
        "json",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("valid proton JSON");
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    assert_eq!(report["kb_convention"], "pre_codata");
    assert!(report["geometry"].is_null());
    let ln_kappa = row["ln_kappa"].as_f64().expect("proton ln kappa");
    let bar = row["stopping_bar"]["total"]
        .as_f64()
        .expect("proton stopping bar");
    assert!(
        (ln_kappa - PROTON_150K_REFEREE).abs() <= bar,
        "proton {ln_kappa:.16e}, referee {:.16e}, bar {bar:.3e}",
        PROTON_150K_REFEREE
    );
    let split = row["stopping_bar"]["determinant"]
        .as_f64()
        .expect("determinant bar")
        + row["stopping_bar"]["orbit"].as_f64().expect("orbit bar")
        + row["stopping_bar"]["roundoff"]
            .as_f64()
            .expect("roundoff bar")
        + row["stopping_bar"]["symmetry"]
            .as_f64()
            .expect("symmetry bar");
    assert_eq!(split, bar);
    assert!(
        row["stopping_bar"]["roundoff"]
            .as_f64()
            .expect("roundoff bar")
            > 0.0
    );
    assert!(row["evaluations"]["forces"].as_u64().is_some());
    assert!(row["evaluations"]["hvps"].as_u64().is_some());
}

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn h_ch4_cbe_example_runs_end_to_end() {
    let output = run(
        "rate",
        &manifest().join("examples/config/h-ch4-cbe.toml"),
        "json",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    let ln_kappa = row["ln_kappa"].as_f64().expect("CBE ln kappa");
    let bar = row["stopping_bar"]["total"].as_f64().expect("CBE bar");
    assert!(
        (ln_kappa - CBE_300K_REFEREE).abs() <= bar,
        "CBE {ln_kappa:.16e}, referee {:.16e}, bar {bar:.3e}",
        CBE_300K_REFEREE
    );
}

#[test]
#[ignore = "requires rgpot's external xtb engine shared library"]
fn malonaldehyde_xtb_example_runs_end_to_end() {
    let output = run(
        "rate",
        &manifest().join("examples/config/malonaldehyde-xtb.toml"),
        "json",
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid xtb JSON");
    assert_eq!(report["results"][0]["status"], "ok");
}
