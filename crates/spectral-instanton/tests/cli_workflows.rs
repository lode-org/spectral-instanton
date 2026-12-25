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
fn every_row_refused_exits_three_after_writing_the_report() {
    let directory = temporary_directory("spectral-instanton-refused");
    let config = directory.join("eckart-hot.toml");
    std::fs::write(
        &config,
        r#"
            schema_version = 1
            temperatures = [450.0, 400.0]
            uniform = false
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

const THROUGH_THE_CROSSOVER: &str = r#"
    schema_version = 1
    temperatures = [330.0, 300.0, 299.0, 270.0, 240.0, 150.0]
    [system]
    name = "Eckart"
    [pes]
    kind = "eckart"
    opacity = 12.0
    crossover_temperature = 300.0
"#;

#[test]
fn one_rate_is_recommended_through_the_crossover() {
    let directory = temporary_directory("spectral-instanton-crossover");
    let config = directory.join("eckart.toml");
    std::fs::write(&config, THROUGH_THE_CROSSOVER).expect("write config");
    let output = run("rate", &config, "json");
    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
    let crossover = report["crossover"]["temperature_k"].as_f64().expect("Tc");
    assert!((crossover - 300.0).abs() < 1e-6);
    let rows = report["results"].as_array().expect("rows");
    let recommended = |row: &serde_json::Value| {
        (
            row["recommended"]["ln_kappa"].as_f64().expect("ln kappa"),
            row["recommended"]["bar"].as_f64().expect("bar"),
        )
    };
    // Exact rates of this barrier.
    for (row, exact) in [(0, 1.487), (1, 1.817), (3, 2.280)] {
        let (value, bar) = recommended(&rows[row]);
        assert!((value - exact).abs() < 0.2, "{value} against {exact}");
        assert!((value - exact).abs() < bar);
    }
    let formulas: Vec<&str> = rows
        .iter()
        .map(|row| row["recommended"]["formula"].as_str().expect("formula"))
        .collect();
    assert_eq!(
        formulas,
        ["uniform", "uniform", "uniform", "uniform", "uniform", "plain"]
    );
    for row in rows {
        assert_eq!(row["status"], "ok");
        assert!(row["refusal"].is_null());
        assert!(!row["recommended"]["reason"].as_str().unwrap().is_empty());
        assert_eq!(row["ln_kappa"].is_null(), !row["plain_refusal"].is_null());
    }
    let hot = rows[0]["recommended"]["reason"].as_str().unwrap();
    assert!(hot.contains("at or above the crossover"), "{hot}");
    let deep = &rows[5];
    let gap = deep["ln_kappa"].as_f64().unwrap() - deep["uniform"]["ln_kappa"].as_f64().unwrap();
    assert!(gap.abs() < deep["uniform"]["bar"]["total"].as_f64().unwrap());

    let csv = run("rate", &config, "csv");
    let mut reader = csv::Reader::from_reader(csv.stdout.as_slice());
    let header = reader.headers().expect("header").clone();
    let column = |name: &str| header.iter().position(|h| h == name).expect("column");
    for (record, row) in reader.records().zip(rows) {
        let record = record.expect("record");
        let cell = |name: &str| record.get(column(name)).unwrap().to_string();
        assert_eq!(cell("recommended"), row["recommended"]["formula"]);
        let value: f64 = cell("recommended_ln_kappa").parse().expect("number");
        assert!((value - recommended(row).0).abs() < 1e-12);
        assert_eq!(cell("ln_kappa").is_empty(), row["ln_kappa"].is_null());
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_uniform_rate_leaves_the_plain_one_and_the_orbit_command_alone() {
    let directory = temporary_directory("spectral-instanton-uniform-off");
    let on = directory.join("on.toml");
    let off = directory.join("off.toml");
    let text =
        THROUGH_THE_CROSSOVER.replace("[330.0, 300.0, 299.0, 270.0, 240.0, 150.0]", "[150.0]");
    std::fs::write(&on, &text).expect("write config");
    std::fs::write(&off, format!("uniform = false\n{text}")).expect("write config");
    let read = |command: &str, config: &Path| -> serde_json::Value {
        serde_json::from_slice(&run(command, config, "json").stdout).expect("report")
    };
    let (with, without, orbit) = (read("rate", &on), read("rate", &off), read("orbit", &on));
    for key in [
        "ln_kappa",
        "stopping_bar",
        "evaluations",
        "components",
        "orbit",
    ] {
        assert_eq!(with["results"][0][key], without["results"][0][key], "{key}");
    }
    for report in [&without, &orbit] {
        assert!(report["crossover"].is_null());
        assert!(report["results"][0]["uniform"].is_null());
        assert!(report["results"][0]["recommended"].is_null());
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
fn the_interpolated_determinant_is_opt_in_and_reports_its_estimate() {
    let directory = temporary_directory("spectral-instanton-determinant");
    let config = directory.join("proton.toml");
    let rows = |determinant: &str| {
        std::fs::write(
            &config,
            format!(
                r#"
                temperatures = [150.0, 100.0]
                kb_convention = "pre_codata"
                {determinant}
                [system]
                name = "proton"
                [pes]
                kind = "proton"
            "#
            ),
        )
        .expect("write config");
        let output = run("rate", &config, "json");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        report["results"].as_array().expect("rows").clone()
    };
    let default = rows("");
    let direct = rows(r#"determinant = "direct""#);
    let interpolated = rows(r#"determinant = "interpolated""#);
    for ((default, direct), interpolated) in default.iter().zip(&direct).zip(&interpolated) {
        for key in ["ln_kappa", "stopping_bar", "evaluations"] {
            assert_eq!(default[key], direct[key]);
        }
        assert!(default["stopping_bar"].get("interpolation").is_none());
        assert!(default["evaluations"].get("interpolation_nodes").is_none());

        let bar = &interpolated["stopping_bar"];
        let number = |value: &serde_json::Value| value.as_f64().expect("number");
        let miss = (number(&interpolated["ln_kappa"]) - number(&direct["ln_kappa"])).abs();
        assert!(miss <= number(&bar["total"]), "{miss:.3e}: {bar}");
        assert!(number(&bar["interpolation"]) <= number(&bar["determinant"]));
        let calls = &interpolated["evaluations"];
        assert_eq!(
            calls["determinant_hvps"].as_u64(),
            calls["interpolation_nodes"].as_u64().map(|nodes| 2 * nodes)
        );
        assert!(
            calls["determinant_hvps"].as_u64() < direct["evaluations"]["determinant_hvps"].as_u64()
        );
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_interpolated_determinant_is_refused_where_it_has_no_route() {
    let directory = temporary_directory("spectral-instanton-determinant-refused");
    let config = directory.join("refused.toml");
    let eckart = "kind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = 300.0";
    for (strictness, surface, reason) in [
        ("certified", "kind = \"proton\"", "strictness"),
        ("production", eckart, "proton, cbe or rgpot"),
    ] {
        std::fs::write(
            &config,
            format!(
                "temperatures = [150.0]\nstrictness = \"{strictness}\"\n\
                 determinant = \"interpolated\"\n\
                 [system]\nname = \"refused\"\n[pes]\n{surface}\n"
            ),
        )
        .expect("write config");
        let output = run("rate", &config, "json");
        assert_eq!(output.status.code(), Some(2));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(reason), "{message}");
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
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
    assert_eq!(row["formula"], "gaussian");
    assert_eq!(row["bend"]["gaussian"]["ln_kappa"], row["ln_kappa"]);
    assert_eq!(row["bend"]["straight_orbit_morse_index"], 1);
    let integrated = row["bend"]["integrated"]["ln_kappa"]
        .as_f64()
        .expect("integrated rate");
    // Multiplied by the stiffening of the bend, which is weak at 300 K.
    assert!(integrated < ln_kappa && integrated > ln_kappa - 0.1);
}

/// `ln ∫ − ln ∫_G` of the plane integral at 50 K from a second program, which
/// has its own Newton solver, determinants and quadrature, about the straight
/// orbit, on 192 and 256 beads.
const CBE_50K_SHIFT: f64 = -2.4416;
/// `ln` of the straight orbit's Gaussian with `|λ|`, from
/// `docs/measurements/cbe-50k.md`.
const CBE_50K_STRAIGHT: f64 = 91.196_011_789_9;

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn h_ch4_below_the_split_returns_the_bend_integrated_rate() {
    let directory = temporary_directory("spectral-instanton-bend");
    let config = directory.join("cbe.toml");
    let shipped = manifest().join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml"))
        .expect("read config")
        .replace("[300.0]", "[50.0]")
        .replace("\"../", &format!("\"{}/../", shipped.display()));
    std::fs::write(&config, &text).expect("write config");
    let output = run("rate", &config, "json");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    assert_eq!(row["status"], "ok");
    assert_eq!(row["formula"], "bend-integrated");
    let bend = &row["bend"];
    assert_eq!(bend["straight_orbit_morse_index"], 3);
    assert_eq!(bend["gaussian"]["orbit"], "one-bent-orbit");
    assert_eq!(bend["gaussian"]["morse_index"], 1);
    assert_eq!(bend["integrated"]["ln_kappa"], row["ln_kappa"]);
    let ln_kappa = row["ln_kappa"].as_f64().expect("integrated rate");
    let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
    let referee = CBE_50K_STRAIGHT + CBE_50K_SHIFT;
    assert!(
        (ln_kappa - referee).abs() <= bar && bar < 0.05,
        "integrated {ln_kappa}, referee {referee}, bar {bar}"
    );
    let gaussian = bend["gaussian"]["ln_kappa"].as_f64().expect("bent orbit");
    assert!((gaussian - ln_kappa - 4.54).abs() < 0.05, "{gaussian}");
    assert_eq!(row["recommended"]["formula"], "bend-integrated");
    assert_eq!(row["recommended"]["ln_kappa"], row["ln_kappa"]);

    std::fs::write(&config, format!("bend_integral = false\n{text}")).expect("write config");
    let output = run("rate", &config, "json");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    assert_eq!(row["refusal"]["kind"], "morse-index");
    assert!(row["bend"].is_null() && row["ln_kappa"].is_null());
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn h_ch4_has_a_rate_at_and_above_the_crossover() {
    let directory = temporary_directory("spectral-instanton-cbe-crossover");
    let examples = manifest().join("examples");
    let text = std::fs::read_to_string(examples.join("config/h-ch4-cbe.toml"))
        .expect("example")
        .replace("[300.0]", "[341.0, 300.0]")
        .replace("\"certified\"", "\"production\"")
        .replace(
            "../geometries",
            &examples.join("geometries").to_string_lossy(),
        )
        .replace(
            "../../../../build",
            &manifest().join("../../build").to_string_lossy(),
        );
    let config = directory.join("h-ch4.toml");
    std::fs::write(&config, text).expect("write config");
    let output = run("rate", &config, "json");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
    let rows = report["results"].as_array().expect("rows");
    assert_eq!(rows[0]["status"], "ok");
    assert!(rows[0]["ln_kappa"].is_null());
    let hot = rows[0]["recommended"]["ln_kappa"].as_f64().expect("rate");
    assert!((hot - 1.212).abs() < 0.01, "{hot}");
    // MCTDH on this surface gives 1.486 at 300 K.
    let recommended = &rows[1]["recommended"];
    assert_eq!(recommended["formula"], "uniform");
    let error = recommended["ln_kappa"].as_f64().expect("rate") - 1.486;
    assert!(error.abs() < recommended["bar"].as_f64().expect("bar"));
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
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
