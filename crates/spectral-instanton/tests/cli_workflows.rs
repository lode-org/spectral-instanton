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

/// The engine of `examples/pair_lattice_engine.rs`. `cargo test` builds that
/// example as a test program only, so the library is built here.
fn pair_lattice_engine() -> PathBuf {
    let profile = Path::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .parent()
        .expect("profile directory");
    let name = profile.file_name().expect("profile").to_string_lossy();
    let build = Command::new(env!("CARGO"))
        .args(["build", "--locked", "--example", "pair_lattice_engine"])
        .args(["--profile", if name == "debug" { "dev" } else { &name }])
        .arg("--target-dir")
        .arg(profile.parent().expect("target directory"))
        .current_dir(manifest())
        .output()
        .expect("run cargo");
    assert!(
        build.status.success(),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    profile.join("examples").join(format!(
        "{}pair_lattice_engine{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    ))
}

/// The report of a run in which every temperature has a rate.
fn rates(output: &std::process::Output) -> serde_json::Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("parse JSON report")
}

#[test]
fn a_molecule_with_fixed_atoms_has_a_rate_when_nothing_can_turn() {
    // scripts/pair_lattice_rate.py --strength -1 --width 0.5 --pair 1.6
    //   --masses 47.867 1.008 --temperatures 150
    const REFERENCE: f64 = 7.402_705_16;
    let engine = pair_lattice_engine();
    let directory = temporary_directory("spectral-instanton-held-molecule");
    std::fs::write(directory.join("pairs.txt"), "-1.0 0.5").expect("write engine configuration");
    let config = directory.join("rate.toml");
    // Hydrogen between two heavy atoms, with empty space round them.
    let rate = |flags: [u8; 2], further: &str, molecule: bool| {
        let atoms = 2 + usize::from(!further.is_empty());
        std::fs::write(
            directory.join("saddle.con"),
            format!(
                "molecule\n{{\"con_spec_version\":2}}\n40.0 40.0 40.0\n90.0 90.0 90.0\n0 0\n\
                 0 0 1\n2\n1 {atoms}\n1.008 47.867\nH\nCoordinates of Component 1\n\
                 10.8 10.0 10.0 0 0\nTi\nCoordinates of Component 2\n\
                 10.0 10.0 10.0 {} 1\n11.6 10.0 10.0 {} 2\n{further}",
                flags[0], flags[1]
            ),
        )
        .expect("write geometry");
        std::fs::write(
            &config,
            format!(
                "temperatures = [150.0]\n[system]\nname = \"molecule\"\n\
                 geometry = \"saddle.con\"\nmolecule = {molecule}\n[pes]\nkind = \"rgpot\"\n\
                 engine = \"{}\"\nconfig = \"pairs.txt\"\n",
                engine.display()
            ),
        )
        .expect("write config");
        run("rate", &config, "json")
    };
    // Two fixed atoms leave a turn about their line, which moves no atom on it.
    for (further, molecule) in [("", false), ("", true), ("10.8 18.0 10.0 7 3\n", false)] {
        let report = rates(&rate([7, 7], further, molecule));
        let row = &report["results"][0];
        let ln_kappa = row["ln_kappa"].as_f64().expect("rate");
        let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
        assert!((ln_kappa - REFERENCE).abs() < bar, "{ln_kappa}");
    }
    // One fixed atom, and two with a free one beside their line.
    for (flags, further) in [([7, 0], ""), ([7, 7], "10.8 11.0 10.0 0 3\n")] {
        for molecule in [false, true] {
            let output = rate(flags, further, molecule);
            assert_eq!(output.status.code(), Some(2));
            let message = String::from_utf8_lossy(&output.stderr);
            assert!(message.contains("let the system turn"), "{message}");
        }
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn two_atoms_of_a_periodic_crystal_have_a_rate_without_their_translations() {
    // scripts/pair_lattice_rate.py --strength 5 --width 0.8 --cell 3 3 3
    //   --masses 1.008 47.867 --temperatures 95 70
    const REFERENCE: [(f64, f64); 2] = [(95.0, 6.744_438_32), (70.0, 21.182_213_77)];
    const FREE: &str = "5.0 0.8";
    const HELD: &str = "5.0 0.8 2.0 0.4 0.3 0.2";

    let engine = pair_lattice_engine();
    let directory = temporary_directory("spectral-instanton-crystal");
    let rate = |settings: &str, metadata: &str, pairs: &str| {
        std::fs::write(
            directory.join("saddle.con"),
            format!(
                "saddle of a pair lattice\n{metadata}\n3.0 3.0 3.0\n90.0 90.0 90.0\n0 0\n0 0 1\n\
                 2\n1 1\n47.867 1.008\nTi\nCoordinates of Component 1\n0.4 0.3 0.2 0 0\n\
                 H\nCoordinates of Component 2\n0.4 1.8 1.7 0 1\n"
            ),
        )
        .expect("write geometry");
        std::fs::write(directory.join("pairs.txt"), pairs).expect("write engine configuration");
        let config = directory.join("rate.toml");
        std::fs::write(
            &config,
            format!(
                r#"
                    temperatures = [95.0, 70.0]
                    [system]
                    name = "pair lattice"
                    geometry = "saddle.con"
                    {settings}
                    [pes]
                    kind = "rgpot"
                    engine = "{}"
                    config = "pairs.txt"
                    check_periodic_images = {}
                "#,
                engine.display(),
                // The spring to a fixed point is not repeated with the cell.
                pairs == FREE
            ),
        )
        .expect("write config");
        run("rate", &config, "json")
    };
    let refusal = |settings: &str, metadata: &str, pairs: &str| {
        let output = rate(settings, metadata, pairs);
        assert_eq!(output.status.code(), Some(2));
        String::from_utf8_lossy(&output.stderr).into_owned()
    };
    let version = r#"{"con_spec_version":2}"#;

    let output = rate("periodic = true", version, FREE);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse JSON report");
    for (row, (temperature, reference)) in REFERENCE.iter().enumerate() {
        let row = &report["results"][row];
        assert_eq!(row["temperature_k"], *temperature);
        let ln_kappa = row["ln_kappa"].as_f64().expect("rate");
        let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
        assert!((ln_kappa - reference).abs() < bar, "{ln_kappa} {reference}");
    }

    let message = refusal("", version, FREE);
    assert!(message.contains("system.periodic = true"), "{message}");
    let message = refusal("periodic = true", version, HELD);
    assert!(message.contains("system.periodic = false"), "{message}");
    let message = refusal("periodic = true\nmolecule = true", version, FREE);
    assert!(message.contains("exclude each other"), "{message}");
    assert!(rate("", version, HELD).status.success());

    let slab = r#"{"con_spec_version":2,"pbc":[true,true,false]}"#;
    let message = refusal("", slab, HELD);
    assert!(message.contains("leaves axis c open"), "{message}");
    let wire = r#"{"con_spec_version":2,"pbc":[true,false,false]}"#;
    let message = refusal("periodic = true", wire, FREE);
    assert!(message.contains("turns freely"), "{message}");
    let molecule = r#"{"con_spec_version":2,"pbc":[false,false,false]}"#;
    let message = refusal("periodic = true", molecule, FREE);
    assert!(message.contains("system.molecule"), "{message}");

    let config = directory.join("rate.toml");
    let geometry = directory.join("saddle.con");
    rate("periodic = true", version, FREE);
    // The heavy atom is fixed along x, along z and everywhere: the last lines with
    // --held x, --held z and --held xyz in addition.
    let free = std::fs::read_to_string(&geometry).expect("read geometry");
    for (flag, axes, reference) in [
        (1, &[0][..], [6.477_068_04, 20.719_371_06]),
        (4, &[2], [6.738_175_43, 21.163_993_45]),
        (7, &[0, 1, 2], [6.465_164_06, 20.683_437_95]),
    ] {
        let fixed = free.replace("0.4 0.3 0.2 0 0", &format!("0.4 0.3 0.2 {flag} 0"));
        std::fs::write(&geometry, fixed).expect("write geometry");
        let report = rates(&run("rate", &config, "json"));
        for (row, reference) in reference.iter().enumerate() {
            let row = &report["results"][row];
            let ln_kappa = row["ln_kappa"].as_f64().expect("rate");
            let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
            assert!((ln_kappa - reference).abs() < bar, "{ln_kappa} {reference}");
            for turn in 0..2 {
                let atom = |atom: usize, axis: usize| {
                    let points = &row["orbit"]["turning_points"][turn];
                    points[atom][axis].as_f64().expect("position")
                };
                for &axis in axes {
                    assert!((atom(0, axis) - [0.4, 0.3, 0.2][axis]).abs() < 1e-15);
                }
                assert!((atom(1, 0) - 0.4).abs() > 0.5);
            }
        }
    }
    // What the fixed coordinates leave free must be said to be.
    let fixed = free.replace("0.4 0.3 0.2 0 0", "0.4 0.3 0.2 4 0");
    rate("", version, FREE);
    std::fs::write(&geometry, &fixed).expect("write geometry");
    let output = run("rate", &config, "json");
    assert_eq!(output.status.code(), Some(2));
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.contains("no coordinate along x, y is fixed"),
        "{message}"
    );
    std::fs::write(
        &geometry,
        fixed
            .replace("1.7 0 1", "1.7 7 1")
            .replace("0.2 4 0", "0.2 7 0"),
    )
    .expect("write geometry");
    let output = run("rate", &config, "json");
    assert_eq!(output.status.code(), Some(2));
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("nothing is left to move"), "{message}");
    rate("periodic = true", version, FREE);

    // The same atoms without a cell.
    std::fs::write(
        directory.join("saddle.xyz"),
        "2\nno cell\nTi 0.4 0.3 0.2\nH 0.4 1.8 1.7\n",
    )
    .expect("write geometry");
    let text = std::fs::read_to_string(&config)
        .expect("read config")
        .replace(
            r#"geometry = "saddle.con""#,
            "geometry = \"saddle.xyz\"\nmasses_amu = [47.867, 1.008]",
        );
    std::fs::write(&config, text).expect("write config");
    let output = run("rate", &config, "json");
    assert_eq!(output.status.code(), Some(2));
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(message.contains("repeats along no axis"), "{message}");
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}
