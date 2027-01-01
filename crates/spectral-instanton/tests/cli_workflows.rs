mod h_ch4;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use h_ch4::{cbe_example, h_ch4_cbe_example};

const PROTON_150K_REFEREE: f64 = 1_114.397_094_521_986;
/// 2.27340607912810677 on the surface with the rounded unit of its forces. The
/// Python reference moves by -6.441e-7 with the exact unit.
const CBE_300K_REFEREE: f64 = 2.273_405_435_0;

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
        for key in [
            "total",
            "continuum_estimate",
            "determinant",
            "orbit",
            "roundoff",
            "symmetry",
            "products",
        ] {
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
            "meeting",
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
            "bar_products",
            "bar_force_jump",
            "bar_force_error",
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

    let status = |report: &serde_json::Value| report["results"][0]["status"].clone();
    assert_eq!((status(&with), status(&orbit)), ("ok".into(), "ok".into()));
    for command in ["rate", "scan"] {
        let output = run(command, &off, "json");
        assert_eq!(output.status.code(), Some(3));
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
        assert_eq!(status(&report), "uncertain");
        let warning = report["results"][0]["warning"].as_str().expect("a warning");
        assert!(warning.contains("with uniform = true"), "{warning}");
        assert_eq!(report["results"][0]["stopping_bar"]["target_met"], true);
    }
    let text =
        |command: &str| String::from_utf8(run(command, &off, "text").stdout).expect("a table");
    let (rate, orbit) = (text("rate"), text("orbit"));
    assert!(rate.contains("8.161392 (uncertain)"), "{rate}");
    assert!(rate.contains("with uniform = true"), "{rate}");
    let only = "The numerical error is that of the calculation only";
    assert!(
        orbit.contains(only) && !orbit.contains("(uncertain)"),
        "{orbit}"
    );
    assert!(!rate.contains(only), "{rate}");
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
    let continuum = row["stopping_bar"]["continuum_estimate"]
        .as_f64()
        .expect("continuum estimate");
    assert!(continuum > 0.0);
    let split = continuum
        + row["stopping_bar"]["determinant"]
            .as_f64()
            .expect("determinant bar")
        + row["stopping_bar"]["orbit"].as_f64().expect("orbit bar")
        + row["stopping_bar"]["roundoff"]
            .as_f64()
            .expect("roundoff bar")
        + row["stopping_bar"]["symmetry"]
            .as_f64()
            .expect("symmetry bar");
    let split = split
        + row["stopping_bar"]["unstable_mode"]
            .as_f64()
            .unwrap_or_default();
    // The part of the unstable mode is added rounded up.
    assert!([split, split.next_up()].contains(&bar), "{split} {bar}");
    assert_eq!(row["stopping_bar"]["products"], 0.0);
    assert!(
        row["stopping_bar"]["roundoff"]
            .as_f64()
            .expect("roundoff bar")
            > 0.0
    );
    assert!(row["evaluations"]["forces"].as_u64().is_some());
    assert!(row["evaluations"]["hvps"].as_u64().is_some());
}

/// Runs `rate` on the CBE surface with the atoms of the example in the order `atoms`, from a
/// `.con` file. The library does not exist, so an accepted order fails when it is opened.
fn cbe_refusal(directory: &Path, atoms: &[usize]) -> String {
    let example = std::fs::read_to_string(manifest().join("examples/geometries/h-ch4-cbe.xyz"))
        .expect("example geometry");
    let example: Vec<_> = example.lines().skip(2).collect();
    let count = atoms.len();
    let mut con = format!(
        "saddle\nx\n40 40 40\n90 90 90\n\n\n{count}\n{}\n{}\n",
        vec!["1"; count].join(" "),
        atoms
            .iter()
            .map(|&atom| if atom == 1 { "12.0107" } else { "1.00794" })
            .collect::<Vec<_>>()
            .join(" ")
    );
    for (index, &atom) in atoms.iter().enumerate() {
        let (symbol, position) = example[atom].split_once(' ').expect("symbol and position");
        con += &format!(
            "{symbol}\nCoordinates of Component {}\n{position} 0 {index}\n",
            index + 1
        );
    }
    std::fs::write(directory.join("saddle.con"), con).expect("write geometry");
    let config = directory.join("cbe.toml");
    std::fs::write(
        &config,
        r#"
            schema_version = 1
            temperatures = [300.0]
            [system]
            name = "H + CH4"
            geometry = "saddle.con"
            molecule = true
            [pes]
            kind = "cbe"
            library = "no-such-library.so"
        "#,
    )
    .expect("write config");
    let output = run("rate", &config, "json");
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
    String::from_utf8(output.stderr).expect("refusal as text")
}

#[test]
fn cbe_atoms_in_another_order_are_refused_with_the_expected_and_the_given_order() {
    let directory = temporary_directory("spectral-instanton-cbe-order");
    for (atoms, given) in [
        (&[1, 0, 2, 3, 4, 5][..], "the geometry has C H H H H H."),
        (&[0, 2, 3, 4, 5, 1], "the geometry has H H H H H C."),
        (&[0, 1, 2, 3, 4], "the geometry has H C H H H."),
        (
            &[5, 1, 2, 3, 4, 0],
            "in the geometry atom 1 is the hydrogen farthest from the carbon.",
        ),
    ] {
        let refusal = cbe_refusal(&directory, atoms);
        assert!(
            refusal.contains("for the atoms H C H H H H in this order"),
            "{refusal}"
        );
        assert!(refusal.contains(given), "{refusal}");
    }
    for accepted in [[0, 1, 2, 3, 4, 5], [2, 1, 0, 3, 4, 5]] {
        let refusal = cbe_refusal(&directory, &accepted);
        assert!(refusal.contains("libcbe: "), "{refusal}");
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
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
        let count = |name: &str| calls[name].as_u64().expect(name);
        // Two coordinates at the nodes and at the 8 places beside them that
        // measure the noise, and what the search for a jump of the force took.
        let nodes = 2 * (count("interpolation_nodes") + 8);
        let search = count("determinant_hvps") - nodes;
        assert!(search <= 20, "{search}");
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
        ("production", eckart, "proton, cbe, rgpot or potlibc"),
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
fn the_orbit_search_reads_interpolated_hessians_unless_told_otherwise() {
    let directory = temporary_directory("spectral-instanton-orbit-route");
    let config = directory.join("proton.toml");
    let report = |keys: &str, surface: &str| {
        std::fs::write(
            &config,
            format!(
                "temperatures = [150.0]\nkb_convention = \"pre_codata\"\n{keys}\n\
                 [system]\nname = \"orbit\"\n[pes]\n{surface}\n"
            ),
        )
        .expect("write config");
        run("rate", &config, "json")
    };
    let proton = "kind = \"proton\"";
    let eckart = "kind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = 300.0";
    let certified = "strictness = \"certified\"";
    let direct = "orbit = \"direct\"";
    let interpolated = "orbit = \"interpolated\"";

    let row = |keys: &str| {
        let output = report(keys, proton);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        report["results"][0].clone()
    };
    let products = |row: &serde_json::Value| row["evaluations"]["orbit_hvps"].as_u64();
    let number = |value: &serde_json::Value| value.as_f64().expect("number");
    let default = row("");
    let asked = row(interpolated);
    let surface = row(direct);
    for key in ["ln_kappa", "stopping_bar", "evaluations"] {
        assert_eq!(default[key], asked[key]);
    }
    assert!(products(&default) < products(&surface));
    assert!(default["evaluations"].get("orbit_fallback").is_none());
    let miss = (number(&default["ln_kappa"]) - number(&surface["ln_kappa"])).abs();
    assert!(miss <= number(&default["stopping_bar"]["total"]));
    assert_eq!(
        products(&row(certified)),
        products(&row(&format!("{certified}\n{direct}")))
    );

    for (keys, surface, reason) in [
        (
            format!("{certified}\n{interpolated}"),
            proton,
            "orbit = \"interpolated\" needs strictness",
        ),
        (
            interpolated.to_owned(),
            eckart,
            "orbit = \"interpolated\" needs a proton, cbe, rgpot or potlibc",
        ),
    ] {
        let output = report(&keys, surface);
        assert_eq!(output.status.code(), Some(2));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(reason), "{message}");
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_uniform_route_is_opt_in_and_agrees_with_the_chirped_one() {
    let directory = temporary_directory("spectral-instanton-uniform");
    let config = directory.join("proton.toml");
    let rows = |route: &str| {
        std::fs::write(
            &config,
            format!(
                "temperatures = [150.0, 100.0]\nkb_convention = \"pre_codata\"\n{route}\n\
                 [system]\nname = \"proton\"\n[pes]\nkind = \"proton\"\n"
            ),
        )
        .expect("write config");
        let output = run("rate", &config, "json");
        // Without a recommended rate no row has a known error.
        let recommends = !route.contains("uniform");
        let message = String::from_utf8_lossy(&output.stderr);
        let expected = if recommends { 0 } else { 3 };
        assert_eq!(output.status.code(), Some(expected), "{message}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("JSON");
        let rows = report["results"].as_array().expect("rows").clone();
        for row in rows.iter().filter(|_| !recommends) {
            assert_eq!(row["status"], "uncertain");
            let warning = row["warning"].as_str().expect("a warning");
            assert!(warning.contains("route = \"chirped\""), "{warning}");
        }
        rows
    };
    let default = rows("");
    let chirped = rows(r#"route = "chirped""#);
    let uniform = rows(r#"route = "uniform""#);
    for ((default, chirped), uniform) in default.iter().zip(&chirped).zip(&uniform) {
        for key in ["ln_kappa", "stopping_bar", "evaluations", "orbit"] {
            assert_eq!(default[key], chirped[key]);
        }
        let number = |value: &serde_json::Value| value.as_f64().expect("number");
        let bar = &uniform["stopping_bar"];
        let miss = (number(&uniform["ln_kappa"]) - number(&chirped["ln_kappa"])).abs();
        let allowed = number(&bar["total"]) + number(&chirped["stopping_bar"]["total"]);
        assert!(miss <= allowed, "{miss:.3e}: {bar}");
        assert!(number(&bar["total"]) <= 1e-4);
        assert!(number(&bar["determinant"]) > 0.0 && number(&bar["orbit"]) > 0.0);
        let terms = &uniform["components"];
        let sum = number(&terms["log_determinant"])
            + number(&terms["phase"])
            + number(&terms["stable_modes"])
            + terms["rotation"].as_f64().unwrap_or(0.0)
            - number(&terms["action"]);
        assert!((sum - number(&uniform["ln_kappa"])).abs() < 1e-9, "{terms}");
        assert!(uniform["evaluations"]["hvps"].as_u64() < chirped["evaluations"]["hvps"].as_u64());
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_first_order_correction_gives_the_exact_rate_of_a_barrier_through_the_crossover() {
    let directory = temporary_directory("spectral-instanton-anharmonic");
    let config = directory.join("eckart.toml");
    let text = "temperatures = [330.0, 300.0, 270.0, 240.0]\n[system]\nname = \"barrier\"\n\
                [pes]\nkind = \"eckart\"\nopacity = 12.0\ncrossover_temperature = 300.0\n";
    let report = |text: &str| -> serde_json::Value {
        std::fs::write(&config, text).expect("write config");
        let output = run("rate", &config, "json");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("valid JSON report")
    };
    let without = report(text);
    let with = report(&format!("{text}[anharmonic]\n"));
    // Nothing is across a path on a line.
    assert!(with["bar_leaves_out"].is_null() && without["bar_leaves_out"].is_null());
    let number = |value: &serde_json::Value| value.as_f64().expect("a number");
    // From exact scattering, see docs/derivations/uniform-crossover.md.
    for (i, exact) in [1.487, 1.817, 2.280, 2.956].into_iter().enumerate() {
        let (row, old) = (&with["results"][i], &without["results"][i]);
        assert!(old["anharmonic"].is_null());
        assert_eq!(row["ln_kappa"], old["ln_kappa"]);
        assert_eq!(row["uniform"]["ln_kappa"], old["uniform"]["ln_kappa"]);
        let (own, best) = (&row["anharmonic"], &row["recommended"]);
        assert_eq!(best["ln_kappa"], old["recommended"]["ln_kappa"]);
        assert!(own["warning"].is_null(), "{own}");
        let size = number(&own["correction"]).abs();
        let bar = number(&old["recommended"]["bar"]);
        assert_eq!(number(&best["bar"]), bar.max(size), "{best}");
        assert!((number(&own["bar"]["recommended"]) - (size - bar).max(0.0)).abs() < 1e-15);
        let sum = number(&own["formula_ln_kappa"]) + number(&own["correction"]);
        assert!((sum - number(&own["ln_kappa"])).abs() < 1e-12, "{own}");
        assert!((sum - exact).abs() < 0.012, "{sum} {exact}");
        assert!((number(&old["recommended"]["ln_kappa"]) - exact).abs() > 0.1);
        assert!(number(&own["bar"]["next_order"]) > 0.0);
    }

    let table = run("rate", &config, "csv");
    let table = String::from_utf8(table.stdout).expect("CSV UTF-8");
    let mut lines = table.lines();
    let header = lines.next().expect("a header");
    assert!(header.ends_with("anharmonic_ln_kappa_bar,anharmonic_warning,anharmonic_refusal"));
    assert!(lines.all(|line| line.ends_with(",,")), "{table}");
    let table = run("rate", &config, "text");
    let table = String::from_utf8(table.stdout).expect("text UTF-8");
    assert!(table.contains("First-order anharmonic correction of ln kappa, which no rate above"));
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn a_correction_above_the_size_limit_gives_no_corrected_rate() {
    let directory = temporary_directory("spectral-instanton-anharmonic-large");
    let config = directory.join("eckart.toml");
    let text = "temperatures = [150.0]\n[system]\nname = \"barrier\"\n\
                [pes]\nkind = \"eckart\"\nopacity = 4.5\ncrossover_temperature = 300.0\n";
    let row = |text: &str| -> serde_json::Value {
        std::fs::write(&config, text).expect("write config");
        let output = run("rate", &config, "json");
        let mut report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("valid JSON report");
        report["results"][0].take()
    };
    let without = row(text);
    let with = row(&format!("{text}[anharmonic]\n"));
    let own = &with["anharmonic"];
    assert!(own["ln_kappa"].is_null() && own["correction"].is_null());
    let warning = own["warning"].as_str().expect("a warning");
    let size: f64 = warning
        .strip_prefix("the first order of ")
        .and_then(|rest| rest.split(' ').next())
        .and_then(|size| size.parse().ok())
        .unwrap_or_else(|| panic!("no size in {warning}"));
    assert!(warning.contains("above the size limit"), "{warning}");
    let (best, plain) = (&with["recommended"], &without["recommended"]);
    assert_eq!(best["ln_kappa"], plain["ln_kappa"]);
    let bar = |rate: &serde_json::Value| rate["bar"].as_f64().expect("a bar");
    assert!(
        (bar(best) - bar(plain).max(size.abs())).abs() < 0.006,
        "{best} {warning}"
    );
    assert!(own["bar"]["next_order"].as_f64().expect("a number") > 0.5);
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_anharmonic_correction_is_refused_where_it_does_not_apply() {
    let directory = temporary_directory("spectral-instanton-anharmonic-refused");
    let config = directory.join("refused.toml");
    let geometry = manifest().join("examples/geometries/h-ch4-cbe.xyz");
    let methane = |molecule: bool| {
        format!(
            "[system]\nname = \"refused\"\ngeometry = \"{}\"\nmolecule = {molecule}\n\
             masses_amu = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]\n\
             [pes]\nkind = \"cbe\"\nlibrary = \"libcbe.so\"\n[anharmonic]\n",
            geometry.display()
        )
    };
    let reactant = "[[anharmonic.reactants]]\nname = \"X\"\natoms = ";
    let model = |kind: &str| {
        format!("[system]\nname = \"refused\"\n[pes]\nkind = \"{kind}\"\n[anharmonic]\n")
    };
    for (tables, reason) in [
        (model("proton"), "system.geometry"),
        (
            format!(
                "{}{reactant}[0]\n",
                model("eckart").replace(
                    "[anharmonic]",
                    "opacity = 12.0\ncrossover_temperature = 300.0\n[anharmonic]"
                )
            ),
            "free particle",
        ),
        (methane(true), "needs the reactants"),
        (
            format!("{}{reactant}[5]\n", methane(true)),
            "share out the atoms",
        ),
        (
            format!(
                "{}{reactant}[5]\n{reactant}[0, 1, 2, 3, 4]\n",
                methane(false)
            ),
            "system.molecule = true",
        ),
    ] {
        std::fs::write(&config, format!("temperatures = [250.0]\n{tables}")).expect("write config");
        let output = run("rate", &config, "json");
        assert_eq!(output.status.code(), Some(2));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(message.contains(reason), "{reason}: {message}");
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn the_uniform_route_is_refused_where_it_does_not_apply() {
    let directory = temporary_directory("spectral-instanton-uniform-refused");
    let config = directory.join("refused.toml");
    let proton = "[system]\nname = \"refused\"\n[pes]\nkind = \"proton\"";
    let eckart = "[system]\nname = \"refused\"\n[pes]\nkind = \"eckart\"\n\
                  opacity = 12.0\ncrossover_temperature = 300.0";
    for (settings, tables, reason) in [
        ("strictness = \"certified\"", proton, "strictness"),
        (
            "determinant = \"interpolated\"",
            proton,
            "determinant setting",
        ),
        ("orbit = \"direct\"", proton, "orbit setting"),
        (
            "returns_by_trajectories = true",
            proton,
            "returns_by_trajectories needs",
        ),
        ("", eckart, "proton, cbe, rgpot or potlibc"),
    ] {
        std::fs::write(
            &config,
            format!("temperatures = [150.0]\nroute = \"uniform\"\n{settings}\n{tables}\n"),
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
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_cbe_example_runs_end_to_end() {
    let directory = temporary_directory("spectral-instanton-cbe");
    let config = directory.join("cbe.toml");
    std::fs::write(&config, h_ch4_cbe_example()).expect("write config");
    let output = run("rate", &config, "json");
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
    // The uniform rate is recommended, so nothing needs the bend. The strictness
    // of this file takes more than the default, which needs 15,000. The check for a
    // resonance of the bend takes 3,700 of them.
    assert!(row["bend"].is_null() && row["warning"].is_null());
    let total = &row["total_evaluations"]["gradient_equivalents"];
    assert!(total.as_u64().expect("total") < 34_000, "{total}");
    let recommended = row["recommended"].clone();
    let estimate = |key: &str| row["bend_estimate"][key].as_f64().expect("estimate");
    let known = estimate("shift").abs() + estimate("bar");
    assert!(known > 0.07 && recommended["bar"].as_f64() > row["uniform"]["bar"]["total"].as_f64());

    let asked = format!("bend_integral = true\n{}", h_ch4_cbe_example());
    std::fs::write(&config, asked).expect("write config");
    let output = run("rate", &config, "json");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    // The same rate. Its bar has what the unused integral moves it by, and without the
    // integral the estimate of that with its error.
    let best = &row["recommended"];
    for key in ["formula", "ln_kappa"] {
        assert_eq!(best[key], recommended[key]);
    }
    let [with, without] =
        [best, &recommended].map(|rate| rate["bar"].as_f64().expect("recommended bar"));
    assert!((with - without).abs() < 0.04, "{without} {with}");
    let total = &row["total_evaluations"]["gradient_equivalents"];
    assert!(total.as_u64().expect("total") > 400_000, "{total}");
    assert_eq!(row["bend"]["gaussian"]["ln_kappa"], row["ln_kappa"]);
    assert_eq!(row["bend"]["straight_orbit_morse_index"], 1);
    let integrated = row["bend"]["integrated"]["ln_kappa"]
        .as_f64()
        .expect("integrated rate");
    // Multiplied by the stiffening of the bend, which is weak at 300 K.
    assert!(integrated < ln_kappa && integrated > ln_kappa - 0.1);
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

/// `ln κ` of H + CH4 at 280 K with `strictness = "certified"`, whose bar is 6e-8.
const CBE_280K: f64 = 2.413_900_784;

#[test]
#[ignore = "needs GPR_CAPI and the H + CH4 surface"]
fn a_learned_rate_holds_its_error_estimate_with_few_surface_calls() {
    let directory = temporary_directory("spectral-instanton-surrogate");
    let config = directory.join("cbe.toml");
    let library = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let text = cbe_example("h-ch4-cbe-surrogate.toml")
        .replace("[300.0]", "[280.0]")
        .replace("/opt/gpridge/lib/libgpridge.so", &library);
    assert!(text.contains(&library), "{text}");
    std::fs::write(&config, text).expect("write config");
    let output = run("rate", &config, "json");
    // The one row is `uncertain`: a learned run has no error of the formula.
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid JSON");
    let row = &report["results"][0];
    assert_eq!(row["status"], "uncertain");
    let ln_kappa = row["ln_kappa"].as_f64().expect("rate");
    let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
    assert!((ln_kappa - CBE_280K).abs() <= bar && bar <= 1e-2, "{row}");
    let calls = &row["evaluations"];
    let forces = calls["forces"].as_u64().expect("forces");
    let products = calls["hvps"].as_u64().expect("products");
    assert!(forces + 2 * products < 1000, "{calls}");
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

/// First order of every mode of the path less that of the reactants at 150 K,
/// from a second program with other coordinates and 256 beads.
const CBE_150K_FIRST_ORDER: f64 = 0.445;

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_has_the_first_order_correction_of_a_second_program() {
    let directory = temporary_directory("spectral-instanton-cbe-anharmonic");
    let config = directory.join("cbe.toml");
    let text: String = h_ch4_cbe_example()
        .lines()
        .filter(|line| !line.starts_with("temperatures") && !line.starts_with("strictness"))
        .map(|line| format!("{line}\n"))
        .collect();
    let reactants = "[anharmonic]\n[[anharmonic.reactants]]\nname = \"H\"\natoms = [5]\n\
                     [[anharmonic.reactants]]\nname = \"CH4\"\natoms = [0, 1, 2, 3, 4]\n";
    let settings = "temperatures = [150.0]\nbend_integral = false\n";
    std::fs::write(&config, format!("{settings}{text}{reactants}")).expect("write config");
    let output = run("rate", &config, "json");
    // The one row is `uncertain`: the first order along the path is above the limit.
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    assert_eq!(row["status"], "uncertain");
    let own = &row["anharmonic"];
    let correction = own["correction"].as_f64().expect("a correction");
    assert!((correction - CBE_150K_FIRST_ORDER).abs() < 0.004, "{own}");
    assert!(own["integrates"].is_null());
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

/// `ln ∫ − ln ∫_G` of the plane integral at 50 K from a second program, which
/// has its own Newton solver, determinants and quadrature, about the straight
/// orbit, on 192 and 256 beads.
const CBE_50K_SHIFT: f64 = -2.4416;
/// `ln` of the straight orbit's Gaussian with `|λ|`, from
/// `docs/measurements/cbe-50k.md`.
const CBE_50K_STRAIGHT: f64 = 91.196_011_789_9;

/// The report of `rate` for the H + CH4 example at 50 K.
fn h_ch4_at_50_kelvin(config: &Path) -> serde_json::Value {
    let text = h_ch4_cbe_example().replace("[300.0]", "[50.0]");
    std::fs::write(config, text).expect("write config");
    let output = run("rate", config, "json");
    // Nothing measures the error of the path there, so no row is `ok`.
    assert_eq!(
        output.status.code(),
        Some(3),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("valid CBE JSON")
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_below_the_split_returns_the_bend_integrated_rate() {
    let directory = temporary_directory("spectral-instanton-bend");
    let config = directory.join("cbe.toml");
    let report = h_ch4_at_50_kelvin(&config);
    let row = &report["results"][0];
    assert_eq!(row["status"], "uncertain");
    assert_eq!(row["formula"], "bend-integrated");
    let bend = &row["bend"];
    assert_eq!(bend["straight_orbit_morse_index"], 3);
    assert_eq!(bend["gaussian"]["orbit"], "one-bent-orbit");
    assert_eq!(bend["gaussian"]["morse_index"], 1);
    assert_eq!(bend["integrated"]["ln_kappa"], row["ln_kappa"]);
    let ln_kappa = row["ln_kappa"].as_f64().expect("integrated rate");
    let bar = row["stopping_bar"]["total"].as_f64().expect("bar");
    let referee = CBE_50K_STRAIGHT + CBE_50K_SHIFT;
    let jump = row["stopping_bar"]["force_jump"].as_f64().expect("a jump");
    // The jump of the force makes the bar wide, see the ignored test below. Its part
    // was 1.29 to 1.36 on different machines: it rests on a few directions that turn
    // with the molecule. So it has a wide limit, and the rest of the bar has its own.
    assert!(
        (ln_kappa - referee).abs() <= bar.min(0.05) && bar - jump < 0.05 && jump < 1.6,
        "integrated {ln_kappa}, referee {referee}, bar {bar}, jump {jump}"
    );
    let gaussian = bend["gaussian"]["ln_kappa"].as_f64().expect("bent orbit");
    assert!((gaussian - ln_kappa - 4.54).abs() < 0.05, "{gaussian}");
    // The recommended rate has no energies below the lowest level of the reactants.
    let recommended = &row["recommended"];
    assert_eq!(
        recommended["formula"],
        "bend-integrated-from-reactant-level"
    );
    let shift = recommended["ln_kappa"].as_f64().expect("a rate") - ln_kappa;
    let left_out = row["reactant_level"]["shift"].as_f64().expect("a shift");
    assert!((shift - left_out).abs() < 1e-9, "{shift} {left_out}");
    assert!(shift < 0.0 && shift > -0.02, "{shift}");
    assert!(recommended["bar"].is_null());
    let warning = row["warning"].as_str().expect("warning");
    assert!(warning.contains("It has no error bar"), "{warning}");

    let text = h_ch4_cbe_example().replace("[300.0]", "[50.0, 60.0]");
    std::fs::write(&config, format!("bend_integral = false\n{text}")).expect("write config");
    let output = run("rate", &config, "json");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("valid CBE JSON");
    let row = &report["results"][0];
    assert_eq!(row["refusal"]["kind"], "morse-index");
    assert!(row["bend"].is_null() && row["ln_kappa"].is_null());
    let near = &report["results"][1];
    assert_eq!(near["recommended"]["formula"], "plain");
    let warning = near["warning"].as_str().expect("warning");
    assert!(warning.contains("bend_integral = true"), "{warning}");
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
#[ignore = "not reached: the bar is 1.31 to 1.38, and all but 0.02 of it is `force_jump`, from the \
            jump of the force on this surface"]
fn h_ch4_below_the_split_has_a_bar_below_0_05() {
    let directory = temporary_directory("spectral-instanton-bend-bar");
    let report = h_ch4_at_50_kelvin(&directory.join("cbe.toml"));
    let bar = &report["results"][0]["stopping_bar"];
    assert!(bar["total"].as_f64().expect("bar") < 0.05, "{bar}");
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
#[cfg_attr(
    not(feature = "cbe-surface"),
    ignore = "needs the H + CH4 surface: build with --features cbe-surface"
)]
fn h_ch4_has_a_rate_at_and_above_the_crossover() {
    let directory = temporary_directory("spectral-instanton-cbe-crossover");
    let text = h_ch4_cbe_example()
        .replace("[300.0]", "[341.0, 300.0]")
        .replace("\"certified\"", "\"production\"");
    let config = directory.join("h-ch4.toml");
    std::fs::write(&config, text).expect("write config");
    let output = run("rate", &config, "json");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
    let rows = report["results"].as_array().expect("rows");
    assert_eq!(rows[0]["status"], "ok");
    assert!(rows[0]["ln_kappa"].is_null());
    let hot = rows[0]["recommended"]["ln_kappa"].as_f64().expect("rate");
    assert!((hot - 1.201).abs() < 0.01, "{hot}");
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
        assert!(report["bar_leaves_out"].is_string(), "{report}");
    }
    let table = run("rate", &config, "text");
    let table = String::from_utf8(table.stdout).expect("text UTF-8");
    assert!(table.contains("leaves out the anharmonicity of the modes across the path"));
    // The orbit file has all atoms, and the forces on those that do not move.
    rate([7, 7], "", false);
    for route in ["uniform", "chirped"] {
        let settings = std::fs::read_to_string(directory.join("rate.toml")).expect("read config");
        let config = directory.join("orbit.toml");
        std::fs::write(&config, format!("route = \"{route}\"\n{settings}")).expect("write config");
        let orbit = directory.join("orbit.con");
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .args(["orbit", "--orbit-file"])
            .args([&orbit, &config])
            .output()
            .expect("run command");
        assert!(output.status.success(), "{output:?}");
        let frames = std::fs::read_to_string(orbit).expect("read orbit file");
        let of = |flags: &str| frames.lines().filter(|line| line.ends_with(flags)).count();
        let nodes = of(" 0 0") / 2;
        assert!(nodes > 64, "{nodes}");
        let still = |place: &str| frames.lines().filter(|line| *line == place).count();
        assert_eq!(still("10.0 10.0 10.0 7 1"), nodes);
        assert_eq!(still("11.6 10.0 10.0 7 2"), nodes);
        assert_eq!(still("0.0 0.0 0.0 7 1"), 0);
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

/// A script sees from the exit status that no row is certified.
#[test]
fn forces_with_noise_give_a_rate_that_does_not_count_as_certified() {
    let engine = pair_lattice_engine();
    let directory = temporary_directory("spectral-instanton-noise-limited");
    std::fs::write(directory.join("pairs.txt"), "-1.0 0.5").expect("write engine configuration");
    std::fs::write(
        directory.join("saddle.con"),
        "molecule\n{\"con_spec_version\":2}\n40.0 40.0 40.0\n90.0 90.0 90.0\n0 0\n0 0 1\n2\n1 2\n\
         1.008 47.867\nH\nCoordinates of Component 1\n10.8 10.0 10.0 0 0\n\
         Ti\nCoordinates of Component 2\n10.0 10.0 10.0 7 1\n11.6 10.0 10.0 7 2\n",
    )
    .expect("write geometry");
    let config = directory.join("rate.toml");
    let rate = |strictness: &str, step: f64| {
        std::fs::write(
            &config,
            format!(
                "temperatures = [150.0, 250.0]\nstrictness = \"{strictness}\"\n[system]\n\
                 name = \"molecule\"\ngeometry = \"saddle.con\"\nmolecule = false\n[pes]\n\
                 kind = \"rgpot\"\nengine = \"{}\"\nconfig = \"pairs.txt\"\n\
                 hvp_step_bohr = {step:?}\n",
                engine.display()
            ),
        )
        .expect("write config");
        run("rate", &config, "json")
    };
    let row = |output: &std::process::Output, index: usize| -> serde_json::Value {
        let report: serde_json::Value =
            serde_json::from_slice(&output.stdout).expect("parse JSON report");
        report["results"][index].clone()
    };
    let quiet = rate("production", 5.0e-3);
    assert_eq!(quiet.status.code(), Some(0));
    let exact = row(&quiet, 0)["ln_kappa"].as_f64().expect("rate");

    // So short a step leaves mostly rounding in the differences of the forces.
    let noisy = rate("certified", 3.0e-9);
    let message = String::from_utf8_lossy(&noisy.stderr);
    assert_eq!(noisy.status.code(), Some(3), "{message}");
    assert!(
        message.contains("no configured temperature reached the accuracy"),
        "{message}"
    );
    let found = row(&noisy, 0);
    assert_eq!(found["status"], "noise-limited", "{found}");
    assert_eq!(found["stopping_bar"]["target_met"], false);
    let why = found["stopping_bar"]["above_target"].as_str();
    assert!(why.expect("reason").contains("the forces carry an error"));
    let bar = found["stopping_bar"]["total"].as_f64().expect("bar");
    let ln_kappa = found["ln_kappa"].as_f64().expect("rate");
    assert!((ln_kappa - exact).abs() < bar + 1e-4, "{ln_kappa} {exact}");

    // Above the crossover the rate rests on the orbits of the row below it.
    let shared = row(&noisy, 1);
    assert_eq!(shared["status"], "noise-limited", "{shared}");
    assert_eq!(shared["ln_kappa"], serde_json::Value::Null);
    let why = shared["stopping_bar"]["above_target"].as_str();
    assert!(why.expect("reason").contains("near the crossover"));
    let uniform = |row: &serde_json::Value| row["uniform"]["ln_kappa"].as_f64().expect("rate");
    let bar = shared["uniform"]["bar"]["numerical"].as_f64().expect("bar");
    assert!((uniform(&shared) - uniform(&row(&quiet, 1))).abs() < bar);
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
