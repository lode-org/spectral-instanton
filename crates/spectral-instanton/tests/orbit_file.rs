use std::path::{Path, PathBuf};
use std::process::Command;

use readcon_core::iterators::ConFrameIterator;
use readcon_core::types::ConFrame;
use spectral_instanton::AMU;

fn manifest() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn temporary_directory(name: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
    std::fs::create_dir(&path).expect("create temporary directory");
    path
}

#[test]
fn an_orbit_file_that_cannot_be_written_is_refused_before_the_run() {
    let directory = temporary_directory("spectral-instanton-orbit-file");
    let orbit = directory.join("orbit.con");
    let run_orbit = |command: &str, config: &str, path: &Path| {
        Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg(command)
            .arg(manifest().join("examples/config").join(config))
            .arg("--orbit-file")
            .arg(path)
            .output()
            .expect("run spectral-instanton")
    };
    for (command, config, path, reason) in [
        ("orbit", "eckart.toml", orbit.as_path(), "have none"),
        ("orbit", "proton.toml", orbit.as_path(), "have none"),
        ("orbit", "h-ch4-cbe.toml", Path::new("-"), "needs a path"),
        ("rate", "h-ch4-cbe.toml", orbit.as_path(), "--orbit-file"),
    ] {
        let output = run_orbit(command, config, path);
        assert_eq!(output.status.code(), Some(2), "{command} {config}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{command} {config}: {stderr}");
        assert!(output.stdout.is_empty());
        assert!(!orbit.exists());
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn a_corpus_of_orbits_that_cannot_be_written_is_refused_before_the_run() {
    let directory = temporary_directory("spectral-instanton-orbit-corpus");
    let corpus = directory.join("orbits.db");
    let mut cases = Vec::new();
    if cfg!(feature = "orbit-corpus") {
        cases.extend([
            ("rate", "eckart.toml", corpus.as_path(), "have none"),
            ("scan", "proton.toml", corpus.as_path(), "have none"),
            (
                "orbit",
                "h-ch4-cbe.toml",
                Path::new("-"),
                "needs a directory",
            ),
        ]);
    } else {
        cases.push((
            "rate",
            "h-ch4-cbe.toml",
            corpus.as_path(),
            "orbit-corpus feature",
        ));
    }
    for (command, config, path, reason) in cases {
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg(command)
            .arg(manifest().join("examples/config").join(config))
            .arg("--orbit-corpus")
            .arg(path)
            .output()
            .expect("run spectral-instanton");
        assert_eq!(output.status.code(), Some(2), "{command} {config}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{command} {config}: {stderr}");
        assert!(output.stdout.is_empty());
        assert!(!corpus.exists());
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[cfg(feature = "orbit-corpus")]
#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn a_scan_appends_the_orbit_of_every_temperature_to_the_corpus() {
    use readcon_db::{ConCorpus, FrameKey};

    let directory = temporary_directory("spectral-instanton-orbit-corpus-scan");
    let shipped = manifest().join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml"))
        .expect("read config")
        .replace("[300.0]", "[300.0, 250.0]")
        .replace("\"../", &format!("\"{}/../", shipped.display()));
    let config = directory.join("cbe.toml");
    std::fs::write(&config, text).expect("write config");
    let corpus = directory.join("orbits.db");
    let scan = || {
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg("scan")
            .arg(&config)
            .arg("--orbit-corpus")
            .arg(&corpus)
            .output()
            .expect("run spectral-instanton");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&output.stdout).expect("report")
    };
    let report = scan();
    // A second run appends after the trajectories of the first.
    scan();
    let stored = ConCorpus::open_readonly(&corpus).expect("corpus");
    for trajectory in 1..=4_u64 {
        let row = &report["results"][((trajectory - 1) % 2) as usize];
        let metadata = stored
            .trajectory_metadata(trajectory)
            .expect("trajectory")
            .expect("metadata");
        let kept = &metadata["spectral_rate_report"];
        assert_eq!(kept["command"], "scan");
        assert_eq!(kept["results"].as_array().expect("rows").len(), 1);
        assert_eq!(kept["results"][0]["temperature_k"], row["temperature_k"]);
        assert_eq!(kept["results"][0]["status"], "ok");
        let text = stored
            .get_frame_text(FrameKey {
                traj_id: trajectory,
                frame_idx: 0,
            })
            .expect("frame");
        let first = ConFrameIterator::new(&text)
            .next()
            .expect("frame")
            .expect("CON frame");
        let orbit = &first.header.metadata["spectral_orbit"];
        assert!(orbit["nodes"].as_u64().expect("nodes") >= 65);
    }
    assert!(stored.trajectory_metadata(5).is_err());
    stored.close();
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
fn one_file_cannot_hold_the_report_and_the_orbit() {
    let directory = temporary_directory("spectral-instanton-one-file");
    std::fs::create_dir(directory.join("below")).expect("create directory");
    for (report, orbit) in [
        ("orbit.con", "orbit.con"),
        ("orbit.con", "./orbit.con"),
        ("below/../orbit.con", "orbit.con"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .current_dir(&directory)
            .arg("orbit")
            .arg(manifest().join("examples/config/h-ch4-cbe.toml"))
            .args(["--output", report, "--orbit-file", orbit])
            .output()
            .expect("run spectral-instanton");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{report} {orbit}: {stderr}");
        assert!(stderr.contains("different paths"), "{stderr}");
        assert!(!directory.join("orbit.con").exists());
    }

    #[cfg(unix)]
    {
        let run = |orbit: &str| {
            Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
                .current_dir(&directory)
                .arg("orbit")
                .arg(manifest().join("examples/config/h-ch4-cbe.toml"))
                .args(["--output", "report.json", "--orbit-file", orbit])
                .output()
                .expect("run spectral-instanton")
        };
        std::fs::write(directory.join("report.json"), "earlier").expect("write");
        std::fs::hard_link(directory.join("report.json"), directory.join("hard.con"))
            .expect("hard link");
        let output = run("hard.con");
        assert_eq!(output.status.code(), Some(2));
        assert_eq!(
            std::fs::read_to_string(directory.join("report.json")).expect("report"),
            "earlier"
        );
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn every_route_writes_its_orbit() {
    let directory = temporary_directory("spectral-instanton-orbit-routes");
    let shipped = manifest().join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml"))
        .expect("read config")
        .replace("\"certified\"", "\"production\"")
        .replace("\"../", &format!("\"{}/../", shipped.display()));
    for (name, setting) in [
        ("interpolated", "determinant = \"interpolated\""),
        ("uniform", "route = \"uniform\""),
    ] {
        let config = directory.join(format!("{name}.toml"));
        let orbit = directory.join(format!("{name}.con"));
        std::fs::write(&config, format!("{setting}\n{text}")).expect("write config");
        let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .arg("orbit")
            .arg(&config)
            .arg("--orbit-file")
            .arg(&orbit)
            .output()
            .expect("run spectral-instanton");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{name}: {stderr}");
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).expect("report");
        let text = std::fs::read_to_string(&orbit).expect("orbit file");
        let first = ConFrameIterator::new(&text)
            .next()
            .expect("frame")
            .expect("CON frame");
        let record = &first.header.metadata["spectral_orbit"];
        assert_eq!(
            record["action_over_hbar"], report["results"][0]["components"]["action"],
            "{name}"
        );
        assert!(record["residual"]["value"].as_f64().expect("residual") < 1e-6);
    }
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

#[cfg(unix)]
#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn a_link_to_the_new_report_does_not_replace_it() {
    let directory = temporary_directory("spectral-instanton-new-report");
    std::os::unix::fs::symlink("report.json", directory.join("orbit.con")).expect("link");
    let shipped = manifest().join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml"))
        .expect("read config")
        .replace("\"../", &format!("\"{}/../", shipped.display()));
    let run = |temperature: &str| {
        let _ = std::fs::remove_file(directory.join("report.json"));
        std::fs::write(
            directory.join("cbe.toml"),
            text.replace("[300.0]", &format!("[{temperature}]")),
        )
        .expect("write config");
        Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
            .current_dir(&directory)
            .args(["orbit", "cbe.toml"])
            .args(["--output", "report.json", "--orbit-file", "orbit.con"])
            .output()
            .expect("run spectral-instanton")
    };
    let output = run("300.0");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("different paths"), "{stderr}");
    let report = std::fs::read(directory.join("report.json")).expect("report");
    let report: serde_json::Value = serde_json::from_slice(&report).expect("JSON");
    assert_eq!(report["results"][0]["status"], "ok");

    // Above the crossover there is no orbit to write, so only the refusal counts.
    assert_eq!(run("2000.0").status.code(), Some(3));
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
}

const HARTREE_EV: f64 = 27.211_386_245_988;
const KB: f64 = 3.166_811_563_455_6e-6;
const BOHR: f64 = 0.529_177_210_903;

fn number(frame: &ConFrame, key: &str) -> f64 {
    frame
        .header
        .metadata
        .get(key)
        .and_then(|v| v.as_f64())
        .expect("number")
}

/// The report of `orbit` and the frames of its orbit file, for H + CH4 at `temperature`.
fn h_ch4_orbit(temperature: &str) -> (serde_json::Value, Vec<ConFrame>) {
    let directory = temporary_directory(&format!("spectral-instanton-orbit-cbe-{temperature}"));
    let config = directory.join("cbe.toml");
    let shipped = manifest().join("examples/config");
    let text = std::fs::read_to_string(shipped.join("h-ch4-cbe.toml"))
        .expect("read config")
        .replace("[300.0]", &format!("[{temperature}]"))
        .replace("\"../", &format!("\"{}/../", shipped.display()));
    std::fs::write(&config, text).expect("write config");
    let path = directory.join("orbit.con");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("orbit")
        .arg(&config)
        .arg("--orbit-file")
        .arg(&path)
        .output()
        .expect("run spectral-instanton");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report = serde_json::from_slice(&output.stdout).expect("report");
    let text = std::fs::read_to_string(&path).expect("orbit file");
    let frames = ConFrameIterator::new(&text)
        .map(|frame| frame.expect("CON frame"))
        .collect();
    std::fs::remove_dir_all(directory).expect("remove temporary directory");
    (report, frames)
}

/// The action from the energies and positions of the file, which is all that a reader has.
fn action_of(frames: &[ConFrame]) -> f64 {
    let record = &frames[0].header.metadata["spectral_orbit"];
    let reference = record["reference_energy_eV"].as_f64().expect("reference");
    let cosines = record["cosines"].as_u64().expect("cosines") as usize;
    let beta = 1.0 / (KB * number(&frames[0], "temperature_K"));
    let panels = frames.len() - 1;
    let weight = |node: usize| {
        if node == 0 || node == panels {
            0.5 / panels as f64
        } else {
            1.0 / panels as f64
        }
    };
    let mut action = 0.0;
    for (node, frame) in frames.iter().enumerate() {
        action += beta * weight(node) * (number(frame, "energy") - reference) / HARTREE_EV;
    }
    for k in 1..cosines {
        for atom in 0..frames[0].atom_data.len() {
            for axis in 0..3 {
                let c: f64 = frames
                    .iter()
                    .enumerate()
                    .map(|(node, frame)| {
                        let phase = std::f64::consts::PI * (k * node) as f64 / panels as f64;
                        2.0 * weight(node) * frame.positions.as_f64_row(atom)[axis] * phase.cos()
                    })
                    .sum();
                let mass = frames[0].masses.get_f64(atom) * AMU;
                let speed = std::f64::consts::PI * k as f64 * c / BOHR;
                action += mass * speed * speed / beta;
            }
        }
    }
    action
}

/// Largest distance of the moving hydrogen from the line between the carbon and the
/// incoming hydrogen, in ångström.
fn largest_bend(frames: &[ConFrame]) -> f64 {
    let at = |frame: &ConFrame, id: u64| {
        let atom = frame
            .atom_data
            .iter()
            .position(|atom| atom.atom_id == id)
            .expect("atom");
        frame.positions.as_f64_row(atom)
    };
    frames
        .iter()
        .map(|frame| {
            let (moving, donor, acceptor) = (at(frame, 0), at(frame, 1), at(frame, 5));
            let axis: Vec<f64> = (0..3).map(|a| acceptor[a] - donor[a]).collect();
            let bond: Vec<f64> = (0..3).map(|a| moving[a] - donor[a]).collect();
            let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f64>();
            let along = dot(&bond, &axis);
            (dot(&bond, &bond) - along * along / dot(&axis, &axis))
                .max(0.0)
                .sqrt()
        })
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn h_ch4_cbe_orbit_file_gives_the_printed_action() {
    let (report, frames) = h_ch4_orbit("300.0");
    let printed = report["results"][0]["components"]["action"]
        .as_f64()
        .expect("action");
    let action = action_of(&frames);
    assert!(
        (action - printed).abs() < 1.0e-6,
        "the file gives {action}, the report {printed}"
    );
    assert!(largest_bend(&frames) < 1.0e-6);
}

#[test]
#[ignore = "requires the real CBE shared library and runs the real H + CH4 system"]
fn h_ch4_below_the_split_writes_the_bent_orbit() {
    let (report, frames) = h_ch4_orbit("50.0");
    let row = &report["results"][0];
    assert_eq!(row["formula"], "bend-integrated");
    assert_eq!(row["bend"]["gaussian"]["orbit"], "one-bent-orbit");
    let written = frames[0].header.metadata["spectral_orbit"]["action_over_hbar"]
        .as_f64()
        .expect("action");
    let action = action_of(&frames);
    assert!(
        (action - written).abs() < 1.0e-6,
        "the file gives {action}, the solver {written}"
    );
    let bend = largest_bend(&frames);
    assert!((bend - 0.283).abs() < 0.01, "{bend}");
}
