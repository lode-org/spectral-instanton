//! Which gpridge libraries `spectral-instanton rate` takes. The surface of each
//! run is a file that does not exist, so a run that names it got past gpridge.

use std::path::{Path, PathBuf};
use std::process::Command;

fn library(folder: &Path, major: u32, minor: u32) -> PathBuf {
    let library = folder.join(format!("gpridge-{major}.{minor}.so"));
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpridge_version.c");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-o"])
        .args([&library, &source])
        .args([format!("-DMAJOR={major}"), format!("-DMINOR={minor}")])
        .status()
        .unwrap();
    assert!(built.success());
    library
}

fn refusal(folder: &Path, pes: &str, table: &str) -> String {
    let config = folder.join("run.toml");
    let system = "name = \"H2\"\ngeometry = \"h2.xyz\"\nmasses_amu = [1.0, 1.0]\nmolecule = true";
    std::fs::write(folder.join("h2.xyz"), "2\n\nH 0 0 0\nH 0 0 1\n").unwrap();
    std::fs::write(
        &config,
        format!("temperatures = [300.0]\n[system]\n{system}\n[pes]\n{pes}\n{table}\n"),
    )
    .unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("rate")
        .arg(&config)
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    String::from_utf8(output.stderr).unwrap()
}

const ENGINE: &str = "kind = \"rgpot\"\nengine = \"none.so\"\nconfig = \"missing-engine.bin\"";

#[test]
fn a_learned_rate_refuses_another_version_before_the_surface() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gpridge-surrogate");
    std::fs::create_dir_all(&folder).unwrap();
    let run = |major, minor| {
        let library = library(&folder, major, minor);
        let table = format!("[surrogate]\nlibrary = {library:?}");
        refusal(&folder, ENGINE, &table)
    };
    for (major, minor) in [(1, 29), (2, 1), (3, 0)] {
        let text = run(major, minor);
        assert!(
            text.contains(&format!("has C ABI {major}.{minor}")),
            "{text}"
        );
        assert!(text.contains("gpridge 2.0.0 to 2.2.0"), "{text}");
        assert!(!text.contains("missing-engine"), "{text}");
    }
    for (major, minor) in [(1, 30), (2, 0)] {
        let text = run(major, minor);
        assert!(text.contains("missing-engine"), "{text}");
    }
}

#[test]
#[cfg(feature = "gpridge")]
fn a_learned_curvature_refuses_another_version_before_the_surface() {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR")).join("gpridge-curvature");
    std::fs::create_dir_all(&folder).unwrap();
    let run = |major, minor| {
        let library = library(&folder, major, minor);
        let pes = format!(
            "kind = \"gpridge\"\ncapi = {library:?}\nsaddle_hessian = \"none.bin\"\n\
             [pes.oracle]\n{ENGINE}"
        );
        refusal(&folder, &pes, "")
    };
    for (major, minor) in [(1, 17), (2, 1), (3, 0)] {
        let text = run(major, minor);
        assert!(
            text.contains(&format!("has C ABI {major}.{minor}")),
            "{text}"
        );
        assert!(text.contains("gpridge 1.0.0 to 2.2.0"), "{text}");
        assert!(!text.contains("missing-engine"), "{text}");
    }
    for (major, minor) in [(1, 18), (1, 30), (2, 0)] {
        let text = run(major, minor);
        assert!(text.contains("missing-engine"), "{text}");
    }
}
