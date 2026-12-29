//! Build script.
//!
//! A default build needs a Rust toolchain and a system LAPACK and BLAS. It
//! runs no compiler other than `rustc` and writes only under `OUT_DIR`.
//! Outside the package it only asks `git` for the commit of the checkout,
//! which is recorded as `unknown` when there is none.
//!
//! The `cbe-surface` feature additionally builds the H + CH4 potential
//! library with `python3` and `gfortran`, into `OUT_DIR`, from the Fortran
//! sources in `cbe-surface/` of this crate.

use std::path::PathBuf;
use std::process::Command;

fn git_path(name: &str) -> Option<PathBuf> {
    let output = Command::new("git")
        .args(["rev-parse", "--git-path", name])
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let path = PathBuf::from(String::from_utf8(output.stdout).ok()?.trim());
    Some(if path.is_absolute() {
        path
    } else {
        std::env::current_dir().ok()?.join(path)
    })
}

/// Record the commit for run provenance. Without `git` or outside a
/// checkout the value is `unknown`; the build does not fail.
fn emit_git_sha() {
    // `.cargo/config.toml` of the repository sets it to the path of the
    // checkout. The files below belong to the checkout that was built last, and
    // Cargo does not look at those of another one with the same target directory.
    println!("cargo:rerun-if-env-changed=SPECTRAL_INSTANTON_CHECKOUT");
    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|sha| sha.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=SPECTRAL_INSTANTON_GIT_SHA={git_sha}");
    if let Some(head) = git_path("HEAD").filter(|path| path.exists()) {
        println!("cargo:rerun-if-changed={}", head.display());
    }
    if let Some(reference) = Command::new("git")
        .args(["symbolic-ref", "-q", "HEAD"])
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|reference| git_path(reference.trim()))
        .and_then(|path| {
            path.ancestors()
                .find(|path| path.exists())
                .map(PathBuf::from)
        })
    {
        // A packed branch has no file of its own. The next commit creates
        // it, which changes the nearest directory above it. A missing path
        // must not be listed: Cargo would then build the crate every time.
        println!("cargo:rerun-if-changed={}", reference.display());
    }
}

/// Build the H + CH4 surface into `OUT_DIR` and tell the crate where it is.
fn build_cbe_surface(out_dir: &std::path::Path) {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let pes = manifest.join("cbe-surface");
    let pot = pes.join("pot");
    let script = pes.join("complex_step.py");
    if !script.is_file() {
        panic!(
            "the cbe-surface feature needs the potential sources at {}",
            pes.display()
        );
    }
    let work = out_dir.join("cbe-complex");
    let library = out_dir.join("libcbe.so");
    for path in [
        script.clone(),
        pes.join("dual_mod.f90"),
        pes.join("tangent_mod.f90"),
        pes.join("cbe_batch.f90"),
        pes.join("cbe_hvp.f90"),
        pes.join("cbe_products.f90"),
        pot.join("ch52008.f"),
        pot.join("utility.f"),
    ] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    let python = std::env::var("PYTHON").unwrap_or_else(|_| "python3".to_string());
    println!("cargo:rerun-if-env-changed=PYTHON");
    let status = Command::new(&python)
        .arg(&script)
        .arg(&pot)
        .arg(&work)
        .arg(&library)
        .status()
        .unwrap_or_else(|error| {
            panic!("the cbe-surface feature needs `{python}` on PATH: {error}")
        });
    if !status.success() {
        panic!("the cbe-surface feature could not build the H + CH4 surface; it needs python3 and gfortran");
    }
    println!(
        "cargo:rustc-env=SPECTRAL_INSTANTON_CBE_BUILT={}",
        library.display()
    );
}

#[cfg(feature = "capnp-wire")]
fn compile_capnp_schemas() {
    println!("cargo:rerun-if-changed=schema/SpectralRate.capnp");
    println!("cargo:rerun-if-changed=schema/SpectralBench.capnp");
    println!("cargo:rerun-if-env-changed=CAPNP");
    println!("cargo:rerun-if-env-changed=EBROOTCAPNPROTO");

    let mut cmd = capnpc::CompilerCommand::new();
    if let Ok(exe) = std::env::var("CAPNP") {
        if !exe.trim().is_empty() {
            cmd.capnp_executable(exe);
        }
    } else if let Ok(eb_root) = std::env::var("EBROOTCAPNPROTO") {
        let candidate = PathBuf::from(eb_root).join("bin/capnp");
        if candidate.is_file() {
            cmd.capnp_executable(candidate);
        }
    } else if let Ok(home) = std::env::var("HOME") {
        let pixi_capnp = PathBuf::from(home).join(".pixi/bin/capnp");
        if pixi_capnp.is_file() {
            // Prefer working pixi capnp on hosts where ~/.local/bin/capnp is broken.
            if Command::new(&pixi_capnp)
                .arg("--version")
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            {
                cmd.capnp_executable(pixi_capnp);
            }
        }
    }
    cmd.src_prefix("schema")
        .import_path("schema")
        .file("schema/SpectralRate.capnp")
        .file("schema/SpectralBench.capnp")
        .run()
        .expect("capnpc failed to compile SpectralRate.capnp / SpectralBench.capnp");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    emit_git_sha();
    println!("cargo:rustc-link-lib=lapack");
    println!("cargo:rustc-link-lib=blas");
    #[cfg(feature = "capnp-wire")]
    compile_capnp_schemas();
    if std::env::var_os("CARGO_FEATURE_CBE_SURFACE").is_some() {
        let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
        build_cbe_surface(&out_dir);
    }
}
