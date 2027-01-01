//! Serial CPMD ladder. Ignored until `Pes::directional` exists for the
//! gpridge surrogate and the engine paths are in the environment.

use std::process::Command;

#[test]
#[ignore = "serial CPMD ladder, six samples, after the gpridge directional exists"]
fn cpmd_ladder_runs_six_serial_samples() {
    let samples = 6usize;
    let engine = std::env::var("CPMD_ENGINE").expect("CPMD_ENGINE");
    let params = std::env::var("CPMD_PARAMS").expect("CPMD_PARAMS");
    let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let saddle = std::env::var("CPMD_SADDLE").expect("CPMD_SADDLE");
    let hessian = std::env::var("CPMD_HESSIAN").expect("CPMD_HESSIAN");
    let temperatures = std::env::var("CPMD_TEMPERATURES").expect("CPMD_TEMPERATURES");
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let out = std::env::var("CARGO_TARGET_TMPDIR").expect("CARGO_TARGET_TMPDIR");
    let status = Command::new("rustup")
        .args([
            "run",
            "1.91.1",
            "cargo",
            "run",
            "--offline",
            "--release",
            "--manifest-path",
            manifest,
            "--features",
            "gpridge",
            "--bin",
            "si-gpridge-cpmd",
            "--",
            "--ladder",
            "--samples",
            &samples.to_string(),
            "--engine",
            &engine,
            "--params",
            &params,
            "--capi",
            &capi,
            "--saddle",
            &saddle,
            "--hessian",
            &hessian,
            "--temperatures",
            &temperatures,
            "--out",
            &out,
        ])
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .status()
        .expect("spawn the CPMD ladder");
    assert!(status.success(), "the CPMD ladder exited {status}");
}
