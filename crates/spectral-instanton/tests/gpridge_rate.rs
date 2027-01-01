//! Programs that call a gpridge library, on surfaces that cost nothing.
#![cfg(all(feature = "gpridge", feature = "con", unix))]

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

fn library() -> PathBuf {
    std::env::var_os("GPR_CAPI")
        .expect("GPR_CAPI names the gpridge library")
        .into()
}

fn directory(name: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&directory).expect("create the directory");
    directory
}

/// ln κ and the bar of two hydrogen atoms at 230 K with a barrier along their bond.
fn bond_rate(place: &Path, name: &str, surface: &str) -> (f64, f64) {
    let config = place.join(format!("{name}.toml"));
    std::fs::write(
        &config,
        format!(
            "temperatures = [230]\ntarget = 1e-2\n[system]\nname = \"bond\"\n\
             geometry = \"bond.xyz\"\nmasses_amu = [1.00794, 1.00794]\nmolecule = true\n{surface}"
        ),
    )
    .expect("write the configuration");
    let output = Command::new(env!("CARGO_BIN_EXE_spectral-instanton"))
        .arg("rate")
        .arg(&config)
        .output()
        .expect("run spectral-instanton");
    let errors = String::from_utf8_lossy(&output.stderr);
    let report: Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{name}: {error}: {errors}"));
    let row = &report["results"][0];
    let number = |value: &Value| value.as_f64().unwrap_or_else(|| panic!("{name}: {row}"));
    (
        number(&row["ln_kappa"]),
        number(&row["stopping_bar"]["total"]),
    )
}

#[test]
#[ignore = "needs GPR_CAPI"]
fn a_learned_curvature_gives_the_rate_of_the_surface() {
    let place = directory("gpridge-bond");
    let engine = place.join("bond.so");
    let built = Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
        .args(["-shared", "-fPIC", "-O1", "-o"])
        .arg(&engine)
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/rgpot_polynomial_bond.c"))
        .arg("-lm")
        .status()
        .expect("run the C compiler");
    assert!(built.success());
    let (bond, half_curvature) = (4.0, -0.016_35);
    std::fs::write(
        place.join("bond.txt"),
        format!("{bond} 50 0.016 0 {half_curvature} 0 0.0041769140625 0 0 0 0"),
    )
    .expect("write the surface");
    std::fs::write(
        place.join("bond.xyz"),
        format!("2\n\nH 0 0 0\nH 0 0 {}\n", bond * 0.529_177_210_903),
    )
    .expect("write the saddle");
    let mut hessian = [0.0; 36];
    for (row, column, sign) in [(2, 2, 1.0), (2, 5, -1.0), (5, 2, -1.0), (5, 5, 1.0)] {
        hessian[6 * row + column] = sign * 2.0 * half_curvature;
    }
    let bytes: Vec<u8> = hessian.iter().flat_map(|h: &f64| h.to_le_bytes()).collect();
    std::fs::write(place.join("saddle.bin"), bytes).expect("write the Hessian");

    let engine = "kind = \"rgpot\"\nengine = \"bond.so\"\nconfig = \"bond.txt\"\n";
    let (exact, bar) = bond_rate(&place, "exact", &format!("[pes]\n{engine}"));
    let learned = format!(
        "[pes]\nkind = \"gpridge\"\ncapi = {:?}\nsaddle_hessian = \"saddle.bin\"\n\
         hill_true = true\n[pes.oracle]\n{engine}",
        library()
    );
    let (rate, own) = bond_rate(&place, "learned", &learned);
    assert!((rate - exact).abs() <= bar + own, "{rate} and {exact}");
}

/// A moving atom at `x` between four of tantalum that are held, in a cell of 9 angstrom.
fn cell(place: &Path, name: &str, (element, mass): (&str, f64), x: f64) -> PathBuf {
    let file = place.join(name);
    std::fs::write(
        &file,
        format!(
            "{name}\nspectral-instanton\n9.0 9.0 9.0\n90.0 90.0 90.0\n\n\n2\n4 1\n\
             180.94788 {mass}\nTa\nCoordinates of Component 1\n1.5 1.6 1.4 1 0\n\
             4.6 4.5 1.5 1 1\n4.5 1.4 4.6 1 2\n1.4 4.6 4.5 1 3\n\
             {element}\nCoordinates of Component 2\n{x} 3.0 3.0 0 4\n"
        ),
    )
    .expect("write the cell");
    file
}

const HALF: f64 = 0.6;
const HEIGHT: f64 = 0.16;
const STIFF: f64 = 6.0;
const HELD: [[f64; 3]; 4] = [
    [1.5, 1.6, 1.4],
    [4.6, 4.5, 1.5],
    [4.5, 1.4, 4.6],
    [1.4, 4.6, 4.5],
];

/// The pull on the held atoms that goes with `force` on the moving one at `at`. Its place
/// follows from its squared distances to them, so each pull lies along one distance and
/// they add up to `-force`.
fn held_forces(at: [f64; 3], force: [f64; 3]) -> [f64; 12] {
    let minus = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let triple = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        a[0] * (b[1] * c[2] - b[2] * c[1])
            + a[1] * (b[2] * c[0] - b[0] * c[2])
            + a[2] * (b[0] * c[1] - b[1] * c[0])
    };
    let [e, f, g] = [1, 2, 3].map(|atom| minus(HELD[atom], HELD[0]));
    let volume = triple(e, f, g);
    let [p, q, r] = [
        triple(force, f, g) / volume,
        triple(e, force, g) / volume,
        triple(e, f, force) / volume,
    ];
    let mut forces = [0.0; 12];
    for (atom, pull) in [-p - q - r, p, q, r].into_iter().enumerate() {
        for (axis, away) in minus(HELD[atom], at).into_iter().enumerate() {
            forces[3 * atom + axis] = -pull * away;
        }
    }
    forces
}

/// Answer every request with the force of a double well along x.
fn serve(listener: UnixListener) {
    let (mut stream, _) = listener.accept().expect("the program connects");
    let requests = BufReader::new(stream.try_clone().expect("the other half of the socket"));
    for request in requests.lines().map_while(Result::ok) {
        let request: Value = serde_json::from_str(&request).expect("a request");
        if request["positions_a"].is_null() {
            return;
        }
        let [x, y, z] = [12, 13, 14].map(|i| request["positions_a"][i].as_f64().unwrap() - 3.0);
        let s = x / HALF;
        let energy = HEIGHT * (s * s - 1.0).powi(2) + 0.5 * STIFF * (y * y + z * z);
        let along = -4.0 * HEIGHT * s * (s * s - 1.0) / HALF;
        let force = [along, -STIFF * y, -STIFF * z];
        let mut forces = [0.0; 15];
        forces[12..].copy_from_slice(&force);
        forces[..12].copy_from_slice(&held_forces([x, y, z].map(|q| q + 3.0), force));
        let answer = json!({"energy_ev": energy, "forces_ev_a": forces, "wall_s": 0.0});
        writeln!(stream, "{answer}").expect("answer");
    }
}

const TANTALUM: (&str, f64) = ("Ta", 180.94788);
const HYDROGEN: (&str, f64) = ("H", 1.007_825_03);

/// The rows of the ladder on that double well, and the exit status.
fn ladder(name: &str, atom: (&str, f64), temperatures: &str, noise: &str) -> (Value, Option<i32>) {
    samples(1, name, atom, temperatures, noise)
}

fn samples(
    count: usize,
    name: &str,
    atom: (&str, f64),
    temperatures: &str,
    noise: &str,
) -> (Value, Option<i32>) {
    let place = directory(name);
    let socket = place.join("worker.sock");
    let _ = std::fs::remove_file(&socket);
    let listener = UnixListener::bind(&socket).expect("bind the socket");
    std::thread::spawn(move || serve(listener));
    let output = Command::new(env!("CARGO_BIN_EXE_si-gpridge-cpmd"))
        .args(["--dft", "--samples", &count.to_string()])
        .args(["--temperatures", temperatures])
        .args(["--gradient-noise", noise])
        .arg("--capi")
        .arg(library())
        .arg("--dft-sock")
        .arg(&socket)
        .arg("--reactant")
        .arg(cell(&place, "reactant.con", atom, 2.4))
        .arg("--saddle")
        .arg(cell(&place, "saddle.con", atom, 3.0))
        .arg("--product")
        .arg(cell(&place, "product.con", atom, 3.6))
        .arg("--out")
        .arg(&place)
        .output()
        .expect("run si-gpridge-cpmd");
    let errors = String::from_utf8_lossy(&output.stderr);
    let rows =
        serde_json::from_slice(&output.stdout).unwrap_or_else(|error| panic!("{error}: {errors}"));
    (rows, output.status.code())
}

/// Harmonic quantum transition state rate of the double well, as ln(k / s^-1). Its two
/// stiff motions are the same at the saddle and in the well.
fn double_well_ln_k(kelvin: f64) -> f64 {
    const EV: f64 = 1.602_176_634e-19;
    let mass = 180.94788 * 1.660_539_066_60e-27;
    let thermal = 1.380_649e-23 * kelvin;
    let hbar = 1.054_571_817e-34;
    let omega = (8.0 * HEIGHT * EV / (HALF * 1e-10).powi(2) / mass).sqrt();
    let modes = (2.0 * (hbar * omega / (2.0 * thermal)).sinh()).ln();
    (thermal / (std::f64::consts::TAU * hbar)).ln() + modes - HEIGHT * EV / thermal
}

#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_prints_the_rate_of_the_surface_inside_its_bar() {
    for noise in ["1e-7", "1e-5", "1.94469e-4"] {
        let (rows, _) = ladder(
            &format!("gpridge-ladder-{noise}"),
            TANTALUM,
            "1500,600",
            noise,
        );
        assert_eq!(rows.as_array().map(Vec::len), Some(2), "{rows}");
        for row in rows.as_array().unwrap() {
            let number = |key: &str| row[key].as_f64().unwrap_or_else(|| panic!("{key}: {row}"));
            let gap = number("ln_k_s") - double_well_ln_k(number("temperature_K"));
            let bar = number("ln_k_bar");
            assert!(gap.abs() <= bar && bar < 0.3, "gap {gap:e}: {row}");
            // The error of the formula is not in that bar.
            assert_eq!(row["status"], "uncertain", "{row}");
            assert!(!row["warning"].as_str().unwrap().contains("too wide"));
        }
    }
}

/// Instanton rates of hydrogen in this double well from quadrature along its orbit, as
/// ln(k / s^-1). Its crossover temperature is 158.6 K.
const BELOW: [(u32, f64); 6] = [
    (155, 24.328_26),
    (150, 24.059_57),
    (140, 23.645_08),
    (120, 23.272_71),
    (100, 23.456_51),
    (75, 24.463_90),
];

fn assert_holds_the_rate_below(row: &Value) {
    let (_, exact) = BELOW
        .into_iter()
        .find(|(kelvin, _)| row["temperature_K"] == json!(kelvin))
        .expect("a temperature of the table");
    assert_eq!(row["regime"], "instanton", "{row}");
    assert_eq!(row["status"], "uncertain", "{row}");
    let gap = row["ln_k_s"].as_f64().expect("a rate") - exact;
    let bar = row["ln_k_bar"].as_f64().expect("a bar");
    assert!(gap.abs() <= bar, "gap {gap:e}: {row}");
    // The bar has a part from the curvatures along the whole orbit.
    let along = row["orbit_curvature_bar"].as_f64().expect("that part");
    assert!(0.0 < along && along < bar, "{row}");
}

#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_keeps_its_rates_when_a_temperature_is_refused() {
    // From 120 to 100 K the rate rises. The orbit at 20 K is not found.
    let (rows, code) = ladder(
        "gpridge-ladder-below",
        HYDROGEN,
        "140,120,100,20",
        "1.94469e-4",
    );
    let rows = rows.as_array().unwrap();
    assert_eq!((rows.len(), code), (4, Some(0)), "{rows:?}");
    rows[..3].iter().for_each(assert_holds_the_rate_below);
    assert_eq!(rows[3]["status"], "refused", "{rows:?}");
    assert!(rows[3]["ln_k_s"].is_null(), "{rows:?}");
    assert!(!rows[3]["refusal"].as_str().unwrap().is_empty(), "{rows:?}");
}

/// A little below half the crossover temperature the search starts from a very small orbit,
/// right beside the crossover.
#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_has_a_rate_a_little_below_half_the_crossover_temperature() {
    let (rows, code) = ladder("gpridge-ladder-half", HYDROGEN, "75", "1e-5");
    assert_eq!(code, Some(0), "{rows}");
    assert_holds_the_rate_below(&rows[0]);
}

/// A colder temperature comes after the warmer ones and buys its forces then. So it leaves
/// their errors as they are.
#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_gives_a_temperature_the_error_that_it_has_alone() {
    let errors = ["140", "140,20"].map(|temperatures| {
        let name = format!("gpridge-ladder-own-{temperatures}");
        let (rows, _) = ladder(&name, HYDROGEN, temperatures, "1e-5");
        assert_holds_the_rate_below(&rows[0]);
        rows[0]["ln_k_bar"].as_f64().expect("a bar")
    });
    let [alone, beside_a_colder_one] = errors;
    assert!(
        (alone / beside_a_colder_one - 1.0).abs() < 1e-3,
        "{errors:?}"
    );
}

/// The engine of these tests answers one connection, so the second sample cannot start.
#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_keeps_its_rates_when_a_later_sample_cannot_start() {
    let (rows, code) = samples(2, "gpridge-ladder-samples", TANTALUM, "1500,600", "1e-5");
    let rows = rows.as_array().unwrap();
    assert_eq!((rows.len(), code), (4, Some(0)), "{rows:?}");
    for (row, (sample, kelvin)) in rows.iter().zip([(0, 1500), (0, 600), (1, 1500), (1, 600)]) {
        assert_eq!(
            (&row["sample"], &row["temperature_K"]),
            (&json!(sample), &json!(kelvin))
        );
        assert_eq!(row["ln_k_s"].is_f64(), sample == 0, "{row}");
        assert_eq!(row["refusal"].is_string(), sample == 1, "{row}");
    }
}

/// Each orbit adds forces near the saddle and moves its learned curvatures. At 140 K they
/// have moved ln k by 0.26, more than one deviation of the fit and the noise allow.
#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_knows_how_far_an_orbit_can_move_the_saddle() {
    let (rows, _) = ladder(
        "gpridge-ladder-moved",
        HYDROGEN,
        "155,150,140",
        "1.94469e-4",
    );
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 3, "{rows:?}");
    rows.iter().for_each(assert_holds_the_rate_below);
}

#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_without_a_rate_says_so_in_its_exit_status() {
    let (rows, code) = ladder("gpridge-ladder-refused", HYDROGEN, "20", "1.94469e-4");
    assert_eq!(rows[0]["status"], "refused", "{rows}");
    assert_eq!(code, Some(3), "{rows}");
}

#[test]
#[ignore = "needs GPR_CAPI"]
fn the_dft_ladder_prints_the_version_of_the_library() {
    let (rows, _) = ladder("gpridge-ladder", TANTALUM, "10000", "1e-6");

    let (mut major, mut minor) = (0, 0);
    unsafe {
        let library = libloading::Library::new(library()).expect("the library");
        let version: libloading::Symbol<unsafe extern "C" fn(*mut i32, *mut i32)> =
            library.get(b"gpr_abi_version\0").expect("its version");
        version(&mut major, &mut minor);
    }
    assert_eq!(
        rows[0]["gpridge_abi"],
        json!(format!("{major}.{minor}")),
        "{rows}"
    );
}
