//! Integration and unit tests for the periodic crystal DFT setup.
//!
//! Unit tests check `CrystalLayout` minimum-image unwrapping across
//! multi-frame inputs, atomic masses from the `.con` files, Hessian-free
//! `GpCurvaturePes` active curvature probing on gpridge C ABI 1.27 or later, and
//! `verified_hill_ratio`. The full serial DFT run is marked `#[ignore]`.

use std::path::PathBuf;
#[cfg(feature = "gpridge")]
use std::path::Path;
use std::process::Command;

#[cfg(feature = "gpridge")]
use spectral_instanton::dft::{active_curvature_refine, learn_curvature_along_orbit, OrbitCurvature};
use spectral_instanton::dft::{
    verified_hill_ratio, CrystalFrame, CrystalLayout, HillVerifyOrbit, AMU_TO_AU, BOHR_PER_ANGSTROM,
};
#[cfg(feature = "gpridge")]
use spectral_instanton::{GpAtomsSpec, GpCurvaturePes, HillPolicy, Pes, PesDeriv, Phase, SiError};
use spectral_instanton::{
    coupled_masses, solved_coupled_orbit, CallCounter, CoupledWell, ExternalMotion, KB_DEFAULT,
};

struct CrystalFixture {
    box_a: [f64; 3],
    angles_deg: [f64; 3],
    symbols: Vec<String>,
    positions_a: Vec<f64>,
    fixed: Vec<bool>,
    masses_amu: Vec<f64>,
    atomic_nrs: Vec<i32>,
}

fn read_fixture(path: &std::path::Path) -> CrystalFixture {
    let text = std::fs::read_to_string(path).expect("read .con");
    let mut frames = readcon_core::iterators::ConFrameIterator::new(&text);
    let frame = frames.next().expect("fixture frame").expect("valid CON");
    assert!(frames.next().is_none(), "expected a single crystal frame");
    let symbols: Vec<String> = frame
        .atom_data
        .iter()
        .map(|atom| atom.symbol.to_string())
        .collect();
    let atomic_nrs = symbols
        .iter()
        .map(|symbol| {
            i32::try_from(readcon_core::helpers::symbol_to_atomic_number(symbol))
                .expect("atomic number fits i32")
        })
        .collect();
    let fixed = frame
        .atom_data
        .iter()
        .map(|atom| {
            let mask = atom.fixed();
            assert_eq!(
                mask, [mask[0]; 3],
                "crystal fixture requires whole-atom constraints"
            );
            mask[0]
        })
        .collect();
    let mut positions_a = Vec::with_capacity(3 * frame.atom_data.len());
    for atom in 0..frame.atom_data.len() {
        positions_a.extend_from_slice(&frame.positions.as_f64_row(atom));
    }
    let masses_amu = (0..frame.atom_data.len())
        .map(|atom| frame.masses.get_f64(atom))
        .collect();
    CrystalFixture {
        box_a: frame.header.boxl,
        angles_deg: frame.header.angles,
        symbols,
        positions_a,
        fixed,
        masses_amu,
        atomic_nrs,
    }
}

#[test]
fn ta_h_crystal_unwraps_nearest_ta_across_pbc() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let ts = read_fixture(&root.join("testdata/ta_h/ts.con"));
    let td1 = read_fixture(&root.join("testdata/ta_h/td1.con"));
    let td2 = read_fixture(&root.join("testdata/ta_h/td2.con"));

    let ts_frame = CrystalFrame {
        box_a: ts.box_a,
        angles_deg: ts.angles_deg,
        symbols: &ts.symbols,
        fixed: &ts.fixed,
        masses_amu: &ts.masses_amu,
        atomic_nrs: &ts.atomic_nrs,
        positions_a: &ts.positions_a,
    };
    let companions = [
        CrystalFrame {
            box_a: td1.box_a,
            angles_deg: td1.angles_deg,
            symbols: &td1.symbols,
            fixed: &td1.fixed,
            masses_amu: &td1.masses_amu,
            atomic_nrs: &td1.atomic_nrs,
            positions_a: &td1.positions_a,
        },
        CrystalFrame {
            box_a: td2.box_a,
            angles_deg: td2.angles_deg,
            symbols: &td2.symbols,
            fixed: &td2.fixed,
            masses_amu: &td2.masses_amu,
            atomic_nrs: &td2.atomic_nrs,
            positions_a: &td2.positions_a,
        },
    ];
    let layout = CrystalLayout::from_frames(ts_frame, &companions, None).expect("crystal layout");
    assert_eq!(layout.n_atoms, 17);
    assert_eq!(layout.mobile_atoms.len(), 6);
    assert_eq!(layout.n_mobile_dof(), 18);
    assert_eq!(layout.anchor_atom, 16);
    assert_eq!(layout.gp_anchor_atoms.len(), 11);

    let layout_two_shells =
        CrystalLayout::from_frames(ts_frame, &companions, Some(2)).expect("2-shell layout");
    assert_eq!(layout_two_shells.gp_anchor_atoms.len(), 5);

    let expected_ta = 180.94788 * AMU_TO_AU;
    let expected_h = 1.00782503 * AMU_TO_AU;
    for m in &layout.masses_au[..15] {
        assert!((*m - expected_ta).abs() <= 16.0 * f64::EPSILON * expected_ta);
    }
    for m in &layout.masses_au[15..] {
        assert!((*m - expected_h).abs() <= 16.0 * f64::EPSILON * expected_h);
    }

    let x_ts = layout
        .mobile_bohr(&ts.positions_a, &ts.positions_a)
        .expect("ts bohr");
    let x_td1 = layout
        .mobile_bohr(&td1.positions_a, &ts.positions_a)
        .expect("td1 bohr");
    let h_bohr = &x_ts[15..18];
    let half_box_bohr = 0.5 * ts.box_a[0] * BOHR_PER_ANGSTROM;
    for ta in 0..5 {
        let mut r2 = 0.0;
        for k in 0..3 {
            let d = x_ts[3 * ta + k] - h_bohr[k];
            r2 += d * d;
        }
        assert!(
            r2.sqrt() < half_box_bohr,
            "mobile Ta {ta} distance {} exceeds half box {half_box_bohr}",
            r2.sqrt()
        );
    }
    let mut hop2 = 0.0;
    for k in 0..3 {
        let d = x_ts[15 + k] - x_td1[15 + k];
        hop2 += d * d;
    }
    let hop_half_a = hop2.sqrt() / BOHR_PER_ANGSTROM;
    assert!(
        hop_half_a > 0.4 && hop_half_a < 0.8,
        "half-hop {hop_half_a} A"
    );
}

#[cfg(feature = "gpridge")]
struct Harmonic3DSaddle;

#[cfg(feature = "gpridge")]
impl Pes for Harmonic3DSaddle {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        let k = [-0.04_f64, 0.08, 0.10];
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = if deriv >= 1 {
            Some(Vec::with_capacity(n_geom * n_dof))
        } else {
            None
        };
        for i in 0..n_geom {
            let x = &xs[i * n_dof..(i + 1) * n_dof];
            let e = 0.5 * (k[0] * x[0] * x[0] + k[1] * x[1] * x[1] + k[2] * x[2] * x[2]);
            energy.push(e);
            if let Some(ref mut g) = gradient {
                for a in 0..3 {
                    g.push(k[a] * x[a]);
                }
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian: None,
        }
    }
}

/// The learned surface of one atom at that saddle, alone or in the middle of a regular
/// tetrahedron `held` of held atoms.
#[cfg(feature = "gpridge")]
fn saddle_between(held: &[f64]) -> GpCurvaturePes<Harmonic3DSaddle> {
    let atoms = 1 + held.len() / 3;
    let spec = GpAtomsSpec {
        atom_types: vec![0; atoms],
        atomic_nrs: vec![1; atoms],
        fixed_tail: held.to_vec(),
    };
    let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let mut pes = GpCurvaturePes::without_saddle_hessian(
        Harmonic3DSaddle,
        Path::new(&capi),
        &[0.0; 3],
        0.0,
        &spec,
        HillPolicy::Gp,
        |cfg| {
            cfg.sigma2 = 1e-10;
            cfg.jitter_sigma2 = 1e-12;
        },
    )
    .expect("gpridge without_saddle_hessian");
    // Held atoms at `h`, which add up to zero: pulls of `-g.h / 4 a^2` along the distances
    // to them add up to `-g`.
    let around = held.to_vec();
    pes.set_full_gradient_hook(move |oracle, x| {
        let mut full = oracle.evaluate(x, 1, 3, 1).gradient.expect("a gradient");
        let norm = around.iter().map(|h| h * h).sum::<f64>() / 3.0;
        for h in around.chunks_exact(3) {
            let pull = -(0..3).map(|a| full[a] * h[a]).sum::<f64>() / norm;
            full.extend((0..3).map(|a| pull * (h[a] - x[a])));
        }
        Ok(full)
    });
    let init_xs = [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0];
    pes.set_phase(Phase::Orbit);
    let _ = pes.evaluate(&init_xs, 3, 3, 1);
    pes
}

/// The surface is one of distances, so it cannot learn anything about an atom alone.
#[cfg(feature = "gpridge")]
#[test]
#[ignore = "needs GPR_CAPI"]
fn ta_h_active_curvature_refine_refuses_an_atom_without_neighbours() {
    let mut pes = saddle_between(&[]);
    let beta = 1.0 / (KB_DEFAULT * 160.0);
    let refusal =
        active_curvature_refine(&mut pes, &[0.0; 3], &[1822.8885; 3], 0.05, 1e-5, beta, None)
            .expect_err("nothing is known about its curvature");
    assert!(refusal.to_string().contains("no variance"), "{refusal}");
}

#[cfg(feature = "gpridge")]
const TETRAHEDRON: [f64; 12] = [
    -2.8, -2.8, -2.8, 2.8, 2.8, -2.8, 2.8, -2.8, 2.8, -2.8, 2.8, 2.8,
];

/// What is known along a path through that saddle, a little below its crossover.
#[cfg(feature = "gpridge")]
fn known_along_a_path(held: &[f64], noise: f64) -> Result<OrbitCurvature, SiError> {
    let masses = [1822.8885; 3];
    let beta = 1.1 * std::f64::consts::TAU / (0.04_f64 / masses[0]).sqrt();
    let coeff = [0.0, 0.0, 0.0, 0.05, 0.0, 0.0];
    learn_curvature_along_orbit(
        &mut saddle_between(held),
        &HillVerifyOrbit {
            coeff: &coeff,
            correction: &[0.0; 6],
            k_count: 2,
            beta,
            masses: &masses,
            min_nq: 8,
            tol: 1e-4,
            motion: ExternalMotion::None,
        },
        noise,
        0.05,
        &mut CallCounter::default(),
    )
}

#[cfg(feature = "gpridge")]
#[test]
#[ignore = "needs GPR_CAPI"]
fn ta_h_a_curvature_beside_the_orbit_that_is_not_known_is_a_refusal() {
    let known = known_along_a_path(&TETRAHEDRON, 1e-4).expect("an error");
    assert!(known.forces > 0, "{known:?}");
    assert!(
        known.deviation <= known.noise + 1e-4 && known.error >= known.deviation + known.noise,
        "{known:?}"
    );

    let alone = known_along_a_path(&[], 1e-4).expect_err("nothing is known");
    assert!(alone.to_string().contains("no variance"), "{alone}");
}

/// The process has noise of its own. No number of forces brings its deviation to nothing.
#[cfg(feature = "gpridge")]
#[test]
#[ignore = "needs GPR_CAPI and ten minutes without optimization"]
fn ta_h_a_curvature_beside_the_orbit_that_stays_open_is_a_refusal() {
    let open = known_along_a_path(&TETRAHEDRON, 0.0).expect_err("never settled");
    assert!(
        matches!(open, SiError::UnsettledCurvature { probes_added, .. } if probes_added > 0),
        "{open}"
    );
}

#[cfg(feature = "gpridge")]
#[test]
#[ignore = "needs GPR_CAPI"]
fn ta_h_active_curvature_refine_probes_with_the_variance_of_the_surface() {
    let x_ts = [0.0, 0.0, 0.0];
    let mut pes = saddle_between(&TETRAHEDRON);
    let masses = [1822.8885; 3];
    let beta = 1.0 / (KB_DEFAULT * 160.0);
    let outcome = active_curvature_refine(&mut pes, &x_ts, &masses, 0.05, 1e-5, beta, Some(1));
    match outcome {
        Ok(done) => {
            assert!(done.settled, "an Ok refinement is settled");
            assert!(
                done.probes_added > 0,
                "expected transverse active probes, got {done:?}"
            );
            assert!(done.passes_run >= 1);
        }
        Err(SiError::UnsettledCurvature {
            probes_added,
            passes_run,
            worst_ratio,
        }) => {
            assert!(
                probes_added > 0,
                "probes={probes_added} ratio={worst_ratio}"
            );
            assert!(passes_run >= 1);
            assert!(worst_ratio.is_finite());
        }
        Err(err) => panic!("active_curvature_refine: {err}"),
    }

    // An impossible negative-mode count cannot settle. That is a typed refusal,
    // not an Ok report with settled == false, and it is not a rate.
    let exhausted = active_curvature_refine(&mut pes, &x_ts, &masses, 0.05, 1e-5, beta, Some(99));
    match exhausted {
        Err(SiError::UnsettledCurvature { passes_run, .. }) => {
            assert!(passes_run >= 1);
        }
        other => panic!("impossible mode target must be refused, got {other:?}"),
    }
}

#[test]
fn ta_h_verified_hill_ratio_accepts_analytic_double_well_instanton() {
    let mut well = CoupledWell::new(1.0);
    let masses = coupled_masses();
    let beta = 1.0 / (KB_DEFAULT * 150.0);
    let inst = solved_coupled_orbit(beta).expect("coupled well orbit");
    let mut counter = CallCounter::default();
    let hill_orbit = HillVerifyOrbit {
        coeff: &inst.coeff,
        correction: &vec![0.0; inst.coeff.len()],
        k_count: inst.k_count,
        beta,
        masses: &masses,
        min_nq: 64,
        tol: 1e-4,
        motion: ExternalMotion::None,
    };
    let verified =
        verified_hill_ratio(&mut well, &hill_orbit, &mut counter).expect("verified_hill_ratio");
    assert_eq!(verified.ratio.n_negative_kept, 1);
    assert!(verified.nodes >= 128);
    assert!(verified.ratio.raw.is_finite());
    assert!(verified.grid_gap.is_finite() && verified.grid_gap <= 1e-4);
    assert!(verified.orbit_response.charge() <= 1e-4);
}

#[test]
#[ignore = "serial GPAW PW91 PAW 250 eV Ta16+H1 diffusion ladder (300 to 100 K)"]
fn ta_h_gpaw_pw91_serial_ladder() {
    let capi = std::env::var("GPR_CAPI").expect("GPR_CAPI");
    let dft_cmd = std::env::var("TAH_DFT_CMD").expect("TAH_DFT_CMD");
    let out = std::env::var("CARGO_TARGET_TMPDIR").expect("CARGO_TARGET_TMPDIR");
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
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
            "con,gpridge",
            "--bin",
            "si-gpridge-cpmd",
            "--",
            "--dft",
            "--dft-cmd",
            &dft_cmd,
            "--capi",
            &capi,
            "--saddle",
            root.join("testdata/ta_h/ts.con").to_str().expect("ts"),
            "--reactant",
            root.join("testdata/ta_h/td1.con").to_str().expect("td1"),
            "--product",
            root.join("testdata/ta_h/td2.con").to_str().expect("td2"),
            "--temperatures",
            "300,250,200,160,140,120,100",
            "--samples",
            "6",
            "--gradient-noise",
            "1.94469e-4",
            "--surrogate-passes",
            "8",
            "--gp-max-iter",
            "400",
            "--out",
            &out,
        ])
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("MKL_NUM_THREADS", "1")
        .env("NUMEXPR_NUM_THREADS", "1")
        .status()
        .expect("spawn si-gpridge-cpmd --dft");
    assert!(status.success(), "si-gpridge-cpmd --dft exited {status}");
}
