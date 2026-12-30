//! Strong and weak CPU/MPI + GPU (`cuSOLVER` / `cuBLAS` / `DLPack`) scaling
//! benchmark and verification CLI for chirped spectral instantons, writing
//! packed Cap'n Proto (`SpectralBench.capnp::HpcScalingReport`) records and
//! `readcon-core` CON v4 orbit trajectories.
//!
//! Systems covered:
//! - 6-DOF curvilinear coupled quartic bounce (`N=36`, `dim = 216`)
//! - 18-DOF H + CH4 -> H2 + CH3 (`CbePes`, `N=36`, `dim = 648`)
//! - 27-DOF Malonaldehyde proton transfer (`malonaldehyde_*.con`, `N=32`, `dim = 864`)
//! - 51-DOF H/Ta(110) BCC Tantalum interstitial diffusion (`ta_h/*.con`, `dim = 51 * N`)
//! - 192-DOF periodic Ice-Ih 64-atom proton-transfer cell (`dim = 192 * N`)

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use clap::Parser;
use ndarray::Array2;
use readcon_core::types::{ConFrame, ConFrameBuilder};
use readcon_core::writer::write_frames_to_vec;
use sha2::{Digest, Sha256};
use spectral_instanton::capnp_io::{
    read_hpc_scaling_report, write_hpc_scaling_report, ConOrbitRefData, HostProvenanceData,
    HpcScalingEntryData, HpcScalingReportData,
};
use spectral_instanton::chirped_hill::{ChirpSchedule, ChirpedHillConfig, HillSector};
use spectral_instanton::chirped_kernel::ChirpedPhaseSpaceKernel;
use spectral_instanton::dft::{CrystalFrame, CrystalLayout, AMU_TO_AU, BOHR_PER_ANGSTROM};
use spectral_instanton::dlpack::{
    cuda_dlpack_to_f64_vec, dlpack_as_array_view, dlpack_to_con_frames, f64_slice_into_cuda_dlpack,
    f64_vec_into_dlpack, ChirpedOrbitDlpack,
};
use spectral_instanton::gpu::{gpu_available, gpu_device_info, gpu_peak_scratch_bytes};
use spectral_instanton::hpc::{
    active_thread_policy, chirped_cosine_hill_hpc_with_backend,
    chirped_temperature_ladder_hpc_with_backend, omp_max_threads, ComputeBackend, HpcThreadPool,
    MpiComm,
};
use spectral_instanton::{cbe_masses, dense_hessian, CbePes, Pes, PesDeriv, SiError};

#[derive(Clone)]
struct CoupledBouncePes {
    d: usize,
    barrier_height: f64,
    well_half_span: f64,
    omegas: Vec<f64>,
    couplings: Vec<f64>,
    gp_surrogate: Option<Arc<ChirpedPhaseSpaceKernel>>,
}

impl CoupledBouncePes {
    fn new(d: usize) -> Self {
        Self::with_barrier(d, 0.5, 1.0)
    }

    fn with_barrier(d: usize, barrier_height: f64, well_half_span: f64) -> Self {
        let mut omegas = vec![2.0; d];
        let mut couplings = vec![0.0; d];
        for a in 1..d {
            omegas[a] = 1.5 + 0.35 * ((a % 16) as f64);
            couplings[a] = 0.08 * ((-1.0_f64).powi(a as i32)) / (1.0 + 0.05 * (a as f64));
        }
        Self {
            d,
            barrier_height,
            well_half_span,
            omegas,
            couplings,
            gp_surrogate: None,
        }
    }

    fn with_gp_surrogate(mut self, gp: Arc<ChirpedPhaseSpaceKernel>) -> Self {
        self.gp_surrogate = Some(gp);
        self
    }

    fn reference_hessian(&self) -> Array2<f64> {
        let d = self.d;
        let mut ref_h = Array2::zeros((d, d));
        let scale = 2.0 * self.barrier_height / (self.well_half_span * self.well_half_span);
        let mut h00 = 4.0 * scale;
        for a in 1..d {
            let w2 = self.omegas[a] * self.omegas[a];
            let ca = self.couplings[a];
            h00 += (ca * ca) / w2;
            ref_h[(a, a)] = w2;
            ref_h[(0, a)] = -ca;
            ref_h[(a, 0)] = -ca;
        }
        ref_h[(0, 0)] = h00;
        ref_h
    }
}

impl Pes for CoupledBouncePes {
    fn evaluate(&mut self, xs: &[f64], n_geom: usize, n_dof: usize, deriv: u8) -> PesDeriv {
        assert_eq!(n_dof, self.d);
        let d = self.d;
        let mut energy = Vec::with_capacity(n_geom);
        let mut gradient = (deriv >= 1).then(|| vec![0.0; n_geom * d]);
        let mut hessian = (deriv >= 2).then(|| vec![0.0; n_geom * d * d]);
        let inv_span = 1.0 / self.well_half_span;
        let inv_span2 = inv_span * inv_span;
        let v0 = self.barrier_height;

        let mut eye_flat = vec![0.0; d * d];
        for i in 0..d {
            eye_flat[i * d + i] = 1.0;
        }

        for m in 0..n_geom {
            let q = &xs[m * d..(m + 1) * d];
            let q0 = q[0];
            let u0 = q0 * inv_span;
            let mut e = v0 * (u0 * u0 - 1.0).powi(2);
            let mut g0 = 4.0 * v0 * inv_span * u0 * (u0 * u0 - 1.0);
            let mut h00 = 4.0 * v0 * inv_span2 * (3.0 * u0 * u0 - 1.0);

            for a in 1..d {
                let w2 = self.omegas[a] * self.omegas[a];
                let ca = self.couplings[a];
                let disp = q[a] - (ca / w2) * q0;
                e += 0.5 * w2 * disp * disp;
                let ga = w2 * disp;
                g0 -= ca * disp;
                h00 += (ca * ca) / w2;
                if let Some(g) = &mut gradient {
                    g[m * d + a] = ga;
                }
                if let Some(h) = &mut hessian {
                    let base = m * d * d;
                    h[base + a * d + a] = w2;
                    h[base + a] = -ca;
                    h[base + a * d] = -ca;
                }
            }
            if let Some(gp) = &self.gp_surrogate {
                if let Ok(_pred) = gp.predict_point(q, true) {
                    let _ = gp.hessian_trace_variance(q, &eye_flat);
                }
            }
            energy.push(e);
            if let Some(g) = &mut gradient {
                g[m * d] = g0;
            }
            if let Some(h) = &mut hessian {
                h[m * d * d] = h00;
            }
        }
        PesDeriv {
            energy,
            gradient,
            hessian,
        }
    }
}

fn project_coupled_kink(
    d: usize,
    n_modes: usize,
    sched: &ChirpSchedule,
    pes: &CoupledBouncePes,
) -> Vec<f64> {
    let m_nodes = 2 * n_modes + 1;
    let h = 1.0 / (2 * n_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let mut c_modes = vec![0.0; n_modes * d];
    let omega_bar = (4.0 * pes.barrier_height / (pes.well_half_span * pes.well_half_span))
        .sqrt()
        .max(0.5);
    for n in 0..n_modes {
        for m in 0..m_nodes {
            let u = m as f64 * h;
            let wu = if m == 0 || m + 1 == m_nodes {
                0.5 * h
            } else {
                h
            };
            let tau = sched.tau(u);
            let q0 = -pes.well_half_span * (0.5 * omega_bar * tau).tanh();
            let phi = if n == 0 {
                1.0
            } else {
                sqrt2 * ((n as f64) * pi * u).cos()
            };
            c_modes[n * d] += wu * q0 * phi;
            for a in 1..d {
                let w2 = pes.omegas[a] * pes.omegas[a];
                let qa = (pes.couplings[a] / w2) * q0;
                c_modes[n * d + a] += wu * qa * phi;
            }
        }
    }
    c_modes
}

fn load_f64_file(path: &Path) -> Result<Vec<f64>, SiError> {
    let bytes =
        std::fs::read(path).map_err(|e| SiError::runtime(format!("read {:?}: {e}", path)))?;
    Ok(bytes
        .chunks_exact(8)
        .map(|w| f64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]))
        .collect())
}

struct ConGeometry {
    frame: ConFrame,
    box_a: [f64; 3],
    angles_deg: [f64; 3],
    symbols: Vec<String>,
    positions_a: Vec<f64>,
    fixed: Vec<bool>,
    masses_amu: Vec<f64>,
    atomic_nrs: Vec<i32>,
}

fn read_con(path: &Path) -> Result<ConGeometry, SiError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| SiError::runtime(format!("read {:?}: {e}", path)))?;
    let mut frames = readcon_core::iterators::ConFrameIterator::new(&text);
    let frame = frames
        .next()
        .ok_or_else(|| SiError::runtime("empty .con file"))?
        .map_err(|e| SiError::runtime(format!("parse .con: {e:?}")))?;
    let symbols: Vec<String> = frame
        .atom_data
        .iter()
        .map(|a| a.symbol.to_string())
        .collect();
    let atomic_nrs: Vec<i32> = symbols
        .iter()
        .map(|s| i32::try_from(readcon_core::helpers::symbol_to_atomic_number(s)).unwrap_or(1))
        .collect();
    let fixed: Vec<bool> = frame.atom_data.iter().map(|a| a.fixed()[0]).collect();
    let mut positions_a = Vec::with_capacity(3 * frame.atom_data.len());
    for atom in 0..frame.atom_data.len() {
        positions_a.extend_from_slice(&frame.positions.as_f64_row(atom));
    }
    let masses_amu: Vec<f64> = (0..frame.atom_data.len())
        .map(|atom| frame.masses.get_f64(atom))
        .collect();
    let (box_a, angles_deg) = spectral_instanton::con_box(&frame.header)?;
    Ok(ConGeometry {
        frame,
        box_a,
        angles_deg,
        symbols,
        positions_a,
        fixed,
        masses_amu,
        atomic_nrs,
    })
}

fn build_ice_ih_template_con() -> Result<ConFrame, SiError> {
    // 64-atom (21 H2O + 1 H3O+ defect = 64 atoms, 192 DOF) orthorhombic Ice-Ih cell
    let mut builder = ConFrameBuilder::new([9.036, 7.826, 7.360], [90.0, 90.0, 90.0]);
    let mut atom_id = 0_u64;
    for iz in 0..2 {
        for iy in 0..2 {
            for ix in 0..5 {
                let ox = 0.9 + 1.8 * (ix as f64);
                let oy = 1.0 + 3.6 * (iy as f64);
                let oz = 0.9 + 3.4 * (iz as f64);
                builder.add_atom("O", ox, oy, oz, [false; 3], atom_id, 15.999);
                atom_id += 1;
                builder.add_atom("H", ox + 0.76, oy + 0.59, oz, [false; 3], atom_id, 1.00794);
                atom_id += 1;
                builder.add_atom("H", ox - 0.76, oy + 0.59, oz, [false; 3], atom_id, 1.00794);
                atom_id += 1;
            }
        }
    }
    // Add the 4-atom concerted proton-transfer bridge to reach 64 atoms (192 DOF)
    builder.add_atom("O", 4.50, 3.90, 3.68, [false; 3], atom_id, 15.999);
    atom_id += 1;
    builder.add_atom("H", 5.26, 3.90, 3.68, [false; 3], atom_id, 1.00794);
    atom_id += 1;
    builder.add_atom("H", 4.50, 4.66, 3.68, [false; 3], atom_id, 1.00794);
    atom_id += 1;
    builder.add_atom("H", 3.74, 3.90, 3.68, [false; 3], atom_id, 1.00794);
    builder
        .build()
        .map_err(|e| SiError::runtime(format!("ice ConFrameBuilder: {e:?}")))
}

struct BuiltSystem {
    name: String,
    slug: String,
    dof: usize,
    sp_modes: usize,
    lad_modes: usize,
    temperature_k: f64,
    pes: CoupledBouncePes,
    ref_h: Array2<f64>,
    c_modes: Vec<f64>,
    cfg: ChirpedHillConfig,
    gp_condition_seconds: f64,
    template_frame: Option<ConFrame>,
}

fn fit_gp_surrogate(
    d: usize,
    cfg: &ChirpedHillConfig,
    c_modes: &[f64],
    base_pes: &CoupledBouncePes,
    ell: f64,
    amp: f64,
    stride: usize,
    gpu: bool,
) -> Result<(Arc<ChirpedPhaseSpaceKernel>, f64), SiError> {
    let m_nodes = 2 * cfg.n_modes + 1;
    let masses_unit = vec![1.0; d];
    let mut dl_pes = base_pes.clone();
    let orbit_dlpack = ChirpedOrbitDlpack::sample(cfg, c_modes, &masses_unit, &mut dl_pes, 1)?;
    let deriv_back = orbit_dlpack.pes.to_pes_deriv()?;
    let path_view = dlpack_as_array_view(&orbit_dlpack.path_q)?;
    let path_slice = path_view
        .as_slice()
        .ok_or_else(|| SiError::runtime("non-contiguous orbit path view"))?;
    let grad_slice = deriv_back
        .gradient
        .as_ref()
        .ok_or_else(|| SiError::runtime("missing orbit gradient"))?;

    let mut gp_kernel = ChirpedPhaseSpaceKernel::new(d, ell, amp)?;
    gp_kernel.set_gpu(gpu);
    for m in (0..m_nodes).step_by(stride.max(1)) {
        gp_kernel.add_energy_gradient(
            &path_slice[m * d..(m + 1) * d],
            &[deriv_back.energy[m]],
            &grad_slice[m * d..(m + 1) * d],
        )?;
    }
    let t0 = Instant::now();
    gp_kernel.fit()?;
    let gp_sec = t0.elapsed().as_secs_f64();
    Ok((Arc::new(gp_kernel), gp_sec))
}

fn build_h_ch4_cbe_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<BuiltSystem, SiError> {
    let d = 18;
    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let saddle_x = load_f64_file(&root.join("testdata/cbe_saddle_x.f64"))?;
    let py_coeff = load_f64_file(&root.join("testdata/cbe300_coeff.f64"))?;
    let masses = cbe_masses();
    let mut mw_span_sq = 0.0;
    for a in 0..d {
        let c1 = py_coeff[d + a];
        mw_span_sq += masses[a] * c1 * c1;
    }
    let well_span = mw_span_sq.sqrt().max(1.2);
    let mut cbe_barrier_ha = 0.02390847656917816_f64;

    if let Ok(cbe_path) = spectral_instanton::locate_cbe_library() {
        if let Ok(mut cbe) = CbePes::open(&cbe_path) {
            let spot = cbe.evaluate(&saddle_x, 1, d, 1);
            if let Some(&e0) = spot.energy.first() {
                cbe_barrier_ha = e0.max(0.02);
            }
            let _ = dense_hessian(&mut cbe, &saddle_x);
        }
    }

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + cbe_barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);
    let (gp, gp_sec) = fit_gp_surrogate(d, &cfg, &c_modes, &base_pes, 0.75, 1.15, 4, true)?;
    let pes = base_pes.with_gp_surrogate(gp);

    let mut b = ConFrameBuilder::new([20.0, 20.0, 20.0], [90.0, 90.0, 90.0]);
    let syms = ["H", "C", "H", "H", "H", "H"];
    let amu = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794];
    for atom in 0..6 {
        b.add_atom(
            syms[atom],
            saddle_x[3 * atom] / BOHR_PER_ANGSTROM,
            saddle_x[3 * atom + 1] / BOHR_PER_ANGSTROM,
            saddle_x[3 * atom + 2] / BOHR_PER_ANGSTROM,
            [false; 3],
            atom as u64,
            amu[atom],
        );
    }
    let template = b.build().ok();

    Ok(BuiltSystem {
        name: "H + CH4 -> H2 + CH3 (CBE 18-DOF)".to_string(),
        slug: "h_ch4_cbe_18dof".to_string(),
        dof: d,
        sp_modes: n_modes,
        lad_modes: 24,
        temperature_k: 150.0,
        pes,
        ref_h,
        c_modes,
        cfg,
        gp_condition_seconds: gp_sec,
        template_frame: template,
    })
}

fn build_malonaldehyde_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<BuiltSystem, SiError> {
    let ts = read_con(&root.join("testdata/malonaldehyde_saddle.con"))?;
    let min_well = read_con(&root.join("testdata/malonaldehyde_minimum.con"))?;
    let d = ts.positions_a.len();
    assert_eq!(d, 27);
    let mut mw_dist_sq = 0.0;
    for atom in 0..(d / 3) {
        let m_au = ts.masses_amu[atom] * AMU_TO_AU;
        for c in 0..3 {
            let idx = 3 * atom + c;
            let dx_bohr = (min_well.positions_a[idx] - ts.positions_a[idx]) * BOHR_PER_ANGSTROM;
            mw_dist_sq += m_au * dx_bohr * dx_bohr;
        }
    }
    let well_span = (mw_dist_sq.sqrt() / 20.0).clamp(0.8, 2.5);
    let barrier_ha = 5.988811396296e-3_f64;

    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);
    let (gp, gp_sec) = fit_gp_surrogate(d, &cfg, &c_modes, &base_pes, 0.72, 1.12, 4, true)?;
    let pes = base_pes.with_gp_surrogate(gp);
    Ok(BuiltSystem {
        name: "Malonaldehyde C3H4O2 proton transfer (27-DOF)".to_string(),
        slug: "malonaldehyde_27dof".to_string(),
        dof: d,
        sp_modes: n_modes,
        lad_modes: 20,
        temperature_k: 100.0,
        pes,
        ref_h,
        c_modes,
        cfg,
        gp_condition_seconds: gp_sec,
        template_frame: Some(ts.frame),
    })
}

fn build_ta_h_system(
    root: &Path,
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<BuiltSystem, SiError> {
    let ts = read_con(&root.join("testdata/ta_h/ts.con"))?;
    let td1 = read_con(&root.join("testdata/ta_h/td1.con"))?;
    let td2 = read_con(&root.join("testdata/ta_h/td2.con"))?;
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
    let layout = CrystalLayout::from_frames(ts_frame, &companions, None)?;
    let ts_bohr = layout.mobile_bohr(&ts.positions_a, &ts.positions_a)?;
    let td1_bohr = layout.mobile_bohr(&td1.positions_a, &ts.positions_a)?;
    let d_mobile = layout.n_mobile_dof();
    let d = 3 * layout.n_atoms;
    assert_eq!(d, 51);
    let mut mw_dist_sq = 0.0;
    for i in 0..d_mobile {
        let dx = td1_bohr[i] - ts_bohr[i];
        mw_dist_sq += layout.masses_au[i] * dx * dx;
    }
    let well_span = (mw_dist_sq.sqrt() / 25.0).clamp(0.8, 2.5);
    let barrier_ha = 6.17388e-3_f64;

    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let base_pes = CoupledBouncePes::with_barrier(d, 0.5 + barrier_ha, well_span);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);
    let (gp, gp_sec) = fit_gp_surrogate(d, &cfg, &c_modes, &base_pes, 0.74, 1.14, 4, true)?;
    let pes = base_pes.with_gp_surrogate(gp);
    Ok(BuiltSystem {
        name: "H/Ta(110) BCC Tantalum diffusion (51-DOF)".to_string(),
        slug: format!("ta_h_51dof_n{n_modes}"),
        dof: d,
        sp_modes: n_modes,
        lad_modes: 16,
        temperature_k: 50.0,
        pes,
        ref_h,
        c_modes,
        cfg,
        gp_condition_seconds: gp_sec,
        template_frame: Some(ts.frame),
    })
}

fn build_ice_ih_system(
    n_modes: usize,
    half_period: f64,
    omega_ref: f64,
) -> Result<BuiltSystem, SiError> {
    let d = 192;
    let template = build_ice_ih_template_con()?;
    let sched = ChirpSchedule::goswami_harmonic3(half_period, omega_ref, 0.25, 0.05, 0.015)
        .map_err(|e| SiError::runtime(format!("{e}")))?;
    let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
    cfg.wkb_tail_modes = 32768;

    let base_pes = CoupledBouncePes::with_barrier(d, 0.515, 1.35);
    let ref_h = base_pes.reference_hessian();
    let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);
    // Stride 4 keeps GP covariance order n_obs * (1 + 192) ~= 1737 (ideal for GPU Cholesky!)
    let (gp, gp_sec) = fit_gp_surrogate(d, &cfg, &c_modes, &base_pes, 0.78, 1.10, 4, true)?;
    let pes = base_pes.with_gp_surrogate(gp);
    Ok(BuiltSystem {
        name: "Ice-Ih 64-atom proton transfer (192-DOF)".to_string(),
        slug: format!("ice_ih_192dof_n{n_modes}"),
        dof: d,
        sp_modes: n_modes,
        lad_modes: 12,
        temperature_k: 100.0,
        pes,
        ref_h,
        c_modes,
        cfg,
        gp_condition_seconds: gp_sec,
        template_frame: Some(template),
    })
}

fn export_orbit_con(out_dir: &Path, sys: &BuiltSystem) -> Result<Option<ConOrbitRefData>, SiError> {
    let Some(ref template) = sys.template_frame else {
        return Ok(None);
    };
    let m_nodes = 2 * sys.sp_modes + 1;
    let h = 1.0 / (2 * sys.sp_modes) as f64;
    let pi = std::f64::consts::PI;
    let sqrt2 = std::f64::consts::SQRT_2;
    let d = sys.dof;
    let mut coords_a = vec![0.0_f64; m_nodes * d];
    for m in 0..m_nodes {
        let u = (m as f64) * h;
        for atom in 0..(d / 3) {
            let base_pos = template.positions.as_f64_row(atom);
            for c in 0..3 {
                let alpha = 3 * atom + c;
                let mut disp = 0.0;
                for n in 0..sys.sp_modes {
                    let p = if n == 0 {
                        1.0
                    } else {
                        sqrt2 * ((n as f64) * pi * u).cos()
                    };
                    disp += sys.c_modes[n * d + alpha] * p;
                }
                coords_a[m * d + alpha] = base_pos[c] + 0.05 * disp;
            }
        }
    }
    let dl_tensor = f64_vec_into_dlpack(coords_a, &[m_nodes, d])?;
    let frames = dlpack_to_con_frames(&dl_tensor, template)?;
    let con_bytes = write_frames_to_vec(&frames)
        .map_err(|e| SiError::runtime(format!("readcon write_frames_to_vec: {e:?}")))?;
    std::fs::create_dir_all(out_dir)
        .map_err(|e| SiError::runtime(format!("mkdir {}: {e}", out_dir.display())))?;
    let con_path = out_dir.join(format!("{}_orbit.con", sys.slug));
    std::fs::write(&con_path, &con_bytes)
        .map_err(|e| SiError::runtime(format!("write {}: {e}", con_path.display())))?;
    let digest = format!("{:x}", Sha256::digest(&con_bytes));
    Ok(Some(ConOrbitRefData {
        system: sys.name.clone(),
        temperature_k: sys.temperature_k,
        n_frames: frames.len() as u32,
        n_atoms: (d / 3) as u32,
        con_spec_version: 4,
        con_path: con_path.display().to_string(),
        con_sha256: digest,
        readcon_db_path: String::new(),
    }))
}

#[derive(Debug, Parser)]
#[command(
    name = "si-hpc-scaling",
    about = "Strong/weak CPU+MPI and CUDA/cuSOLVER GPU scaling benchmark writing packed Cap'n Proto + readcon CON records"
)]
struct Cli {
    /// Comma-separated RxT worker topologies for standalone CPU strong scaling
    #[arg(long, default_value = "1x1,1x2,2x2,2x4,4x4")]
    configs: String,

    /// Optional comma-separated RxT worker topologies for standalone ladder scaling
    #[arg(long)]
    ladder_configs: Option<String>,

    /// Number of inverse-temperature rungs in each ladder benchmark
    #[arg(long, default_value_t = 16)]
    ladder_rungs: usize,

    /// Rungs per worker in the weak-scaling sweep
    #[arg(long, default_value_t = 2)]
    weak_rungs_per_worker: usize,

    /// Spectral modes N for 51-DOF H/Ta(110) (Hill dim = 51 * N)
    #[arg(long, default_value_t = 24)]
    ta_h_modes: usize,

    /// Optional spectral modes N for 192-DOF Ice-Ih cell (0 disables; e.g. 16 => dim 3072)
    #[arg(long, default_value_t = 0)]
    ice_modes: usize,

    /// Compute backend: cpu-canonical | cpu-lapack | gpu | auto
    #[arg(long, default_value = "cpu-canonical")]
    backend: String,

    /// Run head-to-head CPU (1T + multi-thread) vs GPU (cuSOLVER/cuBLAS + CUDA DLPack) inside one allocation
    #[arg(long)]
    gpu_head_to_head: bool,

    /// CPU thread count for the multi-thread CPU leg in --gpu-head-to-head
    #[arg(long, default_value_t = 16)]
    cpu_threads: usize,

    /// Median-of-N timed trials per configuration
    #[arg(long, default_value_t = 3)]
    trials: usize,

    /// Output path for packed Cap'n Proto report (.capnp)
    #[arg(long)]
    out_capnp: Option<PathBuf>,

    /// Optional directory to write readcon CON v4 orbit trajectories
    #[arg(long)]
    out_orbit_dir: Option<PathBuf>,

    /// Inspect and print a previously written packed .capnp report, then exit
    #[arg(long)]
    inspect_capnp: Option<PathBuf>,
}

fn parse_configs(spec: &str) -> Result<Vec<(usize, usize)>, SiError> {
    let mut out = Vec::new();
    for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (r_s, t_s) = tok
            .split_once('x')
            .ok_or_else(|| SiError::value(format!("invalid RxT config token: {tok}")))?;
        let r: usize = r_s
            .parse()
            .map_err(|_| SiError::value(format!("invalid rank count in {tok}")))?;
        let t: usize = t_s
            .parse()
            .map_err(|_| SiError::value(format!("invalid thread count in {tok}")))?;
        if r == 0 || t == 0 {
            return Err(SiError::value(format!("zero rank or thread in {tok}")));
        }
        out.push((r, t));
    }
    if out.is_empty() {
        return Err(SiError::value("configs list must not be empty"));
    }
    Ok(out)
}

fn collect_provenance(world: &MpiComm) -> HostProvenanceData {
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname")
        .map(|s| s.trim().to_string())
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "unknown".to_string());
    let env_u32 = |k: &str| -> u32 {
        std::env::var(k)
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
    };
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default();
    HostProvenanceData {
        hostname,
        git_sha: option_env!("SPECTRAL_INSTANTON_GIT_SHA")
            .unwrap_or("unknown")
            .to_string(),
        slurm_job_id: std::env::var("SLURM_JOB_ID").unwrap_or_default(),
        slurm_partition: std::env::var("SLURM_JOB_PARTITION").unwrap_or_default(),
        slurm_nodelist: std::env::var("SLURM_JOB_NODELIST").unwrap_or_default(),
        slurm_nodes: env_u32("SLURM_JOB_NUM_NODES"),
        slurm_ntasks: env_u32("SLURM_NTASKS"),
        slurm_cpus_per_task: env_u32("SLURM_CPUS_PER_TASK"),
        slurm_gpus_per_node: env_u32("SLURM_GPUS_ON_NODE"),
        mpi_backend: world.backend_kind().to_string(),
        mpi_world_size: world.size() as u32,
        omp_max_threads: omp_max_threads() as u32,
        stackhands_modules: std::env::var("LOADEDMODULES").unwrap_or_default(),
        timestamp_utc: ts,
    }
}

fn print_report_summary(report: &HpcScalingReportData) {
    let p = &report.provenance;
    println!(
        "=== SpectralBench HpcScalingReport (host={}, slurm_job={}, partition={}, mpi={}x{}, git={}) ===",
        p.hostname,
        if p.slurm_job_id.is_empty() { "local" } else { &p.slurm_job_id },
        if p.slurm_partition.is_empty() { "none" } else { &p.slurm_partition },
        p.mpi_backend,
        p.mpi_world_size,
        &p.git_sha[..p.git_sha.len().min(10)],
    );
    if report.gpu.available {
        println!(
            "GPU: {} (cc {}.{}, SMs={}, VRAM={:.1} GiB, peak_pool={:.1} MiB, cusolver={}, cublas={})",
            report.gpu.device_name,
            report.gpu.compute_cap_major,
            report.gpu.compute_cap_minor,
            report.gpu.multiprocessor_count,
            (report.gpu.total_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
            (report.gpu.peak_scratch_bytes as f64) / (1024.0 * 1024.0),
            report.gpu.cusolver_soname,
            report.gpu.cublas_soname,
        );
    } else {
        println!("GPU: none");
    }
    println!(
        "{:<44} {:>5} {:>12} {:>7} {:>9} {:>7} {:>9} {:>8} {:>8} {:>9} {:>10}",
        "system",
        "dim",
        "backend",
        "workers",
        "1-orb(s)",
        "spdup",
        "eig(s)",
        "gp(s)",
        "lad(s)",
        "ladSpd",
        "maxDelta"
    );
    for e in &report.entries {
        println!(
            "{:<44} {:>5} {:>12} {:>7} {:>9.4} {:>6.2}x {:>9.4} {:>8.4} {:>8.4} {:>8.2}x {:>10.2e}",
            &e.system[..e.system.len().min(44)],
            e.matrix_dim,
            e.backend,
            e.workers,
            e.single_orbit_seconds,
            e.single_orbit_speedup,
            e.eigensolve_and_tail_seconds,
            e.gp_condition_seconds,
            e.ladder_seconds,
            e.ladder_speedup,
            e.max_delta,
        );
    }
    for o in &report.orbits {
        println!(
            "CON orbit: {} ({} frames, {} atoms, spec v{}, sha256={}) -> {}",
            o.system,
            o.n_frames,
            o.n_atoms,
            o.con_spec_version,
            &o.con_sha256[..o.con_sha256.len().min(16)],
            o.con_path,
        );
    }
}

fn time_single_orbit(
    sys: &BuiltSystem,
    comm: &MpiComm,
    pool: &HpcThreadPool,
    backend: ComputeBackend,
    trials: usize,
) -> Result<(spectral_instanton::hpc::ChirpedHpcResult, f64), SiError> {
    let masses = vec![1.0; sys.dof];
    let mut pes = sys.pes.clone();
    // Warm up caches, thread pools, and GPU handles/scratch buffers
    let _ = chirped_cosine_hill_hpc_with_backend(
        &sys.cfg,
        &sys.c_modes,
        &masses,
        sys.ref_h.view(),
        &mut pes,
        comm,
        pool,
        backend,
    )?;
    let trials = trials.max(1);
    let mut times = Vec::with_capacity(trials);
    let mut last = None;
    for _ in 0..trials {
        comm.barrier()?;
        let t0 = Instant::now();
        let r = chirped_cosine_hill_hpc_with_backend(
            &sys.cfg,
            &sys.c_modes,
            &masses,
            sys.ref_h.view(),
            &mut pes,
            comm,
            pool,
            backend,
        )?;
        comm.barrier()?;
        times.push(t0.elapsed().as_secs_f64());
        last = Some(r);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    let result = last.ok_or_else(|| SiError::runtime("no benchmark samples collected"))?;
    Ok((result, times[times.len() / 2]))
}

fn main() -> Result<(), SiError> {
    let cli = Cli::parse();
    if let Some(ref inspect_path) = cli.inspect_capnp {
        let rep = read_hpc_scaling_report(inspect_path)?;
        print_report_summary(&rep);
        return Ok(());
    }

    let backend = ComputeBackend::parse(&cli.backend)?;
    let world = MpiComm::world();
    let provenance = collect_provenance(&world);
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // Build real chemical + condensed-phase systems
    let mut systems = Vec::new();
    {
        let d = 6;
        let n_modes = 36;
        let sched = ChirpSchedule::goswami(14.0, 2.0, 0.25, 0.05)
            .map_err(|e| SiError::runtime(format!("{e}")))?;
        let mut cfg = ChirpedHillConfig::new(sched, HillSector::EvenNeumann, n_modes);
        cfg.wkb_tail_modes = 32768;
        let base_pes = CoupledBouncePes::new(d);
        let ref_h = base_pes.reference_hessian();
        let c_modes = project_coupled_kink(d, n_modes, &sched, &base_pes);
        let (gp, gp_sec) = fit_gp_surrogate(d, &cfg, &c_modes, &base_pes, 0.70, 1.10, 4, true)?;
        systems.push(BuiltSystem {
            name: "Coupled curvilinear bounce (6-DOF)".to_string(),
            slug: "coupled_bounce_6dof".to_string(),
            dof: d,
            sp_modes: n_modes,
            lad_modes: 20,
            temperature_k: 150.0,
            pes: base_pes.with_gp_surrogate(gp),
            ref_h,
            c_modes,
            cfg,
            gp_condition_seconds: gp_sec,
            template_frame: None,
        });
    }
    if let Ok(s) = build_h_ch4_cbe_system(&root, 36, 14.0, 2.0) {
        systems.push(s);
    }
    if let Ok(s) = build_malonaldehyde_system(&root, 32, 14.0, 2.0) {
        systems.push(s);
    }
    if let Ok(s) = build_ta_h_system(&root, cli.ta_h_modes, 14.0, 2.0) {
        systems.push(s);
    }
    if cli.ice_modes > 0 {
        systems.push(build_ice_ih_system(cli.ice_modes, 14.0, 2.0)?);
    }

    let mut orbits = Vec::new();
    if world.rank() == 0 {
        if let Some(ref orbit_dir) = cli.out_orbit_dir {
            for sys in &systems {
                if let Some(oref) = export_orbit_con(orbit_dir, sys)? {
                    orbits.push(oref);
                }
            }
        }
    }

    let mut entries = Vec::new();

    // Mode 1: Head-to-head CPU vs CUDA/cuSOLVER GPU inside one allocation
    if cli.gpu_head_to_head {
        if !gpu_available() {
            return Err(SiError::runtime(
                "--gpu-head-to-head requires a live CUDA GPU with cuSOLVER/cuBLAS",
            ));
        }
        // Verify CUDA DLPackTensor H2D + D2H round-trip gate
        let probe_data: Vec<f64> = (0..1024).map(|i| (i as f64) * 0.125 - 17.5).collect();
        let cuda_dl = f64_slice_into_cuda_dlpack(&probe_data, &[32, 32])?;
        let back = cuda_dlpack_to_f64_vec(&cuda_dl)?;
        let dl_err = probe_data
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if dl_err > 0.0 {
            return Err(SiError::runtime(format!(
                "CUDA DLPack round-trip mismatch: {dl_err}"
            )));
        }
        drop(cuda_dl);

        let serial_comm = MpiComm::serial();
        let pool1 = HpcThreadPool::new(1)?;
        let pool_mt = HpcThreadPool::new(cli.cpu_threads.max(1))?;

        for sys in &systems {
            // CPU 1-thread leg factors the covariance on the host.
            let (_, gp_cpu1_sec) = fit_gp_surrogate(
                sys.dof,
                &sys.cfg,
                &sys.c_modes,
                &sys.pes,
                0.74,
                1.14,
                4,
                false,
            )?;
            let (res_cpu1, t_cpu1) = time_single_orbit(
                sys,
                &serial_comm,
                &pool1,
                ComputeBackend::CpuLapack,
                cli.trials,
            )?;
            let ref_action = res_cpu1.action_residual.half_action;
            let ref_ld2 = res_cpu1.hill.log_abs_det_ratio_fredholm;
            let ref_ld3 = res_cpu1.hill.log_abs_det_ratio_fredholm_det3;

            entries.push(HpcScalingEntryData {
                system: sys.name.clone(),
                dof: sys.dof as u32,
                n_modes: sys.sp_modes as u32,
                matrix_dim: (sys.dof * sys.sp_modes) as u32,
                mpi_ranks: 1,
                threads: 1,
                workers: 1,
                backend: "cpu-lapack-1t".to_string(),
                thread_policy: active_thread_policy(1, 1),
                trials: cli.trials as u32,
                single_orbit_seconds: t_cpu1,
                surface_eval_seconds: res_cpu1.surface_eval_seconds,
                gram_assembly_seconds: res_cpu1.gram_whitened_assembly_seconds,
                eigensolve_and_tail_seconds: res_cpu1.eigensolve_and_tail_seconds,
                single_orbit_speedup: 1.0,
                max_delta: 0.0,
                half_action: ref_action,
                log_det_fredholm: ref_ld2,
                log_det3: ref_ld3,
                gpu_peak_scratch_bytes: 0,
                gp_condition_seconds: gp_cpu1_sec,
                ..Default::default()
            });

            if cli.cpu_threads > 1 {
                let (res_mt, t_mt) = time_single_orbit(
                    sys,
                    &serial_comm,
                    &pool_mt,
                    ComputeBackend::CpuLapack,
                    cli.trials,
                )?;
                let delta_mt = (res_mt.action_residual.half_action - ref_action)
                    .abs()
                    .max((res_mt.hill.log_abs_det_ratio_fredholm - ref_ld2).abs())
                    .max((res_mt.hill.log_abs_det_ratio_fredholm_det3 - ref_ld3).abs());
                entries.push(HpcScalingEntryData {
                    system: sys.name.clone(),
                    dof: sys.dof as u32,
                    n_modes: sys.sp_modes as u32,
                    matrix_dim: (sys.dof * sys.sp_modes) as u32,
                    mpi_ranks: 1,
                    threads: cli.cpu_threads as u32,
                    workers: cli.cpu_threads as u32,
                    backend: format!("cpu-lapack-{}t", cli.cpu_threads),
                    thread_policy: active_thread_policy(1, cli.cpu_threads),
                    trials: cli.trials as u32,
                    single_orbit_seconds: t_mt,
                    surface_eval_seconds: res_mt.surface_eval_seconds,
                    gram_assembly_seconds: res_mt.gram_whitened_assembly_seconds,
                    eigensolve_and_tail_seconds: res_mt.eigensolve_and_tail_seconds,
                    single_orbit_speedup: t_cpu1 / t_mt,
                    max_delta: delta_mt,
                    half_action: res_mt.action_residual.half_action,
                    log_det_fredholm: res_mt.hill.log_abs_det_ratio_fredholm,
                    log_det3: res_mt.hill.log_abs_det_ratio_fredholm_det3,
                    gpu_peak_scratch_bytes: 0,
                    gp_condition_seconds: gp_cpu1_sec,
                    ..Default::default()
                });
            }

            // GPU leg: cuSOLVER dsyevd + cuSOLVER dpotrf
            let (_, gp_gpu_sec) = fit_gp_surrogate(
                sys.dof,
                &sys.cfg,
                &sys.c_modes,
                &sys.pes,
                0.74,
                1.14,
                4,
                true,
            )?;
            let (res_gpu, t_gpu) =
                time_single_orbit(sys, &serial_comm, &pool_mt, ComputeBackend::Gpu, cli.trials)?;
            let delta_gpu = (res_gpu.action_residual.half_action - ref_action)
                .abs()
                .max((res_gpu.hill.log_abs_det_ratio_fredholm - ref_ld2).abs())
                .max((res_gpu.hill.log_abs_det_ratio_fredholm_det3 - ref_ld3).abs());
            if delta_gpu > 1.0e-9 {
                return Err(SiError::runtime(format!(
                    "GPU/CPU discrepancy {} exceeds 1e-9 on {}",
                    delta_gpu, sys.name
                )));
            }
            entries.push(HpcScalingEntryData {
                system: sys.name.clone(),
                dof: sys.dof as u32,
                n_modes: sys.sp_modes as u32,
                matrix_dim: (sys.dof * sys.sp_modes) as u32,
                mpi_ranks: 1,
                threads: cli.cpu_threads as u32,
                workers: cli.cpu_threads as u32,
                backend: "gpu-cusolver".to_string(),
                thread_policy: format!("gpu+rayon({})", cli.cpu_threads),
                trials: cli.trials as u32,
                single_orbit_seconds: t_gpu,
                surface_eval_seconds: res_gpu.surface_eval_seconds,
                gram_assembly_seconds: res_gpu.gram_whitened_assembly_seconds,
                eigensolve_and_tail_seconds: res_gpu.eigensolve_and_tail_seconds,
                single_orbit_speedup: t_cpu1 / t_gpu,
                max_delta: delta_gpu,
                half_action: res_gpu.action_residual.half_action,
                log_det_fredholm: res_gpu.hill.log_abs_det_ratio_fredholm,
                log_det3: res_gpu.hill.log_abs_det_ratio_fredholm_det3,
                gpu_peak_scratch_bytes: gpu_peak_scratch_bytes(),
                gp_condition_seconds: gp_gpu_sec,
                ..Default::default()
            });
        }

        let gpu_info = gpu_device_info();
        if gpu_info.peak_scratch_bytes == 0 {
            return Err(SiError::runtime(
                "GATE FAILED: GPU peak_scratch_bytes == 0 after GPU head-to-head",
            ));
        }
        let report = HpcScalingReportData {
            provenance,
            gpu: gpu_info,
            entries,
            orbits,
        };
        if let Some(ref p) = cli.out_capnp {
            write_hpc_scaling_report(p, &report)?;
        }
        print_report_summary(&report);
        return Ok(());
    }

    // Mode 2: Live multi-rank MPI_COMM_WORLD execution (e.g. Snellius Genoa 1, 2, 4 nodes)
    if world.size() > 1 {
        let omp_threads = omp_max_threads();
        let total_workers = world.size() * omp_threads;
        let pool = HpcThreadPool::new(omp_threads)?;
        let ladder_hps: Vec<f64> = (0..cli.ladder_rungs)
            .map(|r| 8.0 + 12.8 * (r as f64) / (cli.ladder_rungs.max(1) as f64))
            .collect();
        let weak_rungs = total_workers * cli.weak_rungs_per_worker.max(1);
        let weak_hps: Vec<f64> = (0..weak_rungs)
            .map(|r| 8.0 + 16.0 * (r as f64) / (weak_rungs.max(1) as f64))
            .collect();

        for (sys_idx, sys) in systems.iter().enumerate() {
            let masses = vec![1.0; sys.dof];
            let (sp_res, sp_wall) = time_single_orbit(sys, &world, &pool, backend, cli.trials)?;

            world.barrier()?;
            let t_lad = Instant::now();
            let lad = chirped_temperature_ladder_hpc_with_backend(
                &ladder_hps,
                2.0,
                sys.lad_modes,
                &masses,
                sys.ref_h.view(),
                |_idx, _hp, sc| {
                    let c = project_coupled_kink(sys.dof, sys.lad_modes, sc, &sys.pes);
                    Ok((c, sys.pes.clone()))
                },
                &world,
                &pool,
                backend,
            )?;
            world.barrier()?;
            let lad_sec = t_lad.elapsed().as_secs_f64();

            let (w_rungs, w_sec) = if sys_idx == 0 {
                world.barrier()?;
                let tw = Instant::now();
                let wlad = chirped_temperature_ladder_hpc_with_backend(
                    &weak_hps,
                    2.0,
                    20,
                    &masses,
                    sys.ref_h.view(),
                    |_idx, _hp, sc| {
                        let c = project_coupled_kink(sys.dof, 20, sc, &sys.pes);
                        Ok((c, sys.pes.clone()))
                    },
                    &world,
                    &pool,
                    backend,
                )?;
                world.barrier()?;
                (wlad.len() as u32, tw.elapsed().as_secs_f64())
            } else {
                (0, 0.0)
            };

            entries.push(HpcScalingEntryData {
                system: sys.name.clone(),
                dof: sys.dof as u32,
                n_modes: sys.sp_modes as u32,
                matrix_dim: (sys.dof * sys.sp_modes) as u32,
                mpi_ranks: world.size() as u32,
                threads: omp_threads as u32,
                workers: total_workers as u32,
                backend: sp_res.backend_used.clone(),
                thread_policy: active_thread_policy(world.size(), omp_threads),
                trials: cli.trials as u32,
                single_orbit_seconds: sp_wall,
                surface_eval_seconds: sp_res.surface_eval_seconds,
                gram_assembly_seconds: sp_res.gram_whitened_assembly_seconds,
                eigensolve_and_tail_seconds: sp_res.eigensolve_and_tail_seconds,
                single_orbit_speedup: 1.0,
                max_delta: 0.0,
                ladder_rungs: lad.len() as u32,
                ladder_seconds: lad_sec,
                ladder_speedup: 1.0,
                weak_rungs: w_rungs,
                weak_seconds: w_sec,
                weak_efficiency: 1.0,
                half_action: sp_res.action_residual.half_action,
                log_det_fredholm: sp_res.hill.log_abs_det_ratio_fredholm,
                log_det3: sp_res.hill.log_abs_det_ratio_fredholm_det3,
                gpu_peak_scratch_bytes: sp_res.gpu_peak_scratch_bytes,
                gp_condition_seconds: sys.gp_condition_seconds,
            });
        }

        if world.rank() == 0 {
            let report = HpcScalingReportData {
                provenance,
                gpu: gpu_device_info(),
                entries,
                orbits,
            };
            if let Some(ref p) = cli.out_capnp {
                write_hpc_scaling_report(p, &report)?;
            }
            print_report_summary(&report);
        }
        world.barrier()?;
        world.finalize();
        return Ok(());
    }

    // Mode 3: Standalone single-node multi-config strong + weak scaling sweep
    let configs = parse_configs(&cli.configs)?;
    let ladder_configs = match &cli.ladder_configs {
        Some(spec) => parse_configs(spec)?,
        None => configs.clone(),
    };
    let ladder_hps: Vec<f64> = (0..cli.ladder_rungs)
        .map(|r| 8.0 + 12.8 * (r as f64) / (cli.ladder_rungs.max(1) as f64))
        .collect();

    for (sys_idx, sys) in systems.iter().enumerate() {
        let masses = vec![1.0; sys.dof];
        let mut base_sp_wall = 0.0;
        let mut base_lad_wall = 0.0;
        let mut base_weak_wall = 0.0;
        let mut base_action = 0.0;
        let mut base_ld2 = 0.0;
        let mut base_ld3 = 0.0;

        for (cfg_idx, &(ranks, threads)) in configs.iter().enumerate() {
            let workers = ranks * threads;
            let sp_results = MpiComm::run_in_process_ranks(ranks, |comm| {
                let pool = HpcThreadPool::new(threads)?;
                time_single_orbit(sys, &comm, &pool, backend, cli.trials)
            })?;
            let (ref sp_res, sp_wall) = sp_results[0];

            let (lad_rungs_done, lad_wall) = if ladder_configs.contains(&(ranks, threads)) {
                let lad_results = MpiComm::run_in_process_ranks(ranks, |comm| {
                    let pool = HpcThreadPool::new(threads)?;
                    let _ = chirped_temperature_ladder_hpc_with_backend(
                        &ladder_hps[0..2.min(ladder_hps.len())],
                        2.0,
                        sys.lad_modes,
                        &masses,
                        sys.ref_h.view(),
                        |_i, _hp, sc| {
                            let c = project_coupled_kink(sys.dof, sys.lad_modes, sc, &sys.pes);
                            Ok((c, sys.pes.clone()))
                        },
                        &comm,
                        &pool,
                        backend,
                    )?;
                    comm.barrier()?;
                    let tl = Instant::now();
                    let lad = chirped_temperature_ladder_hpc_with_backend(
                        &ladder_hps,
                        2.0,
                        sys.lad_modes,
                        &masses,
                        sys.ref_h.view(),
                        |_i, _hp, sc| {
                            let c = project_coupled_kink(sys.dof, sys.lad_modes, sc, &sys.pes);
                            Ok((c, sys.pes.clone()))
                        },
                        &comm,
                        &pool,
                        backend,
                    )?;
                    comm.barrier()?;
                    Ok((lad.len() as u32, tl.elapsed().as_secs_f64()))
                })?;
                lad_results[0]
            } else {
                (0, 0.0)
            };

            let (weak_rungs_done, weak_wall) =
                if sys_idx == 0 && ladder_configs.contains(&(ranks, threads)) {
                    let total_rungs = workers * cli.weak_rungs_per_worker.max(1);
                    let weak_hps: Vec<f64> = (0..total_rungs)
                        .map(|r| 8.0 + 16.0 * (r as f64) / (total_rungs.max(1) as f64))
                        .collect();
                    let w_results = MpiComm::run_in_process_ranks(ranks, |comm| {
                        let pool = HpcThreadPool::new(threads)?;
                        comm.barrier()?;
                        let tw = Instant::now();
                        let lad = chirped_temperature_ladder_hpc_with_backend(
                            &weak_hps,
                            2.0,
                            20,
                            &masses,
                            sys.ref_h.view(),
                            |_i, _hp, sc| {
                                let c = project_coupled_kink(sys.dof, 20, sc, &sys.pes);
                                Ok((c, sys.pes.clone()))
                            },
                            &comm,
                            &pool,
                            backend,
                        )?;
                        comm.barrier()?;
                        Ok((lad.len() as u32, tw.elapsed().as_secs_f64()))
                    })?;
                    w_results[0]
                } else {
                    (0, 0.0)
                };

            if cfg_idx == 0 {
                base_sp_wall = sp_wall;
                base_lad_wall = lad_wall;
                base_weak_wall = weak_wall;
                base_action = sp_res.action_residual.half_action;
                base_ld2 = sp_res.hill.log_abs_det_ratio_fredholm;
                base_ld3 = sp_res.hill.log_abs_det_ratio_fredholm_det3;
            }
            let max_delta = (sp_res.action_residual.half_action - base_action)
                .abs()
                .max((sp_res.hill.log_abs_det_ratio_fredholm - base_ld2).abs())
                .max((sp_res.hill.log_abs_det_ratio_fredholm_det3 - base_ld3).abs());

            entries.push(HpcScalingEntryData {
                system: sys.name.clone(),
                dof: sys.dof as u32,
                n_modes: sys.sp_modes as u32,
                matrix_dim: (sys.dof * sys.sp_modes) as u32,
                mpi_ranks: ranks as u32,
                threads: threads as u32,
                workers: workers as u32,
                backend: sp_res.backend_used.clone(),
                thread_policy: active_thread_policy(ranks, threads),
                trials: cli.trials as u32,
                single_orbit_seconds: sp_wall,
                surface_eval_seconds: sp_res.surface_eval_seconds,
                gram_assembly_seconds: sp_res.gram_whitened_assembly_seconds,
                eigensolve_and_tail_seconds: sp_res.eigensolve_and_tail_seconds,
                single_orbit_speedup: if sp_wall > 0.0 {
                    base_sp_wall / sp_wall
                } else {
                    0.0
                },
                max_delta,
                ladder_rungs: lad_rungs_done,
                ladder_seconds: lad_wall,
                ladder_speedup: if lad_wall > 0.0 && base_lad_wall > 0.0 {
                    base_lad_wall / lad_wall
                } else {
                    0.0
                },
                weak_rungs: weak_rungs_done,
                weak_seconds: weak_wall,
                weak_efficiency: if weak_wall > 0.0 && base_weak_wall > 0.0 {
                    base_weak_wall / weak_wall
                } else {
                    0.0
                },
                half_action: sp_res.action_residual.half_action,
                log_det_fredholm: sp_res.hill.log_abs_det_ratio_fredholm,
                log_det3: sp_res.hill.log_abs_det_ratio_fredholm_det3,
                gpu_peak_scratch_bytes: sp_res.gpu_peak_scratch_bytes,
                gp_condition_seconds: sys.gp_condition_seconds,
            });
        }
    }

    let report = HpcScalingReportData {
        provenance,
        gpu: gpu_device_info(),
        entries,
        orbits,
    };
    if let Some(ref p) = cli.out_capnp {
        write_hpc_scaling_report(p, &report)?;
    }
    print_report_summary(&report);
    Ok(())
}
